# sim.amr around curved walls and bodies that measure their force. They stay on the unrefined grid, and no tile comes closer than 4 of its cells.
import numpy as np
import pytest

from adaptive.test_adaptive_front import box_stl

U, CLEAR = 0.04, 4
SHAPE = {2: (64, 32), 3: (48, 24, 24)}
EVERYWHERE = dict(block=4, buffer=2, u_ref=U, refine=1e-7)      # every block with a gradient is wanted

@pytest.fixture(autouse=True, params=["whole", "slots"])
def storage(request, monkeypatch):
    monkeypatch.setenv("TURBOLBM_AMR_TILES", request.param)

KINDS = {"curved": dict(interpolated=True), "force": dict(force=True), "curved with force": dict(interpolated=True, force=True), "moving with force": dict(kind="moving_wall", velocity=(0.0, 0.01, 0.0), force=True)}
PLACES = {"inside": 0, "beside the end of x": -8, "across the end of x": -12}       # "inside" leaves 3 free cells between the body and a block in 2D; the domain is periodic

def make(lb, device, dim, kind, wale=False, sigma=None, place="inside", shape=None):
    size = SHAPE[dim]
    collision = lb.TRT(viscosity=1 / 64) if sigma is None else lb.Regularised(viscosity=1 / 64, sigma=sigma)
    sim = lb.Simulation(shape=size, lattice="D2Q9" if dim == 2 else "D3Q19", collision=collision, storage="f32", devices=device)
    centre = (13.3 + PLACES[place], 15.8) if dim == 2 else (12.3 + PLACES[place], 11.8, 12.1)
    body = sim.geometry.add(shape or lb.Sphere(centre, 3.3) if dim == 3 else lb.Cylinder(centre, 3.3), **({"kind": "wall"} | KINDS[kind]))
    if wale:
        sim.add(lb.Subgrid("wale", 0.5))
    nx, ny = size[:2]
    sim.init("u", f"{U} + 0.01*sin(2*pi*y/{ny}), 0.01*sin(2*pi*x/{nx})" + (", 0.005*sin(2*pi*z/24)" if dim == 3 else ""))
    return sim, body

def cells(sim, dim):
    """True in the wall cells of the unrefined grid."""
    return (np.asarray(sim.field("celltype")).reshape(SHAPE[dim]) & 3) != 0

def force(sim, body):
    f = sim.forces(body)
    return np.array([*f["force"], *f["torque"], f["links"]])

def gap(sim, wall, dim, block=4):
    """The smallest number of root cells between a tile and a wall cell, along the axis on which the two are farthest apart, with the periodic images; and the number of tiles."""
    at, shape, least, count = np.argwhere(wall), np.array(wall.shape), 10**9, 0
    for level in range(1, len(sim.amr_info()["levels"]) + 1):
        side = block / 2 ** (level - 1)
        for tile in np.asarray(sim.amr_tiles(level))[:, :dim]:
            lo, hi = tile * side, tile * side + side
            d = np.min([np.maximum(np.maximum(lo - (at + s * shape + 1), at + s * shape - hi), 0) for s in (-1, 0, 1)], axis=0)
            least, count = min(least, d.max(axis=1).min()), count + 1
    return least, count

@pytest.mark.parametrize("dim,wale,sigma", [(2, False, None), (3, False, None), (3, True, 0.9)])
@pytest.mark.parametrize("kind", KINDS)
def test_without_tiles_the_run_is_that_of_the_plain_grid(lb, device, dim, wale, sigma, kind):
    """Fields and forces, bit for bit."""
    a, body = make(lb, device, dim, kind, wale, sigma)
    b, same = make(lb, device, dim, kind, wale, sigma)
    a.amr(levels=1, **(EVERYWHERE | {"refine": 1e3}))
    for n in (1, 6, 5):
        a.run(n)
        b.run(n)
        assert all(np.asarray(a.field(f)).tobytes() == np.asarray(b.field(f)).tobytes() for f in ("rho", "u", "celltype"))
        if "force" in kind:
            assert np.array_equal(force(a, body), force(b, same)) and np.abs(force(a, body)[:3]).max() > 0
    assert a.amr_info()["levels"][0]["tiles"] == 0

@pytest.mark.parametrize("dim,levels,place", [(2, 1, "inside"), (2, 2, "inside"), (3, 1, "inside"), (2, 1, "beside the end of x"), (2, 2, "across the end of x"), (3, 1, "beside the end of x")])
@pytest.mark.parametrize("kind", KINDS)
def test_tiles_keep_their_distance(lb, device, dim, levels, place, kind):
    """The cells of the body and its links are those of the run without tiles, after every change of the tiles too."""
    a, body = make(lb, device, dim, kind, place=place)
    b, same = make(lb, device, dim, kind, place=place)
    a.amr(levels=levels, every=3, dwell=1, **EVERYWHERE)
    b.run(1)
    wall = cells(b, dim)
    x = np.flatnonzero(wall.any(axis=tuple(range(1, dim))))
    assert (x.min() <= 3) == (place != "inside") and (place != "across the end of x" or x.min() == 0)
    for n in (1, 5, 7):
        a.run(n)
        assert (cells(a, dim) == wall).all()
        least, count = gap(a, wall, dim)
        assert least >= CLEAR and count > 10, (least, count)
        if "force" in kind:
            assert a.forces(body)["links"] == b.forces(same)["links"] > 0
    assert least < CLEAR + 4      # not farther away than one block more
    everything = [tuple(i) for i in np.ndindex(*(s // 4 for s in SHAPE[dim]))]
    a.amr_regrid({1: everything})
    a.run(2)
    assert gap(a, wall, dim)[0] >= CLEAR

@pytest.mark.parametrize("dim,wale,sigma", [(2, False, None), (3, False, None), (3, True, 0.9)])
@pytest.mark.parametrize("kind", ["force", "curved with force", "moving with force"])
def test_forces(lb, device, dim, wale, sigma, kind):
    """The same bits as on the plain grid until the first change at the tiles can have reached the body, one cell per step. Afterwards the force is that with a fixed patch in place of the tiles, to rounding."""
    region = ((32, 8), (48, 24)) if dim == 2 else ((32, 8, 8), (40, 16, 16))
    runs = [make(lb, device, dim, kind, wale, sigma) for _ in range(3)]
    (a, body), (plain, _), (patch, _) = runs
    a.amr(levels=1, every=10**8, region=region, **EVERYWHERE)
    patch.add_refinement(*region)
    a.finalize()
    assert len(a.amr_tiles(1)) == np.prod([(h - l) // 4 for l, h in zip(*region)])
    first, far, near = None, 0.0, 0.0
    for step in range(1, 61):
        for sim, _ in runs:
            sim.run(1)
        x, y, z = (force(*r) for r in runs)
        scale = np.abs(y[:3]).max()
        assert x[-1] == y[-1] == z[-1] > 0
        if first is None and not np.array_equal(x, y):
            first = step
        far, near = max(far, np.abs(x - y)[:3].max() / scale), max(near, np.abs(x - z)[:3].max() / scale)
    print("the forces differ from step", first, "by at most", far, "from the plain grid and", near, "from the run with a patch, of the force")
    assert far < 0.05 and near < 1e-4
    assert first is not None and first > 10      # the body ends at x = 15.6; the periodic way is longer than 10 cells too

@pytest.mark.parametrize("kind", ["force", "curved with force"])
def test_mesh_with_two_levels(lb, device, tmp_path, kind):
    """A body from a mesh file, and tiles of two levels: the distance, and forces that are those of the plain grid until the change at the tiles can have reached the body."""
    path = box_stl(tmp_path / "box.stl", (9.3, 8.4, 9.2), (15.6, 15.1, 14.7))
    (a, body), (b, same) = (make(lb, device, 3, kind, shape=lb.Mesh(path)) for _ in range(2))
    a.amr(levels=2, every=10**8, region=((24, 4, 4), (44, 20, 20)), **EVERYWHERE)
    b.finalize()
    a.finalize()
    least, count = gap(a, cells(b, 3), 3)
    assert least >= CLEAR and min(len(a.amr_tiles(1)), len(a.amr_tiles(2))) > 10 and cells(b, 3).sum() > 100
    for step in range(1, 41):
        a.run(1)
        b.run(1)
        x, y = force(a, body), force(b, same)
        assert x[-1] == y[-1] > 0 and (step > 6 or np.array_equal(x, y))
        assert np.abs(x - y)[:3].max() < 0.05 * np.abs(y[:3]).max(), step
    assert not np.array_equal(x, y)

@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("kind", ["force", "curved with force"])
def test_records_and_restart(lb, device, tmp_path, dim, kind):
    """A record holds the force after each due step. A run that is stopped and restarted gives the same rows, the same fields and the same tiles."""
    def run(root):
        sim, body = make(lb, device, dim, kind)
        d = sim.diagnostics.add(lb.BodyForce(body, every=3, name="body"))
        sim.amr(levels=1, every=4, dwell=1, **EVERYWHERE)
        sim.checkpoint(str(root), 10**8)
        return sim, body, d
    a, body, d = run(tmp_path / "a")
    single = []
    for _ in range(30):
        a.run(1)
        if a.time % 3 == 0:
            single.append([a.time, *force(a, body)[:6]])
    rows = np.asarray(d.values())
    assert rows.shape == (len(single), 7) and np.array_equal(rows, np.asarray(single))
    b, _, _ = run(tmp_path / "b")
    b.run(14)
    b.write_checkpoint()
    c = lb.Simulation.restart(tmp_path / "b")
    c.run(16)
    assert np.array_equal(np.asarray(c.diagnostics["body"].values()), rows)      # with those before the restart
    for f in ("rho", "u"):
        assert np.asarray(c.field(f)).tobytes() == np.asarray(a.field(f)).tobytes()
    assert np.array_equal(np.sort(c.amr_tiles(1), axis=0), np.sort(a.amr_tiles(1), axis=0))
