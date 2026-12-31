# sim.amr on a root with other faces than periodic ones and walls. The tiles stay away from them, but the root itself takes other kernels, lists and orders than without sim.amr.
import numpy as np
import pytest

from adaptive import reference as ref

U = 0.03

@pytest.fixture(autouse=True, params=["whole", "slots"])
def storage(request, monkeypatch):
    monkeypatch.setenv("TURBOLBM_AMR_TILES", request.param)

def velocity(d):
    return (U,) + (0.0,) * (d - 1)

FACES = {
    "velocity and pressure": lambda lb, d: {"x-": lb.VelocityInlet(velocity(d)), "x+": lb.PressureOutlet(density=1.0), "y-": lb.Wall(), "y+": lb.Wall()},
    "equilibrium": lambda lb, d: {f: lb.EquilibriumBoundary(1.0, velocity(d)) for f in ("x-", "x+", "y-", "y+")},
    "moving wall": lambda lb, d: {"y-": lb.Wall(), "y+": lb.MovingWall(velocity(d))},
    "cavity": lambda lb, d: {"x-": lb.Wall(), "x+": lb.Wall(), "y-": lb.Wall(), "y+": lb.MovingWall(velocity(d))},
}

def make(lb, device, face, dim, wale=False):
    shape = (32, 24) if dim == 2 else (24, 16, 8)
    sim = lb.Simulation(shape=shape, lattice="D2Q9" if dim == 2 else "D3Q19", collision=lb.TRT(viscosity=1 / 64), storage="f32", devices=device)
    for name, condition in FACES[face](lb, dim).items():
        sim.boundary(name, condition)
    if wale:
        sim.add(lb.Subgrid("wale", 0.5))
    nx, ny = shape[:2]
    sim.init("u", f"0.02 + 0.01*sin(2*pi*y/{ny}), 0.01*sin(2*pi*x/{nx})" + (", 0.005*sin(2*pi*z/8)" if dim == 3 else ""))
    return sim, ((8, 8), (24, 16)) if dim == 2 else ((8, 4, 0), (16, 12, 8))

def state(sim):
    return {f: np.asarray(sim.field(f)) for f in ("rho", "u")}

@pytest.mark.parametrize("dim,wale", [(2, False), (3, False), (3, True)])
@pytest.mark.parametrize("face", FACES)
def test_without_tiles_the_root_is_the_plain_grid(lb, device, face, dim, wale):
    """Bit for bit."""
    a, _ = make(lb, device, face, dim, wale)
    b, _ = make(lb, device, face, dim, wale)
    a.amr(levels=1, block=4, buffer=2, u_ref=0.05, refine=1e3, every=3)
    for n in (1, 6, 5):
        a.run(n)
        b.run(n)
        x, y = state(a), state(b)
        assert all(x[f].tobytes() == y[f].tobytes() for f in x), (face, n)
    assert a.amr_info()["levels"][0]["tiles"] == 0
    assert np.isfinite(x["u"]).all() and np.abs(x["u"]).max() > 0.01

@pytest.mark.parametrize("dim,wale", [(2, False), (3, False), (3, True)])
@pytest.mark.parametrize("face", FACES)
def test_tiles_in_a_box_equal_a_static_patch(lb, device, face, dim, wale):
    """To rounding, as for the periodic grids in test_adaptive.py; the limit is the same."""
    a, (lo, hi) = make(lb, device, face, dim, wale)
    b, _ = make(lb, device, face, dim, wale)
    a.amr(levels=1, block=4, buffer=2, u_ref=0.05, refine=1e-7, every=10**8, region=(lo, hi))
    p = b.add_refinement(lo, hi)
    a.run(6)
    b.run(6)
    ids, v = a.amr_field("u", 1)
    assert len(ids) == np.prod([(h - l) // 4 for l, h in zip(lo, hi)])
    x, y = state(a), state(b)
    worst = {f: float(np.abs(x[f].astype(float) - y[f]).max()) for f in x}
    w = np.asarray(b.field("u", patch=p))
    w = w.reshape(w.shape[:2] + (-1, dim))
    lo3 = tuple(lo) + (0,) * (3 - dim)
    for t, tile in zip(np.asarray(ids), np.asarray(v)):
        t = tuple(int(i) for i in t) + (0,) * (3 - len(t))
        at = tuple(t[i] - lo3[i] // 4 for i in range(3))
        worst["tiles"] = max(worst.get("tiles", 0.0), float(np.abs(tile.astype(float) - ref.crop(w, 4, at, dim)).max()))
    print(face, dim, wale, worst)
    assert max(worst.values()) < 2e-6, worst
