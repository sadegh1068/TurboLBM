# sim.amr with synthetic turbulence at an inlet (mode "velocity"). The unrefined grid makes it, the tiles refine what arrives and stay away from the cells beside the inlet.
import re

import numpy as np
import pytest

from adaptive import reference as ref

U = 0.05
AMR = dict(levels=1, block=4, buffer=2, u_ref=U, fill=False)
KINDS = ["velocity", "equilibrium"]

def use(monkeypatch, form):
    monkeypatch.setenv("TURBOLBM_AMR_TILES", form)

@pytest.fixture(params=["whole", "slots"])
def storage(request, monkeypatch):
    use(monkeypatch, request.param)

def make(lb, device, kind="velocity", dim=3, turbulence=True, side="x-", root=None):
    shape = (48, 16) if dim == 2 else (32, 12, 8)
    s = 1 if side == "x-" else -1
    velocity = (s * U,) + (0.0,) * (dim - 1)
    sim = lb.Simulation(shape=shape, lattice="D2Q9" if dim == 2 else "D3Q19", collision=lb.TRT(viscosity=1 / 64), storage="f32", devices=device)
    sim.boundary(side, lb.VelocityInlet(velocity) if kind == "velocity" else lb.EquilibriumBoundary(1.0, velocity))
    sim.boundary("x+" if s == 1 else "x-", lb.PressureOutlet(density=1.0))
    if turbulence:
        lo, hi = [0] * dim, list(shape)
        if s == 1:
            hi[0] = 1
        else:
            lo[0] = shape[0] - 2
        sim.add(lb.SyntheticTurbulence(lo, hi, intensity=0.2, length_scale=5.0, convection=velocity, mode="velocity", n_modes=16, seed=7))
    sim.init("u", f"{s * U}, 0" + (", 0" if dim == 3 else ""))
    if root is not None:
        sim.checkpoint(str(root), 10**8)
    return sim

def region(dim):
    """At the least distance that a fixed patch keeps from the inlet."""
    return ((4, 4), (24, 12)) if dim == 2 else ((4, 4, 0), (20, 8, 8))

def blocks(sim, dim):
    shape = np.asarray(sim.field("u")).shape
    return [b for b in np.ndindex(*(n // 4 for n in shape[:dim]))]

def state(sim, levels=0):
    out = {n: np.array(sim.field(n)) for n in ("rho", "u")}
    for l in range(1, levels + 1):
        out["tiles", l] = np.array(sim.amr_tiles(l))
        for n in ("rho", "u"):
            out[n, l] = np.array(sim.amr_field(n, l)[1])
    return out

def same(a, b, what=""):
    assert a.keys() == b.keys()
    for k in a:
        assert a[k].shape == b[k].shape and a[k].tobytes() == b[k].tobytes(), (what, k)

@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("kind", KINDS)
def test_without_tiles_the_root_is_the_plain_grid(lb, device, storage, kind, dim):
    """Bit for bit, also after a change of the turbulence in the run."""
    a, b, calm = make(lb, device, kind, dim), make(lb, device, kind, dim), make(lb, device, kind, dim, turbulence=False)
    a.amr(**AMR, refine=1e3, every=3)
    for n in (1, 6, 25):
        for sim in (a, b, calm):
            sim.run(n)
        same(state(a), state(b), n)
        for sim in (a, b):
            sim.set_parameter("stg_bc_uc", (0.5 * U, 0.01, 0.0))
    assert a.amr_info()["levels"][0]["tiles"] == 0
    assert np.abs(state(a)["u"] - state(calm)["u"]).max() > 0.05 * U, "test case: no turbulence"

def change(sim, step, turbulence):
    if step == 20:
        sim.set_parameter("omega", 1.7)
    if step == 20 and turbulence:
        sim.set_parameter("stg_bc_uc", (0.5 * U, 0.01, 0.0))
    if step == 40 and turbulence:
        sim.set_parameter("stg_bc_modes", [0.0] * 1024)

@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("kind", KINDS)
def test_tiles_in_a_box_equal_a_fixed_patch(lb, device, storage, kind, dim):
    """Next to the inlet, while the turbulence passes, with other parameters from step 20 on and no turbulence from step 40 on. The sensor chooses all of the box at
    the start, so that both begin with the same values. The same bits on the processor; elsewhere to rounding, with the limit of test_adaptive_faces.py."""
    worst, last = {}, {}
    for turbulence in (False, True):
        a, b = make(lb, device, kind, dim, turbulence), make(lb, device, kind, dim, turbulence)
        for sim in (a, b):
            sim.init("u", f"{U} + 0.01*sin(2*pi*y/4), 0.01*sin(pi*x/8)" + (", 0" if dim == 3 else ""))
        lo, hi = region(dim)
        a.amr(**AMR, refine=1e-3, every=0, region=(lo, hi))
        p = b.add_refinement(lo, hi)
        a.finalize()
        assert len(a.amr_tiles(1)) == np.prod([(h - l) // 4 for l, h in zip(lo, hi)])
        d = 0.0
        for step in range(0, 60, 20):
            for sim in (a, b):
                change(sim, step, turbulence)
                sim.run(20)
            x, y = state(a, 1), state(b)
            assert all(np.isfinite(v).all() for v in x.values())
            d = max(d, *(float(np.abs(x[f].astype(float) - y[f]).max()) for f in y))
            w = np.asarray(b.field("u", patch=p))
            w = w.reshape(w.shape[:2] + (-1, dim))
            for t, tile in zip(x["tiles", 1], x["u", 1]):
                t = tuple(int(i) for i in t) + (0,) * (3 - dim)
                at = tuple(t[i] - (tuple(lo) + (0,))[i] // 4 for i in range(3))
                d = max(d, float(np.abs(tile.astype(float) - ref.crop(w, 4, at, dim).reshape(tile.shape)).max()))
        worst[turbulence], last[turbulence] = d, x["u", 1]
    print(kind, dim, "without and with turbulence", worst)
    assert np.abs(last[True] - last[False]).max() > 0.02 * U, "test case: no turbulence in the tiles"
    assert max(worst.values()) <= (0.0 if device == "cpu" else 2e-6), worst

@pytest.mark.parametrize("side", ["x-", "x+"])
@pytest.mark.parametrize("kind", KINDS)
def test_no_tile_at_the_inlet(lb, device, storage, kind, side):
    sim = make(lb, device, kind, 2, side=side)
    sim.amr(**AMR, refine=0.05, every=0)
    sim.finalize()
    sim.amr_regrid(tiles={1: blocks(sim, 2)})
    assert {int(t[0]) for t in np.asarray(sim.amr_tiles(1))} == set(range(1, 11))

@pytest.mark.parametrize("last,first", [(4, 2), (5, 3)])
def test_the_distance_is_that_of_a_fixed_patch(lb, device, storage, last, first):
    """A moving wall that fills the cells 0 to `last`. A fixed patch may begin 4 cells behind the last of them; the tiles begin with the first block that may."""
    def wall():
        sim = lb.Simulation(shape=(32, 16), lattice="D2Q9", collision=lb.TRT(viscosity=1 / 64), storage="f32", devices=device)
        sim.boundary("x-", lb.VelocityInlet((U, 0.0)))
        sim.boundary("x+", lb.PressureOutlet(density=1.0))
        sim.geometry.add(lb.Box((-1.0, -1.0, -1.0), (last + 0.3, 17.0, 2.0)), kind="moving_wall", velocity=(U, 0.0))
        sim.add(lb.SyntheticTurbulence((0, 0), (last + 1, 16), intensity=0.2, length_scale=5.0, convection=(U, 0.0), mode="velocity", n_modes=16))
        sim.init("u", f"{U}, 0")
        return sim
    sim = wall()
    sim.amr(**AMR, refine=0.05, every=0)
    sim.finalize()
    sim.amr_regrid(tiles={1: blocks(sim, 2)})
    assert min(int(t[0]) for t in np.asarray(sim.amr_tiles(1))) == first
    fits = wall()
    fits.add_refinement((last + 4, 4), (last + 12, 12))
    fits.finalize()
    near = wall()
    near.add_refinement((last + 3, 4), (last + 11, 12))
    with pytest.raises(lb.ConfigurationError, match="STG velocity fluctuation"):
        near.finalize()

@pytest.mark.parametrize("kind", KINDS)
def test_turbulence_without_modes_is_no_turbulence(lb, device, storage, kind):
    """Bit for bit, with tiles. The parameter goes to the unrefined grid alone; the box and the strength of the turbulence stay fixed, as with fixed patches."""
    a, b = make(lb, device, kind), make(lb, device, kind, turbulence=False)
    for sim in (a, b):
        sim.init("u", f"{U} + 0.01*sin(2*pi*y/12), 0.01*sin(2*pi*x/32), 0")
        sim.amr(**AMR, refine=0.01, every=10)
    a.set_parameter("stg_bc_modes", [0.0] * 1024)
    for sim in (a, b):
        sim.run(35)
    assert len(a.amr_tiles(1)) > 0
    same(state(a, 1), state(b, 1))
    with pytest.raises(lb.ConfigurationError, match="stg_bc_meta"):
        a.set_parameter("stg_bc_meta", [0.0] * 16)

@pytest.mark.parametrize("first,then", [("whole", "whole"), ("slots", "slots"), ("whole", "slots"), ("slots", "whole")])
@pytest.mark.parametrize("kind", KINDS)
def test_restart(lb, device, tmp_path, monkeypatch, kind, first, then):
    """The same bits as without it, with tiles that the turbulence itself switches on, and after a change of its parameters. The levels of tiles have neither the module nor its parameters."""
    def start(root=None):
        sim = make(lb, device, kind, 2, root=root)
        sim.amr(**(AMR | dict(levels=2)), refine=0.02, every=8)
        return sim
    use(monkeypatch, first)
    whole, part = start(), start(tmp_path / "ck")
    for sim in (whole, part):
        sim.run(30)
        sim.set_parameter("stg_bc_uc", (0.8 * U, 0.01, 0.0))
        sim.run(31)
    part.write_checkpoint()
    text = sorted((tmp_path / "ck").glob("ckpt_*"))[-1].joinpath("checkpoint.toml").read_text()
    for key, word in (("modules", "boundary.stg"), ("params", "stg_bc_")):   # of the unrefined grid and of the two levels
        found = [word in line for line in re.findall(rf"^{key} = (.*)$", text, re.M)]
        assert found == [True, False, False], (key, found)
    use(monkeypatch, then)
    again = lb.Simulation.restart(tmp_path / "ck")
    before = state(part, 2)
    same(before, state(again, 2), "directly after the restart")
    for sim in (whole, again):
        sim.run(90)
    after = state(whole, 2)
    print([len(s["tiles", l]) for s in (before, after) for l in (1, 2)])
    assert all(len(before["tiles", l]) > 0 and before["tiles", l].tobytes() != after["tiles", l].tobytes() for l in (1, 2)), "test case: the tiles did not change"
    same(after, state(again, 2), "at the end")
