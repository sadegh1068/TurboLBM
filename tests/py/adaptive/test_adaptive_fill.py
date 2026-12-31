# sim.amr(fill=True): which gaps between the tiles are filled, the interval of the sensor, and one run against the same run in parts. Filling needs levels that are stored whole.
import signal
import threading

import numpy as np
import pytest

from adaptive import reference as ref
from adaptive.reference import tiles_of
from pyhelpers import output_files

UREF = 0.05
VORTEX = "0.03*sin(2*pi*y/{ny}) - 0.04*((y-11)/3)*exp(-0.5*(((x-12)/3)**2 + ((y-11)/3)**2)), 0.04*((x-12)/3)*exp(-0.5*(((x-12)/3)**2 + ((y-11)/3)**2))"

def simulation(lb, device, shape, u, nu=1 / 64, walls=False, outputs=None, **amr):
    sim = lb.Simulation(shape=shape, lattice="D2Q9" if len(shape) == 2 else "D3Q19", collision=lb.TRT(viscosity=nu), storage="f32", devices=device)
    if walls:
        sim.geometry.add(lb.Cylinder((12.3, 11.6, 0.0), 3.3, axis="z"), kind="wall")
        sim.boundary("y-", lb.Wall())
        sim.boundary("y+", lb.Wall())
        sim.boundary("x-", lb.VelocityInlet((0.03, 0.0, 0.0)))   # blocks at the ends of x are not eligible
        sim.boundary("x+", lb.PressureOutlet(density=1.0))
    sim.init("u", u)
    if outputs is not None:
        sim.output.add(lb.Fields(str(outputs[0]), fields=["rho", "u"], every=outputs[1]))
    if amr:
        sim.amr(**({"levels": 2, "block": 4, "buffer": 2, "u_ref": UREF, "refine": 0.12, "every": 6} | amr))
    return sim

def vortex(lb, device, shape=(48, 32), **kw):
    return simulation(lb, device, shape, VORTEX.format(ny=shape[1]), **kw)

def levels_of(sim):
    return len(sim.amr_info()["levels"])

def sets(sim):
    return [set(tiles_of(sim, l, np.asarray(sim.amr_tiles(l)).shape[1])) for l in range(1, levels_of(sim) + 1)]

def counters(sim):
    return {k: v for k, v in sim.amr_info().items() if k != "seconds"}

def state(sim):
    """Everything the front end shows, as bytes."""
    s = {"time": sim.time, "info": counters(sim)}
    for n in ("rho", "u"):
        s["root " + n] = np.asarray(sim.field(n)).tobytes()
        for l in range(1, levels_of(sim) + 1):
            tiles, a = sim.amr_field(n, l)
            s[f"tiles {l}"], s[f"{n} {l}"] = tiles.tobytes(), np.asarray(a).tobytes()
    return s

def assert_same(a, b, what):
    assert a.keys() == b.keys(), what
    assert [k for k in a if a[k] != b[k]] == [], (what, a["time"], b["time"], a["info"], b["info"])

# the set

BOX = (48, 32, 8)   # 3D: in 2D the faces cost next to nothing, and a set is filled as a whole or not at all

def test_fill_respects_max_tiles(lb, device):
    """The largest numbers of tiles for which nothing is dropped without filling, and a little more: with filling the sensor set still fits whole, and no level passes its limit."""
    free = moving(lb, device, every=0, refine=0.1, fill=False)
    free.finalize()
    want = sets(free)
    added = 0
    for spare in (0, 1, 5, 20, 60):
        cap = [min(len(w) + spare, n) for w, n in zip(want, (192, 1536))]
        sim = moving(lb, device, refine=0.1, max_tiles=cap)
        sim.finalize()
        got = sets(sim)
        assert all(w <= g for w, g in zip(want, got)) and sim.amr_info()["dropped"] == 0, spare
        added += sum(len(g - w) for w, g in zip(want, got))
        for _ in range(8):
            assert all(q["tiles"] <= c for q, c in zip(sim.amr_info()["levels"], cap)), (spare, sim.time)
            sim.run(5)
    assert added > 0, "test case: nothing was filled"

def test_a_given_set_is_not_filled(lb, device):
    sim = vortex(lb, device, every=0)
    sim.finalize()
    spec = ref.Spec(2, 4, (48, 32, 1), (True, True, True), levels=2)
    ring = [(i, j) for i in range(2, 5) for j in range(2, 5) if (i, j) != (3, 3)]
    board = [(i, j) for i in range(12) for j in range(8) if (i + j) % 2]
    for tiles in ({1: ring}, {1: board}, {2: [(5, 5), (7, 5)]}, {}):
        sim.amr_regrid(tiles=tiles)
        assert sets(sim) == ref.forced(spec, {l: [b + (0,) for b in t] for l, t in tiles.items()}).sets(), tiles
        sim.run(3)

def slabs(lb, device, axis, first, second, fill):
    """3D, B = 16, 16 blocks along `axis` and 2 along the others: two thin layers normal to `axis` in the middle of the blocks `first` and `second`. u_t = tanh-like jump at each of them, periodic."""
    shape = [32, 32, 32]
    shape[axis] = 256
    x = "xyz"[axis]
    bump = " + ".join(f"exp(-0.5*(({x}-{16 * b + 7.5})/1.5)**2)" for b in (first, second))
    u = ["0", "0", "0"]
    u[(axis + 1) % 3] = f"0.04*({bump})"
    sim = simulation(lb, device, tuple(shape), ", ".join(u), levels=1, block=16, buffer=2, refine=0.1, every=0, fill=fill)
    sim.finalize()
    got = {t[axis] for t in tiles_of(sim, 1, 3)}
    assert len(tiles_of(sim, 1, 3)) == 4 * len(got)   # whole slabs
    return got

@pytest.mark.parametrize("axis,second,filled", [(0, 5, True), (0, 7, False), (2, 5, True), (2, 7, False)], ids=["x, one block", "x, three blocks", "z, one block", "z, three blocks"])
def test_fill_closes_a_gap_that_costs_less_than_its_faces(lb, device, axis, second, filled):
    """a face costs 0.90 of a tile along x and 0.70 along z. The two faces of a gap cost 1.8 and 1.4 tiles: more than a gap of one block, less than one of three."""
    assert slabs(lb, device, axis, 3, second, False) == {3, second}
    assert slabs(lb, device, axis, 3, second, True) == ({3, 4, 5} if filled else {3, second})

def shear(lb, device, wale, levels, block, wall=None, **amr):
    """wall: None; "round", a cylinder; "channel", the faces of y; "slot", two plates with a column of cells of the root between them, whose children are all wall cells."""
    sim = lb.Simulation(shape=(64, 64), lattice="D2Q9", collision=lb.TRT(viscosity=0.01), storage="f32", devices=device)
    if wale:
        sim.add(lb.Subgrid("wale"))
    if wall == "round":
        sim.geometry.add(lb.Cylinder((20.3, 27.6, 0.0), 5.3, axis="z"), kind="wall")
    if wall == "channel":
        sim.boundary("y-", lb.Wall())
        sim.boundary("y+", lb.Wall())
    if wall == "slot":
        for x in (19.75, 20.25):
            sim.geometry.add(lb.Box((x - 0.2, 24.6, -1), (x + 0.2, 31.4, 1)), kind="wall")
    sim.init("u", "0.04*sin(2*pi*(y+0.5)/64)*(1 + 0.5*sin(2*pi*(x+0.5)/64)), 0")
    sim.amr(**({"levels": levels, "block": block, "buffer": 2, "u_ref": UREF, "refine": 0.02, "every": 0} | amr))
    sim.finalize()
    return sim

@pytest.mark.parametrize("wale,levels,block,wall,alone", [
    (False, 1, 8, None, True), (False, 2, 4, None, True), (True, 1, 4, None, True), (True, 2, 8, None, True), (True, 2, 4, None, False), (False, 1, 8, "round", True), (False, 2, 8, "round", True),
    (True, 2, 8, "channel", True), (True, 2, 4, "channel", False), (False, 1, 8, "slot", False), (False, 2, 8, "slot", False)])
def test_the_cost_of_a_full_set_is_1_only_where_the_finest_level_is_alone(lb, device, wale, levels, block, wall, alone):
    """Not with a fluid cell of a parent whose children are all wall cells, nor with WALE, block = 4 and two or more levels."""
    sim = shear(lb, device, wale, levels, block, wall)
    sim.amr_regrid(tiles={l: [(i, j) for i in range(2**(l - 1) * 64 // block) for j in range(2**(l - 1) * 64 // block)] for l in range(1, levels + 1)})
    info = sim.amr_info()
    assert all(q["tiles"] == q["candidates"] for q in info["levels"]), "test case: not every block can have a tile"
    assert info["cost"] == 1.0 if alone else info["cost"] > 1.0, info["cost"]

@pytest.mark.parametrize("levels", [1, 2])
def test_the_planner_counts_a_full_set_as_alone_only_where_it_is(lb, device, levels):
    """the same start with and without WALE (block = 4). With two levels a full set costs more with WALE, so it is taken for fewer thresholds; with one level there is no difference."""
    full = {w: [is_full(shear(lb, device, w, levels, 4, refine=0.02 * 1.12**k)) for k in range(24)] for w in (False, True)}
    assert any(full[False]) and not all(full[False]), "test case: the thresholds do not span the choice"
    assert all(a or not b for a, b in zip(full[False], full[True]))
    assert (full[False] == full[True]) == (levels == 1), full

# the interval
@pytest.mark.parametrize("par,want", [
    (dict(levels=1, buffer=4, u_ref=0.05), 40),
    (dict(levels=2, buffer=4, u_ref=0.05), 20),
    (dict(levels=2, buffer=3, u_ref=0.07), 10),     # 10.7
    (dict(levels=1, buffer=2, u_ref=0.03), 33),     # 33.3
    (dict(levels=2, buffer=2, u_ref=0.9), 1),       # 0.56: at least 1
    (dict(levels=1, buffer=4, u_ref=0.026), 76),    # 76.9
    (dict(levels=1, buffer=4, u_ref=0.01), 80),     # 200: at most 80, the longest interval that was tested
], ids=lambda v: str(v) if isinstance(v, int) else "")
def test_every_none(lb, device, par, want):
    """floor(buffer / (2 u_ref 2^(L - 1))), at least 1 and at most 80. The evaluation of step n runs before that step, so it is counted by run(1) after run(n)."""
    sim = vortex(lb, device, **({"block": 8, "every": None, "refine": 0.15 * UREF / par["u_ref"], "fill": False} | par))
    sim.finalize()
    assert 0 < sim.amr_info()["levels"][-1]["tiles"] < sim.amr_info()["levels"][-1]["candidates"]   # not the longer interval of a full set
    for k in range(3):
        sim.run(until=(k + 1) * want)
        assert sim.amr_info()["regrids"] == k, sim.time
        sim.run(1)
        assert sim.amr_info()["regrids"] == k + 1, sim.time

def test_every_none_for_a_scalar_is_16(lb, device):
    sim = lb.Simulation(shape=(32, 32), lattice="D2Q9", collision=lb.TRT(viscosity=1 / 64), storage="f32", devices=device, modules=[lb.Thermal(tau=0.6)])
    sim.init("T", "1 + 0.3*exp(-0.5*(((x-12)/3)**2 + ((y-11)/3)**2))")
    sim.amr(levels=1, block=8, buffer=2, sensor="scalar", u_ref=1.0, refine=0.03, fill=False)
    for k in range(2):
        sim.run(until=16 * (k + 1))
        assert sim.amr_info()["regrids"] == k
        sim.run(1)
        assert sim.amr_info()["regrids"] == k + 1

def decaying(lb, device, **kw):
    """Waves that need every block at the start and, at this viscosity, fewer after some hundred steps."""
    return simulation(lb, device, (32, 32), "0.04*sin(2*pi*(y+0.5)/32) + 0.01*cos(2*pi*(x+0.5)/16), 0.03*sin(2*pi*(x+0.5)/32)", nu=0.1, **({"levels": 1, "refine": 0.02, "every": 2} | kw))

def is_full(sim):
    q = sim.amr_info()["levels"][-1]
    return q["tiles"] == q["candidates"]

@pytest.mark.parametrize("every,long", [(2, 640), (50, 800), (30, 660)])
def test_every_is_stretched_while_all_tiles_are_in_use(lb, device, every, long):
    """then only the multiples of every * max(16, ceil(640 / every)) are evaluated."""
    sim = decaying(lb, device, every=every)
    sim.finalize()
    assert is_full(sim)
    for k in range(2):
        sim.run(until=long * (k + 1))
        assert is_full(sim) and sim.amr_info()["regrids"] == k
        sim.run(1)
        assert sim.amr_info()["regrids"] == k + 1
        if not is_full(sim):
            break
    while is_full(sim) and sim.time < 6000:
        sim.run(long)
    assert not is_full(sim), "test case: no tile was ever given back"
    before = sim.amr_info()["regrids"]
    sim.run(5 * every)
    assert sim.amr_info()["regrids"] == before + 5   # a part of the tiles: the short interval again

# one run, in parts
def moving(lb, device, **kw):
    """3D: two columns of vorticity that a mean flow carries along, so that the set changes and a part of the gaps is filled; walls=True: past a cylinder."""
    u = "0.05 + 0.02*sin(2*pi*y/32)", ""
    for x, y, a in ((12, 11, 0.04), (38, 20, 0.03)):
        bump = f"exp(-0.5*(((x-{x})/3)**2 + ((y-{y})/3)**2))"
        u = u[0] + f" - {a}*((y-{y})/3)*{bump}", u[1] + f" + {a}*((x-{x})/3)*{bump}"
    return simulation(lb, device, BOX, f"{u[0]}, 0{u[1]}, 0", **({"every": 5, "refine": 0.3 if kw.get("walls", False) else 0.12} | kw))

@pytest.mark.parametrize("make", [moving, decaying])
@pytest.mark.parametrize("fill", [True, False])
def test_split_run(lb, device, make, fill):
    """run(n) against run(1) n times and against parts of other lengths."""
    n = 137 if make is moving else 657   # past the first evaluation of a set with every tile
    one, single, parts = (make(lb, device, fill=fill) for _ in range(3))
    one.run(n)
    for _ in range(n):
        single.run(1)
    for k in (2, 3, 7, 11, 1, 40, 64, n - 128):
        parts.run(k)
    assert parts.time == n and one.amr_info()["regrids"] > 0
    assert_same(state(one), state(single), "run(n) against run(1)")
    assert_same(state(one), state(parts), "run(n) against parts")

@pytest.mark.parametrize("every_out", [1, 7, 10])
def test_outputs_inside_a_run(lb, device, tmp_path, every_out):
    """The files hold the root, the restriction under the tiles included. They equal the fields between separate runs, and they do not change the run. 10 is a multiple of the interval of the sensor:
    the output of a step comes before its regrid."""
    h5py = pytest.importorskip("h5py")
    n = 60
    sim, twin, plain = moving(lb, device, outputs=(tmp_path / "out", every_out)), moving(lb, device), moving(lb, device)
    sim.run(n)
    plain.run(n)
    files = output_files(tmp_path / "out")
    assert sorted(files) == list(range(every_out, n + 1, every_out))
    for step, path in files.items():
        twin.run(until=step)
        with h5py.File(path, "r") as f:
            for name in ("rho", "u"):
                got = f[f"VTKHDF/PointData/{name}"][...]
                want = np.swapaxes(np.asarray(twin.field(name)), 0, 2)   # z, y, x in the file
                assert np.array_equal(got, want), (name, step)
    assert_same(state(sim), state(plain), "with and without outputs")

@pytest.mark.parametrize("every", [2**58, 2**60, 2**64 - 1])
def test_a_very_long_interval(lb, device, every):
    """With every tile in use the interval is at least 16 * every, which does not fit into 64 bits here. It means never. (A build with the overflow divides by zero and ends the process.)"""
    sim, never = decaying(lb, device, every=every), decaying(lb, device, every=0)
    for s in (sim, never):
        s.finalize()
        assert is_full(s)
        s.run(130)
    assert sim.amr_info()["regrids"] == 0
    assert_same(state(sim), state(never), "every = 0")

def test_ctrl_c_leaves_a_state_to_go_on_from(lb, device):
    """As the STOP file, at a step that nobody can foresee."""
    sim = moving(lb, device)
    sim.finalize()
    sim.run(3)
    timer = threading.Timer(0.3, lambda: signal.raise_signal(signal.SIGINT))
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            sim.run(200000)
    finally:
        timer.cancel()
    at = sim.time
    assert 3 < at < 200000
    twin = moving(lb, device)
    twin.run(at)
    assert_same(state(sim), state(twin), f"stopped at {at}")
    for s in (sim, twin):
        s.run(23)
    assert_same(state(sim), state(twin), "after the stop")

# accuracy
def shear_wave(n):
    return f"0.05*sin(2*pi*(y+0.5)/{n}), 0"

def taylor_green(n):
    a = f"2*pi*(x+0.5)/{n}"
    return f"0.05*sin({a})*cos({a.replace('x', 'y')}), -0.05*cos({a})*sin({a.replace('x', 'y')})"

@pytest.mark.parametrize("flow,refine", [(shear_wave, 0.085), (taylor_green, 0.17)])
def test_accuracy_with_filling(lb, device, flow, refine):
    """A decaying wave on 64^2 root cells: the rms difference of the velocity from the uniform fine grid with filling is at most 1.1 times that without."""
    n, steps, nu = 64, 400, 1 / 64
    error, share = {}, {}
    fine = simulation(lb, device, (2 * n, 2 * n), flow(2 * n), nu=2 * nu)
    fine.run(2 * steps)
    # The root holds the restriction of the tiles, which is cubic and no mean of the children. So the reference on the root cells is the root of a run with every tile, which is the fine grid bit for bit.
    whole = simulation(lb, device, (n, n), flow(n), nu=nu, levels=1, buffer=2, refine=1e-6, every=0)
    whole.run(steps)
    assert is_full(whole) and np.array_equal(np.squeeze(np.asarray(whole.amr_composite("u"))), np.squeeze(np.asarray(fine.field("u"))))
    want = np.asarray(whole.field("u"), dtype=np.float64)
    for fill in (False, True):
        sim = simulation(lb, device, (n, n), flow(n), nu=nu, levels=1, buffer=2, refine=refine, every=20, fill=fill)
        most = []
        while sim.time < steps:
            sim.run(20)
            most.append(sim.amr_info()["levels"][0]["tiles"] / 256)
        error[fill] = float(np.sqrt(np.mean((np.asarray(sim.field("u"), dtype=np.float64) - want) ** 2)) / 0.05)
        share[fill] = most
    coarse = simulation(lb, device, (n, n), flow(n), nu=nu)
    coarse.run(steps)
    error["coarse"] = float(np.sqrt(np.mean((np.asarray(coarse.field("u"), dtype=np.float64) - want) ** 2)) / 0.05)
    print(flow.__name__, "error / U:", error, "refined share without and with filling:", np.mean(share[False]), np.mean(share[True]))
    assert 0 < np.mean(share[False]) < np.mean(share[True]), "test case: nothing was filled"
    assert error[True] <= 1.1 * error[False], error

def test_accuracy_with_a_part_of_the_gaps_filled(lb, device):
    """3D, the vortices of moving() for 100 steps: neither run has every tile (max_tiles is one below), so both have an error. The rms difference from the root of a run with every tile is at most 1.1 times that without filling."""
    whole = moving(lb, device, levels=1, refine=1e-6, every=0)
    whole.run(100)
    assert is_full(whole)
    want, error, most = np.asarray(whole.field("u"), dtype=np.float64), {}, {}
    for fill in (False, True):
        sim = moving(lb, device, levels=1, max_tiles=[191], fill=fill)
        most[fill] = []
        for _ in range(10):
            sim.run(10)
            most[fill].append(sim.amr_info()["levels"][0]["tiles"])
        assert max(most[fill]) < 191
        error[fill] = float(np.sqrt(np.mean((np.asarray(sim.field("u"), dtype=np.float64) - want) ** 2)) / 0.05)
    print("error / U without and with filling:", error, "tiles:", most)
    assert np.mean(most[False]) < np.mean(most[True]), "test case: nothing was filled"
    assert 0 < error[True] <= 1.1 * error[False], error
