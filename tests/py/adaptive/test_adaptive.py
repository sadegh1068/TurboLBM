# sim.amr: the finest level against the uniform grid of its resolution, the set of tiles against the numpy reference in reference.py, what a regrid does to the cells, capacity, nesting, blocks that stay coarse, and the readers.
# The regrid of step n runs before step n, so it has not happened yet after run(n). every=NEVER leaves only the evaluation at step 0. The tests run with both forms of storage: whole levels as one grid, and tile by tile.
import numpy as np
import pytest

from adaptive import reference as ref
from adaptive.reference import tiles_of

NEVER = 10**8
ALL = 10**6      # max_tiles: more than there are candidates ("at most all")
TINY = 1e-7      # a threshold that every block with any gradient passes
UREF = 0.05

@pytest.fixture(autouse=True, params=["whole", "slots"])
def storage(request, monkeypatch):
    monkeypatch.setenv("TURBOLBM_AMR_TILES", request.param)

# Every viscosity and tau is a dyadic number, so that tau of level l is the same f32 number whether it is derived from the unrefined grid or declared for the uniform grid of that level.
class Case:
    def __init__(self, lattice, shape, levels, collision, thermal=False, walls=False):
        self.lattice, self.shape, self.levels, self.collision, self.thermal, self.walls = lattice, shape, levels, collision, thermal, walls
        self.dim, self.block = len(shape), 4
        self.root = tuple(shape) + (1,) * (3 - self.dim)
        self.periodic = (True, not walls, True)
        self.names = ("rho", "u") + (("T",) if thermal else ())

    def kinds(self):
        k = np.zeros(self.root, int)
        if self.walls:
            k[:, 0] = k[:, -1] = ref.WALL
        return k

    def spec(self, **kw):
        return ref.Spec(**({"dim": self.dim, "block": self.block, "root": self.root, "periodic": self.periodic, "levels": self.levels, "buffer": 2, "kinds": self.kinds()} | kw))

CASES = {
    "d2q9": Case("D2Q9", (32, 24), 2, "TRT"),
    "d3q19": Case("D3Q19", (16, 12, 8), 1, "SRT"),
    "scalar": Case("D2Q9", (32, 24), 2, "SRT", thermal=True),
    "walls": Case("D2Q9", (32, 24), 2, "TRT", walls=True),
}
PERIODIC = ["d2q9", "d3q19", "scalar"]

def flow(c, kind, rc=3.0):
    """{field: expression in root coordinates x, y, z}. waves: gradients in every block; vortex: a Gaussian vortex on a mean flow, so that a part of the domain is refined; spot: the same without the
    mean flow; rest; uniform."""
    nx, ny, nz = c.root
    if kind == "rest":
        out = {"u": "0, 0"}
    elif kind == "uniform":
        out = {"u": "0.05, 0"}
    elif kind == "waves":
        out = {"u": f"0.03*sin(2*pi*y/{ny}) + 0.01*cos(4*pi*x/{nx}), 0.02*sin(2*pi*x/{nx} + 0.7)"}
    else:
        r2 = f"(((x-{0.4 * nx})/{rc})**2 + ((y-{0.45 * ny})/{rc})**2)"
        mean = ("0.08", "0.01") if kind == "vortex" else ("0", "0")
        out = {"u": f"{mean[0]} - 0.04*((y-{0.45 * ny})/{rc})*exp(-0.5*{r2}), {mean[1]} + 0.04*((x-{0.4 * nx})/{rc})*exp(-0.5*{r2})"}
    if c.dim == 3:
        out["u"] += {"waves": f" + 0.01*sin(2*pi*z/{nz}), 0.01*cos(2*pi*x/{nx})", "vortex": f", 0.01*exp(-0.5*{r2})" if kind == "vortex" else ""}.get(kind, ", 0")
    if c.thermal:   # T is not T_ref = 1: there every stored population of the scalar would be zero
        out["T"] = {"waves": f"1 + 0.2*sin(2*pi*x/{nx})*cos(2*pi*y/{ny})", "vortex": f"1 + 0.3*exp(-0.5*{r2})" if kind == "vortex" else ""}.get(kind, "1.3")
    return out

def on_level(expr, level):
    """The expression in the cell index of a uniform grid of the cell size of `level`: x_root = (x + 1/2) / 2^level - 1/2."""
    h, s = 0.5 ** level, 0.5 - 0.5 ** (level + 1)
    for a in "xyz":
        expr = expr.replace("exp", "EXP").replace(a, f"({h!r}*{a.upper()} - {s!r})").replace("EXP", "exp")
    return expr.replace("X", "x").replace("Y", "y").replace("Z", "z")

def make(lb, device, name, kind, uniform=0, rc=3.0, **amr):
    """The case with `amr` settings, or without any; uniform=l: the uniform grid of the cell size of level l."""
    c, k = CASES[name], 2 ** uniform
    nu = k / 64
    mods = [lb.Thermal(tau=0.5 + 0.0625 * k, T0=1.0, T_ref=1.0)] if c.thermal else None
    sim = lb.Simulation(shape=tuple(n * k for n in c.shape), lattice=c.lattice, collision=getattr(lb, c.collision)(viscosity=nu), storage="f32", devices=device, modules=mods)
    if c.walls:
        sim.boundary("y-", lb.Wall())
        sim.boundary("y+", lb.Wall())
    for f, e in flow(c, kind, rc).items():
        sim.init(f, on_level(e, uniform) if uniform else e)
    if amr:
        sim.amr(**({"levels": c.levels, "block": c.block, "sensor": "vorticity", "u_ref": UREF, "every": NEVER, "buffer": 2, "dwell": 2, "max_tiles": ALL, "fill": False} | amr))
    return sim, c

def get(sim, c, name):
    a = np.asarray(sim.field(name))
    return a.reshape(a.shape[:3] + ((-1,) if name == "u" else ()))

def level_field(sim, c, name, level):
    """amr_field with its documented form: (tiles, array (n, 2B, 2B, 2B or 1[, C])), the tiles those of amr_tiles."""
    tiles, a = sim.amr_field(name, level)
    tiles, a = [tuple(int(v) for v in t) + (0,) * (3 - c.dim) for t in np.asarray(tiles)], np.asarray(a)
    w = 2 * c.block
    assert a.shape == (len(tiles), w, w, w if c.dim == 3 else 1) + ((c.dim,) if name == "u" else ()), (name, level, a.shape)
    assert tiles == tiles_of(sim, level, c.dim)
    return tiles, a

def state(sim, c):
    """Everything the front end shows of the state: the root, the sets of tiles, the fields of the tiles."""
    s = {("root", n): get(sim, c, n).copy() for n in c.names}
    for l in range(1, c.levels + 1):
        s["tiles", l] = np.array(tiles_of(sim, l, c.dim), dtype=np.int64).reshape(-1, 3)
        for n in c.names:
            s[l, n] = level_field(sim, c, n, l)[1].copy()
    return s

def assert_same(a, b, what=""):
    assert a.keys() == b.keys()
    for k in a:
        assert a[k].shape == b[k].shape, (what, k, a[k].shape, b[k].shape)
        assert a[k].tobytes() == b[k].tobytes(), (what, k, float(np.abs(a[k].astype(float) - b[k]).max()))

def sets(sim, c):
    return [set(tiles_of(sim, l, c.dim)) for l in range(1, c.levels + 1)]

def pick(c, tiles):
    """The argument of amr_regrid: blocks with as many indices as the lattice has dimensions."""
    return {l: [b[:c.dim] for b in sorted(t)] for l, t in tiles.items()}

def counters(sim):
    return {k: v for k, v in sim.amr_info().items() if k != "seconds"}

@pytest.mark.parametrize("name", PERIODIC)
def test_all_tiles_equal_the_uniform_fine_grid(lb, device, name):
    """All tiles are switched on by the sensor at step 0, so that every level starts from the initial expressions and not from an interpolation. The finest level is then the uniform
    grid of its resolution bit for bit: the initial fields are the same doubles before their rounding, tau is the same number, and every ghost cell is a copy."""
    sim, c = make(lb, device, name, "waves", refine=TINY)
    fine, _ = make(lb, device, name, "waves", uniform=c.levels)
    sim.finalize()
    full = set(np.ndindex(*c.spec().candidates(c.levels)))
    done = 0
    for n in (0, 1, 2, 5):
        if n > done:
            sim.run(n - done)
            fine.run((n - done) * 2 ** c.levels)
            done = n
        assert sets(sim, c)[-1] == full
        for f in c.names:
            want = get(fine, c, f)
            tiles, a = level_field(sim, c, f, c.levels)
            assert np.ptp(want) > (1e-6 if f == "rho" and n else 0.0 if f == "rho" else 1e-3) or (f == "rho" and n == 0)
            diff = max(float(np.abs(v.astype(float) - ref.crop(want, c.block, b, c.dim)).max()) for b, v in zip(tiles, a))
            assert all(v.tobytes() == ref.crop(want, c.block, b, c.dim).tobytes() for b, v in zip(tiles, a)), (f, "root step", n, "largest difference", diff)
            comp = np.asarray(sim.amr_composite(f))
            assert comp.shape == want.shape and comp.tobytes() == np.ascontiguousarray(want).tobytes(), (f, n, comp.shape)

@pytest.mark.parametrize("name", ["d2q9", "d3q19"])
def test_tiles_that_fill_a_box_equal_a_static_patch(lb, device, name):
    """Coarse-fine faces: with a region and a tiny threshold the tiles of level 1 fill the region exactly. A static patch on the same box has the same ghost cells and the same arithmetic.
    The limit is 2e-6: rounding of sums of populations of order 1 over 6 root steps; the test prints what it finds."""
    lo, hi = ((8, 4), (24, 16)) if name == "d2q9" else ((4, 4, 0), (12, 8, 8))
    sim, c = make(lb, device, name, "waves", levels=1, refine=TINY, region=(lo, hi))
    patch, _ = make(lb, device, name, "waves")
    p = patch.add_refinement(lo, hi)
    sim.run(6)
    patch.run(6)
    lo3 = tuple(lo) + (0,) * (3 - c.dim)
    tiles = tiles_of(sim, 1, c.dim)
    assert len(tiles) == np.prod([(b - a) // c.block for a, b in zip(lo, hi)])
    worst = {}
    for f in c.names:
        w = np.asarray(patch.field(f, patch=p))
        w = w.reshape(w.shape[:3] + ((-1,) if f == "u" else ()))
        for b, v in zip(*level_field(sim, c, f, 1)):
            at = tuple(b[a] - lo3[a] // c.block for a in range(3))
            worst[f] = max(worst.get(f, 0.0), float(np.abs(v.astype(float) - ref.crop(w, c.block, at, c.dim)).max()))
        worst["root " + f] = float(np.abs(get(sim, c, f).astype(float) - get(patch, c, f)).max())
    print(name, "tiles against a static patch:", worst)
    assert max(worst.values()) < 2e-6, worst

def walk(c):
    """Sets that differ at every step: single tiles, touching tiles, tiles across the periodic side, all tiles, none, and (two levels) a child whose parents nesting has to add."""
    all1 = list(np.ndindex(*c.spec().candidates(1)))
    out = [{1: all1[::5]}, {1: all1[1::3]}, {1: [all1[0], all1[-1]]}, {1: all1}, {1: []}]
    if c.levels == 2:
        all2 = list(np.ndindex(*c.spec().candidates(2)))
        out += [{2: [(7, 5, 0)]}, {2: [(0, 0, 0), (8, 5, 0)], 1: [(6, 3, 0)]}, {2: all2}, {1: all1[2::4]}, {2: all2[3::17]}]
    return out

@pytest.mark.parametrize("kind", ["rest", "uniform"])
@pytest.mark.parametrize("name", PERIODIC)
def test_constant_states(lb, device, name, kind):
    sim, c = make(lb, device, name, kind, refine=0.05)
    sim.run(1)
    assert sets(sim, c) == [set()] * c.levels   # no gradient, no tile
    worst = {}

    def note(where):
        for l in range(c.levels + 1):
            for f in c.names:
                a = (get(sim, c, f) if l == 0 else level_field(sim, c, f, l)[1]).astype(float)
                if a.size:
                    e = a - {"rho": 1.0, "T": 1.3}.get(f, 0.0)
                    if f == "u" and kind == "uniform":
                        e[..., 0] -= 0.05
                    worst[f, l] = max(worst.get((f, l), (0.0, 0)), (float(np.abs(e).max()), where))
    for i, tiles in enumerate(walk(c)):
        sim.amr_regrid(tiles=pick(c, tiles))
        assert sets(sim, c) == ref.forced(c.spec(), tiles).sets(), i
        note(i)
        sim.run(1 + i % 3)   # both parities of the root
        note(i)
    print(name, kind, "largest errors (field, level): (error, change)", worst)
    assert max(e for e, _ in worst.values()) < 1e-6, worst

def interpolated(a, dim):
    """The periodic root array at the cell centres of level 1, by quadratic interpolation per axis: the parent cell and its two neighbours, at -1/4 and +1/4 of a cell."""
    a = a.astype(np.float64)
    for ax in range(dim):
        m, p = np.roll(a, 1, ax), np.roll(a, -1, ax)
        two = [sum(w * v for w, v in zip((0.5 * t * (t - 1), 1 - t * t, 0.5 * t * (t + 1)), (m, a, p))) for t in (-0.25, 0.25)]
        a = np.stack(two, axis=ax + 1).reshape(a.shape[:ax] + (2 * a.shape[ax],) + a.shape[ax + 1:])
    return a

@pytest.mark.parametrize("name", PERIODIC)
def test_state_after_a_regrid(lb, device, name):
    """A regrid writes no cell of the root; a tile that stays keeps its cells bit for bit although its slot may change; rho, rho u and T of a new tile are the quadratic interpolation of its parent
    (they are linear in the populations and the rescaling of f_neq changes none of them). Tolerance 2e-6."""
    sim, c = make(lb, device, name, "waves", refine=0.9, levels=1)
    sim.run(1)
    all1 = list(np.ndindex(*c.spec().candidates(1)))
    first, second = set(all1[:3]) | set(all1[7::4]), set(all1[2:3]) | set(all1[5::3])
    assert first - second and second - first and first & second
    sim.amr_regrid(tiles=pick(c, {1: first}))
    sim.run(3)
    root = {f: get(sim, c, f).copy() for f in c.names}
    old = {f: dict(zip(*level_field(sim, c, f, 1))) for f in c.names}
    sim.amr_regrid(tiles=pick(c, {1: second}))
    new = {f: dict(zip(*level_field(sim, c, f, 1))) for f in c.names}
    assert set(new["rho"]) == second
    for f in c.names:
        assert get(sim, c, f).tobytes() == root[f].tobytes(), ("a regrid wrote the root", f)
        for b in first & second:
            assert new[f][b].tobytes() == old[f][b].tobytes(), ("a tile that stays", f, b)
    rho = interpolated(root["rho"], c.dim)
    want = {"rho": rho, "u": interpolated(root["rho"][..., None].astype(float) * root["u"], c.dim) / rho[..., None]}
    if c.thermal:
        want["T"] = interpolated(root["T"], c.dim)
    err = {f: max(float(np.abs(new[f][b] - ref.crop(want[f], c.block, b, c.dim)).max()) for b in second - first) for f in c.names}
    print(name, "new tiles against the interpolated root:", err)
    assert max(err.values()) < 2e-6, err

def initial(c, kind, what, level, rc=3.0):
    """The initial field on the uniform grid of the cell size of `level`, evaluated by numpy."""
    k = 2 ** level
    x, y, z = np.meshgrid(*(np.arange(n * k if a < c.dim else n, dtype=float) for a, n in enumerate(c.root)), indexing="ij")
    names = {"x": x, "y": y, "z": z, "pi": np.pi, "sin": np.sin, "cos": np.cos, "exp": np.exp}
    values = eval(f"({on_level(flow(c, kind, rc)[what], level)},)", {"__builtins__": {}}, names)   # the text comes from flow() above; its grammar is also valid Python
    parts = [np.broadcast_to(p, x.shape) for p in values]
    return np.stack(parts, -1) if what == "u" else parts[0]

A3 = [
    ("d2q9", "vorticity", dict(refine=0.12, coarsen=0.06)),
    ("d2q9", "gradient", dict(refine=0.17, coarsen=0.09)),
    ("scalar", "scalar", dict(refine=0.02, coarsen=0.01, u_ref=1.0)),
    ("walls", "vorticity", dict(refine=0.12, coarsen=0.06)),
    ("d3q19", "vorticity", dict(refine=0.25, coarsen=0.1)),
]

@pytest.mark.parametrize("name,sensor,par", A3, ids=lambda v: v if isinstance(v, str) else "")
def test_start(lb, device, name, sensor, par):
    """The set at step 0 is the one that repeating the definition gives on the initial expressions. On level 1 the cells at a coarse-fine face have a ghost neighbour that is an expression
    or an interpolation, equal to third order, so the case must keep its sets when both thresholds change by 1 %."""
    c = CASES[name]
    kind = "spot" if c.walls else "vortex"   # at a wall the solver's u of step 0 already holds the no-slip condition and differs from the expression: the flow is weak there (test_scheduled_* reads u instead)
    sim, _ = make(lb, device, name, kind, sensor=sensor, **par)
    sim.finalize()
    what = "T" if sensor == "scalar" else "u"
    want = ref.robust(lambda hi, lo: ref.start(c.spec(), lambda l: initial(c, kind, what, l), sensor, par.get("u_ref", UREF), hi, lo), par["refine"], par["coarsen"], tol=1e-2).sets()
    for l, w in enumerate(want, start=1):
        assert 0 < len(w) < np.prod(c.spec().candidates(l)), "test case: no tile, or all of them"
        got = set(tiles_of(sim, l, c.dim))
        assert got == w, (name, sensor, "level", l, "missing", sorted(w - got), "extra", sorted(got - w))

@pytest.mark.parametrize("name", ["d2q9", "d3q19", "walls"])
def test_scheduled_evaluations(lb, device, name):
    """One level, a vortex that travels: the set after each evaluation follows from the root velocity at that step, the set before it and the dwell counters. amr_regrid() gives the same as a scheduled evaluation."""
    every, hi, lo = 6, 0.3, 0.2
    by_schedule, c = make(lb, device, name, "vortex", levels=1, refine=hi, coarsen=lo, every=every)
    by_script, _ = make(lb, device, name, "vortex", levels=1, refine=hi, coarsen=lo)
    spec = c.spec(levels=1)

    def step(active, u):
        return ref.robust(lambda h, w: ref.regrid(spec, active, [ref.signals(ref.sensor(u, "vorticity", UREF, c.dim, c.periodic, c.kinds()), c.block, spec.buffer, h, w, c.dim)]), hi, lo, tol=1e-4).tiles
    by_script.finalize()
    active = step([{}], get(by_script, c, "u"))
    assert set(tiles_of(by_script, 1, c.dim)) == set(active[0])
    added = removed = 0
    by_schedule.run(1)
    by_script.run(1)
    for n in range(1, 13):
        for s in (by_schedule, by_script):
            assert set(tiles_of(s, 1, c.dim)) == set(active[0]), (name, "before the evaluation of step", n * every)
        by_schedule.run(every - 1)
        by_script.run(every - 1)
        new = step(active, get(by_schedule, c, "u"))
        added, removed = added + len(set(new[0]) - set(active[0])), removed + len(set(active[0]) - set(new[0]))
        active = new
        by_script.amr_regrid()
        by_schedule.run(1)
        by_script.run(1)
    assert added > 0 and removed > 0, "test case: the set never changed"
    assert set(tiles_of(by_schedule, 1, c.dim)) == set(active[0])
    assert_same(state_of_level_1(by_schedule, c), state_of_level_1(by_script, c), "scheduled against amr_regrid()")

def state_of_level_1(sim, c):
    s = {("root", n): get(sim, c, n).copy() for n in c.names}
    for n in c.names:
        tiles, a = level_field(sim, c, n, 1)
        s["tiles"], s[1, n] = np.array(tiles), a.copy()
    return s

MOVING = dict(refine=0.12, coarsen=0.06, every=6)

def test_capacity(lb, device):
    """Five slots: the five wanted blocks with the largest sensor maximum. The others are counted, and the run warns (once)."""
    sim, c = make(lb, device, "d2q9", "vortex", levels=1, refine=0.12, coarsen=0.06, max_tiles=5, every=20)   # 0.05 * 20 <= buffer: no other warning
    enough, _ = make(lb, device, "d2q9", "vortex", levels=1, refine=0.12, coarsen=0.06, every=20)
    sim.finalize()
    enough.finalize()
    spec = c.spec(levels=1)
    free = ref.start(spec, lambda l: initial(c, "vortex", "u", l), "vorticity", UREF, 0.12, 0.06)
    spec.capacity = [5]
    want = ref.robust(lambda hi, lo: ref.start(spec, lambda l: initial(c, "vortex", "u", l), "vorticity", UREF, hi, lo), 0.12, 0.06)
    assert len(free.tiles[0]) > 5 and want.dropped[0] > 0
    assert set(tiles_of(sim, 1, 2)) == set(want.tiles[0])
    info = sim.amr_info()
    assert info["levels"][0]["capacity"] == 5 and info["levels"][0]["tiles"] == 5 and info["dropped"] > 0
    one = len(sim.warnings())
    sim.amr_regrid()
    sim.amr_regrid()
    assert one == len(enough.warnings()) + 1 and len(sim.warnings()) == one, sim.warnings()
    assert set(tiles_of(sim, 1, 2)) == set(want.tiles[0])   # held tiles stay

def test_default_capacity(lb, device):
    """max_tiles: None is every candidate as long as the memory budget allows it, which these small domains never reach; an int holds for every level; a list gives one number per level."""
    for value, want in ((None, [48, 192]), (7, [7, 7]), ([9, 20], [9, 20]), (ALL, [48, 192])):
        sim, _ = make(lb, device, "d2q9", "rest", max_tiles=value, refine=0.05)
        sim.finalize()
        lv = sim.amr_info()["levels"]
        assert [q["capacity"] for q in lv] == want and [q["candidates"] for q in lv] == [48, 192], (value, lv)
    for levels, want in ((1, [6]), (2, [6, 24])):
        small = lb.Simulation(shape=(12, 8), lattice="D2Q9", collision=lb.TRT(viscosity=3 / 64), storage="f32", devices=device)
        small.amr(levels=levels, block=4, buffer=2)
        small.finalize()
        lv = small.amr_info()["levels"]
        assert [q["capacity"] for q in lv] == want and [q["candidates"] for q in lv] == want, lv

def test_cost(lb, device, monkeypatch):
    """The estimate of the wall time against a uniform fine grid grows with the refined share. With every block in use it is 1: the run is one on that grid. Above 1.1, here for blocks like those of a chess board, the run warns once, on a
    GPU and for 1e6 fine cells or more; no tile is taken away."""
    monkeypatch.delenv("TURBOLBM_AMR_TILES")   # a full level stored tile by tile keeps the cost of its edges

    def shear(n, refine, u):   # u: profile; @ goes from 0 to 2 pi over the box
        sim = lb.Simulation(shape=(n, n), lattice="D2Q9", collision=lb.TRT(viscosity=0.01), storage="f32", devices=device)
        sim.init("u", "0.04*" + u.replace("@", f"(2*pi*(y + 0.5)/{n})") + ", 0")
        sim.amr(levels=1, block=8, u_ref=0.04, refine=refine, every=0)
        sim.finalize()
        return sim, sim.amr_info()

    def warned(sim):
        return [w for w in sim.warnings() if "uniform grid of the finest cells" in w]
    few, some = shear(512, 0.2, "tanh(20*sin(@))")
    many, all_ = shear(512, 1e-7, "sin(@)")
    small, tiny = shear(64, 1e-7, "sin(@)")
    share = [q["levels"][0]["tiles"] / q["levels"][0]["candidates"] for q in (some, all_, tiny)]
    assert 0 < share[0] < 0.4 and share[1] > 0.8 and share[2] > 0.8, share
    assert 1 / 8 < some["cost"] < 1 <= all_["cost"] < 1.1 and tiny["cost"] >= 1, (some["cost"], all_["cost"], tiny["cost"])
    assert not warned(few) and not warned(small) and not warned(many)
    board = [(i, j) for i in range(64) for j in range(64) if (i + j) % 2 == 0]
    many.amr_regrid(tiles={1: board})
    assert many.amr_info()["cost"] > 1.1 and len(tiles_of(many, 1, 2)) == len(board)
    gpu = "cpu" not in str(device).lower()
    many.run(2)
    many.amr_regrid()
    assert len(warned(many)) == (1 if gpu else 0), many.warnings()

def test_nesting(lb, device):
    """One block of level 2 needs the four tiles of level 1 around its corner, the periodic side included; without the child the parents are not kept by a new choice of tiles."""
    sim, c = make(lb, device, "d2q9", "rest", refine=0.05)
    sim.run(1)
    for b in ((8, 6), (9, 6), (0, 0), (15, 11)):
        sim.amr_regrid(tiles={2: [b]})
        got = sets(sim, c)
        assert got == [c.spec().parents(2, b + (0,)), {b + (0,)}] and len(got[0]) == 4, (b, got)
    sim.amr_regrid(tiles={1: [(3, 3)]})
    assert sets(sim, c) == [{(3, 3, 0)}, set()]

def test_nesting_under_the_sensor(lb, device):
    """In a run that follows a vortex every tile of level 2 is nested after every regrid."""
    sim, c = make(lb, device, "d2q9", "vortex", **MOVING)
    seen = set()
    for _ in range(12):
        sim.run(MOVING["every"])
        s = sets(sim, c)
        seen.add(tuple(sorted(s[1])))
        assert s[1] and all(c.spec().parents(2, b) <= s[0] for b in s[1])
    assert len(seen) > 1

FACES = ["velocity_inlet", "equilibrium", "moving_wall", "thermal_inlet", "fixed_temperature_wall"]

@pytest.mark.parametrize("face", FACES)
def test_eligibility(lb, device, face):
    """A condition at x = 0 whose cells no tile may hold or touch, an outlet at x = 31, walls at y = 0 and 23. Every block passes the sensor; the first and the last column are never refined, the wall rows are.
    On level 2 the first column that needs only parents that can be refined is block 3 (cells 12 to 15 of level 1): block 2 grown by 2 cells enters the first tile. The thermal conditions ask for more distance,
    so there only the forbidden columns and the columns from 2 on are checked."""
    thermal = face in ("thermal_inlet", "fixed_temperature_wall")
    condition = {"velocity_inlet": lambda: lb.VelocityInlet((0.02, 0.0, 0.0)), "equilibrium": lambda: lb.EquilibriumBoundary(1.0, (0.02, 0.0, 0.0)), "moving_wall": lambda: lb.MovingWall((0.0, 0.02, 0.0)),
                 "thermal_inlet": lambda: lb.VelocityInlet((0.02, 0.0, 0.0), temperature=1.2), "fixed_temperature_wall": lambda: lb.Wall(temperature=1.2)}[face]()
    sim = lb.Simulation(shape=(32, 24), lattice="D2Q9", collision=lb.TRT(viscosity=3 / 64), storage="f32", devices=device, modules=[lb.Thermal(tau=0.75)] if thermal else None)
    sim.boundary("x-", condition)
    sim.boundary("x+", lb.PressureOutlet(density=1.0))
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.init("u", "0.02 + 0.01*sin(0.7*y) , 0.01*sin(0.5*x)")
    sim.amr(levels=2, block=4, buffer=2, u_ref=UREF, refine=TINY, every=NEVER, max_tiles=ALL)
    sim.finalize()
    kinds = np.zeros((32, 24, 1), int)
    kinds[:, 0] = kinds[:, -1] = ref.WALL
    kinds[0] = kinds[-1] = ref.OTHER
    spec = ref.Spec(2, 4, (32, 24, 1), (False, False, True), levels=2, buffer=2, kinds=kinds)
    got = [set(tiles_of(sim, l, 2)) for l in (1, 2)]
    assert {(i, j, 0) for i in range(1, 7) for j in range(6)} == spec.eligible(1)
    if thermal:
        assert {(i, j, 0) for i in range(2, 6) for j in range(1, 5)} <= got[0] <= spec.eligible(1), sorted(got[0])
        assert got[1] and all(spec.parents(2, b) <= got[0] for b in got[1])
    else:
        assert got[0] == spec.eligible(1)
        assert got[1] == {(i, j, 0) for i in range(3, 13) for j in range(12)}
    assert sim.amr_info()["blocked"] > 0
    sim.run(3)
    sim.amr_regrid(tiles={1: [(0, 2), (3, 2), (7, 2)]})   # a choice of tiles does not override it
    assert set(tiles_of(sim, 1, 2)) == {(3, 2, 0)}
    sim.run(2)
    assert np.isfinite(np.asarray(sim.field("u"))).all()

def test_children_without_parents_are_dropped(lb, device):
    """A block of level 2 needs four tiles of level 1; with three slots there neither it nor a parent gets a tile. Counted are the block and its four parents, whose level
    is the one without room."""
    sim, _ = make(lb, device, "d2q9", "rest", refine=0.05, max_tiles=[3, 20])
    sim.run(1)
    before = sim.amr_info()["dropped"]
    sim.amr_regrid(tiles={2: [(8, 6)]})
    assert sets(sim, CASES["d2q9"]) == [set(), set()] and before == 0 and sim.amr_info()["dropped"] == 5

def test_region(lb, device):
    """Only blocks inside the region are refined: (4, 5) to (23, 16) contains the columns 1 to 4 and the rows 2 to 3."""
    sim, c = make(lb, device, "d2q9", "waves", levels=1, refine=TINY, region=((4, 5), (23, 16)))
    sim.finalize()
    assert set(tiles_of(sim, 1, 2)) == {(i, j, 0) for i in range(1, 5) for j in (2, 3)}

def test_warning_when_the_flow_outruns_the_buffer(lb, device):
    """U_ref every 2^(L - 1) <= buffer, else a warning at finalisation. 0.05 * 20 * 2 = 2 is allowed, 0.05 * 21 * 2 is not."""
    n = []
    for every in (20, 21):
        sim, _ = make(lb, device, "d2q9", "rest", refine=0.05, every=every)
        sim.finalize()
        n.append(len(sim.warnings()))
    assert n[1] == n[0] + 1, n

AMR = dict(levels=1, block=4, buffer=2, u_ref=UREF, refine=0.05)

def box(lb, device, shape=(16, 16, 16), collision=None, **kw):
    return lb.Simulation(shape=shape, lattice="D3Q19", collision=collision or lb.SRT(viscosity=0.05), storage="f32", devices=device, **kw)

def test_refusal_does_not_depend_on_the_order(lb, device):
    sim = box(lb, device)
    sim.amr(**AMR)
    with pytest.raises(lb.ConfigurationError):
        sim.add_refinement((4, 4, 4), (12, 12, 12))
        sim.finalize()

PARAMETERS = {
    "levels_0": dict(levels=0),
    "coarsen_equal_refine": dict(coarsen=0.05),
    "coarsen_above_refine": dict(coarsen=0.06),
    "buffer_equal_block": dict(buffer=4),
    "block_odd": dict(block=5, buffer=2, shape=(20, 20, 20)),
    "block_below_4": dict(block=2, buffer=1),
    "shape_not_a_multiple": dict(shape=(16, 18, 16)),
}

@pytest.mark.parametrize("what", ["control"] + list(PARAMETERS))
def test_refused_parameters(lb, device, what):
    par = dict(PARAMETERS.get(what, {}))
    sim = box(lb, device, shape=par.pop("shape", (16, 16, 16)))
    if not hasattr(sim, "amr"):
        sim.amr()
    if what == "control":
        sim.amr(**AMR)
        sim.finalize()
        return
    with pytest.raises(lb.ConfigurationError) as e:
        sim.amr(**(AMR | par))
        sim.finalize()
    print(what, "->", e.value)

@pytest.mark.parametrize("name", PERIODIC)
def test_unchanged_set(lb, device, name):
    """Three runs with the same set of tiles: no regrid after step 0; an evaluation before every step; amr_regrid() and amr_regrid(tiles=the present set) between the steps. All states are equal bit for bit."""
    region = ((8, 4), (24, 20)) if CASES[name].dim == 2 else ((4, 4, 0), (12, 12, 8))
    par = dict(refine=TINY, region=region)
    quiet, c = make(lb, device, name, "waves", **par)
    each, _ = make(lb, device, name, "waves", every=1, **par)
    script, _ = make(lb, device, name, "waves", **par)
    quiet.run(9)
    each.run(9)
    for i in range(9):
        script.run(1)
        now = sets(script, c)
        script.amr_regrid(**({"tiles": pick(c, {l + 1: t for l, t in enumerate(now)})} if i % 2 else {}))
        assert sets(script, c) == now
    want = state(quiet, c)
    assert 0 < len(want["tiles", 1]) < np.prod(c.spec().candidates(1)) and len(want["tiles", c.levels])
    assert_same(want, state(each, c), "every = 1")
    assert_same(want, state(script, c), "amr_regrid")
    a, b = quiet.amr_info(), script.amr_info()
    assert (a["added"], a["removed"]) == (b["added"], b["removed"])

# the readers
def test_front_end_readers(lb, device):
    """amr_tiles, amr_info, amr_field and amr_composite against their documented form, on a set with two levels that covers a part of the domain."""
    sim, c = make(lb, device, "d2q9", "vortex", **MOVING)
    sim.run(4)
    s, spec = sets(sim, c), c.spec()
    info = sim.amr_info()
    assert set(info) >= {"block", "levels", "regrids", "added", "removed", "dropped", "blocked", "seconds"} and info["block"] == 4
    assert [q["level"] for q in info["levels"]] == [1, 2]
    for l, q in enumerate(info["levels"], start=1):
        tiles = tiles_of(sim, l, 2)
        ids = [spec.id(l, b) for b in tiles]
        assert ids == sorted(set(ids)) and 0 < len(tiles) < q["candidates"]
        assert q["tiles"] == len(tiles) and q["cells"] == len(tiles) * 8**2 and q["candidates"] == np.prod(spec.candidates(l)) == q["capacity"]
    for f in c.names:
        root, levels = get(sim, c, f), [level_field(sim, c, f, l) for l in (1, 2)]
        for target in (1, 2, None):
            got = np.asarray(sim.amr_composite(f, **({} if target is None else {"level": target})))
            want = ref.composite(root, levels, c.block, 2, target or 2)
            assert got.shape == want.shape and np.array_equal(got, want), (f, target, got.shape, want.shape)
    # the counters follow the changes of the set
    before, tiles = sim.amr_info(), {1: [(2, 2), (5, 4)], 2: [(10, 8)]}
    sim.amr_regrid(tiles=tiles)
    now, after = sets(sim, c), sim.amr_info()
    assert now == ref.forced(spec, {l: [b + (0,) for b in t] for l, t in tiles.items()}).sets()
    assert after["added"] - before["added"] == sum(len(n - o) for n, o in zip(now, s)) > 0
    assert after["removed"] - before["removed"] == sum(len(o - n) for n, o in zip(now, s)) > 0
    assert after["regrids"] > before["regrids"] and after["seconds"] >= before["seconds"] >= 0

def test_no_tiles(lb, device):
    """A level without tiles: empty arrays of the documented form, the composite is the repeated root, and the run equals a run without amr on the root bit for bit (such a level launches nothing)."""
    sim, c = make(lb, device, "d2q9", "waves", refine=0.9)
    plain, _ = make(lb, device, "d2q9", "waves")
    sim.run(5)
    plain.run(5)
    assert sets(sim, c) == [set(), set()]
    for f in c.names:
        assert get(sim, c, f).tobytes() == get(plain, c, f).tobytes(), f
        assert level_field(sim, c, f, 1)[1].shape[0] == level_field(sim, c, f, 2)[1].shape[0] == 0
        assert np.array_equal(np.asarray(sim.amr_composite(f)), ref.composite(get(plain, c, f), [], c.block, 2, 2))
    assert all(q["cells"] == q["tiles"] == 0 for q in sim.amr_info()["levels"])
