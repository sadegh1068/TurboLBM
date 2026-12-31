# Buoyancy (Thermal with beta and gravity) with fixed patches and with sim.amr. References: the exact state at rest, uniform grids and, bit for bit, runs that have to be the same.
#
# 2D, x periodic, walls at y = 0.5 and H + 0.5. The uniform fine grid has half the cell size and time step, set here by hand: viscosity and diffusivity double in its lattice units, gravity halves, twice the steps.
# Composites are compared at the fine resolution without the two wall layers of the coarse grid (4 rows).
import numpy as np
import pytest

NX, H, NU, ALPHA, G = 32, 38, 0.05, 0.07, 1.0e-3   # at rest: 0.9 at the lower wall, 1.1 at the upper one
BNX, BH, BNU, BG = 64, 94, 0.02, 4.0e-4            # a warm blob that rises
PATCH = ((8, 16), (24, 32))                        # whole blocks of 8 cells

@pytest.fixture(params=["whole", "slots"])
def storage(request, monkeypatch):
    monkeypatch.setenv("TURBOLBM_AMR_TILES", request.param)
    return request.param

def collision(lb, kind, nu):
    return {"srt": lb.SRT, "trt": lb.TRT, "mrt": lb.MRT}[kind](viscosity=nu)

def at_rest(lb, device, kind="srt", k=1):
    y = "(0.25 + 0.5*y)" if k == 2 else "y"
    sim = lb.Simulation(shape=(NX * k, H * k + 2), lattice="D2Q9", collision=collision(lb, kind, NU * k), devices=device, modules=[lb.Thermal(alpha=ALPHA * k, beta=1.0, gravity=(0.0, -G / k, 0.0))])
    sim.boundary("y-", lb.Wall(temperature=0.9))
    sim.boundary("y+", lb.Wall(temperature=1.1))
    sim.init("T", f"0.9 + 0.2*({y} - 0.5)/{H}")
    sim.init("rho", f"1.0 + {1.5 * G * 0.2 / H}*(({y} - {0.5 + H / 2})**2 - {H * H / 12.0})")   # d(rho / 3)/dy = beta g (T - T0)
    return sim

def blob(lb, device, k=1, beta=1.0, gravity=BG, T0=1.0, kind="trt"):
    x, y = ("(0.5*x - 0.25)", "(0.25 + 0.5*y)") if k == 2 else ("x", "y")
    sim = lb.Simulation(shape=(BNX * k, BH * k + 2), lattice="D2Q9", collision=collision(lb, kind, BNU * k), devices=device,
                        modules=[lb.Thermal(alpha=BNU * k, beta=beta, gravity=(0.0, -gravity / k, 0.0), T0=T0, T_ref=1.0)])
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.init("T", f"1.0 + 0.2*exp(-(({x} - 32)**2 + ({y} - 28)**2)/72.0)")
    return sim

def follow(sim, **kw):
    sim.amr(**(dict(levels=1, block=8, sensor="scalar", u_ref=0.2, refine=0.02, buffer=4, fill=False) | kw))
    return sim

def choose(sim, tiles, levels=1):
    sim.amr(levels=levels, block=8, every=0, fill=False)
    sim.amr_regrid(tiles=tiles)
    return sim

def composite(sim, name):
    """(array at the resolution of level 1, the cells that level 1 holds), for a coarse grid with or without fixed patches or tiles."""
    a = np.repeat(np.repeat(np.asarray(sim.field(name, patch=0) if len(sim.patches) > 1 else sim.field(name)), 2, axis=0), 2, axis=1)
    on = np.zeros(a.shape[:2], bool)
    for p in sim.patches[1:]:
        v = np.asarray(sim.field(name, patch=p["index"]))
        at = (slice(2 * p["lo"][0], 2 * p["lo"][0] + v.shape[0]), slice(2 * p["lo"][1], 2 * p["lo"][1] + v.shape[1]))
        a[at], on[at] = v, True
    return a[:, :, 0], on

def tile_composite(sim, name):
    a = np.asarray(sim.amr_composite(name, 1))[:, :, 0]
    on = np.zeros(a.shape[:2], bool)
    for i, j in sim.amr_tiles(1):
        on[16 * i:16 * (i + 1), 16 * j:16 * (j + 1)] = True
    return a, on

def speed(u):
    return float(np.sqrt((np.asarray(u, dtype=np.float64) ** 2).sum(axis=-1)).max())

def temperature_error(T, on):
    n = T.shape[1]
    y = np.where(on, 0.25 * np.ones(n) + 0.5 * np.arange(n) - 0.5, np.repeat(np.arange(n // 2), 2))   # the centre of the cell that gives the value, in coarse cells
    return float(np.abs(T - (0.9 + 0.2 * (y - 0.5) / H))[:, 2:-2].max())

@pytest.mark.parametrize("kind", ["srt", "trt", "mrt"])
def test_a_stratified_fluid_at_rest_stays_at_rest(lb, device, kind):
    """Faces along and across gravity, a fixed patch and tiles that change: no more spurious flow than on the uniform grids, times 3."""
    steps = 3000
    coarse, fine, patch, tiles = at_rest(lb, device, kind), at_rest(lb, device, kind, 2), at_rest(lb, device, kind), at_rest(lb, device, kind)
    patch.add_refinement((8, 10), (24, 30))
    sets = [[(0, 1), (1, 1), (1, 2)], [(1, 2), (2, 2), (2, 3), (3, 1)], [(0, 3), (1, 1), (2, 1), (3, 3)]]
    choose(tiles, {1: sets[0]})
    for sim, n in ((coarse, steps), (fine, 2 * steps), (patch, steps)):
        sim.run(n)
    for i in range(6):
        tiles.amr_regrid(tiles={1: sets[i % 3]})
        assert sorted(map(tuple, tiles.amr_tiles(1).tolist())) == sorted(sets[i % 3])
        tiles.run(steps // 6)
    limit_u = max(3 * speed(coarse.field("u")), 3 * speed(fine.field("u")), 2.0e-6)
    limit_T = max(3 * temperature_error(*composite(coarse, "T")), 2.0e-5)
    for name, get, sim in (("patch", composite, patch), ("tiles", tile_composite, tiles)):
        u, T = speed(get(sim, "u")[0][:, 2:-2]), temperature_error(*get(sim, "T"))
        print(f"{kind} {name}: |u| {u:.2e} (limit {limit_u:.2e}), T {T:.2e} (limit {limit_T:.2e})")
        assert u <= limit_u and T <= limit_T, name

def test_a_stratified_fluid_at_rest_stays_at_rest_on_two_levels(lb, device, storage):
    nested, tiles = at_rest(lb, device), at_rest(lb, device)
    nested.add_refinement((8, 10), (24, 30))
    nested.add_refinement((8, 8), (24, 32), parent=1)
    nested.run(3000)
    sets = [{1: [(1, 1), (1, 2), (2, 2)], 2: [(3, 3), (3, 4)]}, {1: [(1, 2), (2, 1), (2, 2)], 2: [(4, 3), (5, 3), (5, 4)]}]
    choose(tiles, sets[0], levels=2)
    for i in range(4):
        tiles.amr_regrid(tiles=sets[i % 2])
        tiles.run(750)
    assert len(tiles.amr_tiles(2)) == 3
    got = [speed(nested.field("u", patch=p)) for p in (1, 2)] + [speed(np.asarray(tiles.amr_composite("u"))[:, 4:-4])]
    print("largest |u|: patches, tiles", got)
    assert max(got) <= 5.0e-6

def in_3d(lb, device, storage, init):
    """24 x 24 cells, periodic, and walls at z = 0.5 and H + 0.5; gravity along z."""
    sim = lb.Simulation(shape=(24, 24, H + 2), lattice="D3Q19", collision=lb.TRT(viscosity=NU), storage=storage, devices=device, modules=[lb.Thermal(alpha=ALPHA, beta=1.0, gravity=(0.0, 0.0, -G))])
    rest = init == "rest"
    sim.boundary("z-", lb.Wall(temperature=0.9) if rest else lb.Wall())
    sim.boundary("z+", lb.Wall(temperature=1.1) if rest else lb.Wall())
    sim.init("T", f"0.9 + 0.2*(z - 0.5)/{H}" if rest else "1.0 + 0.2*exp(-((x - 12)**2 + (y - 12)**2 + (z - 16)**2)/18.0)")
    if rest:
        sim.init("rho", f"1.0 + {1.5 * G * 0.2 / H}*((z - {0.5 + H / 2})**2 - {H * H / 12.0})")
    return sim

BOX = ((8, 8, 8), (16, 16, 24))   # whole blocks of 8 cells

@pytest.mark.parametrize("bits", ["f32", "f16s"])
def test_in_3d_a_stratified_fluid_at_rest_stays_at_rest(lb, device, bits):
    coarse, patch, tiles = (in_3d(lb, device, bits, "rest") for _ in range(3))
    patch.add_refinement(*BOX)
    choose(tiles, {1: [(1, 1, 1), (1, 1, 2)]})
    for sim in (coarse, patch, tiles):
        sim.run(1000)
    limit = max(3 * speed(coarse.field("u")), 2.0e-6)
    got = [speed(patch.field("u", patch=p)) for p in (0, 1)] + [speed(tiles.amr_composite("u"))]
    z = 7.75 + 0.5 * np.arange(32)
    T = np.asarray(patch.field("T", patch=1), dtype=np.float64)
    error = float(np.abs(T - (0.9 + 0.2 * (z - 0.5) / H)).max())
    print(f"{bits}: |u| patch grids and tiles {got}, limit {limit:.2e}; T error in the patch {error:.2e}")
    assert max(got) <= limit
    assert error <= max(3 * float(np.abs(np.asarray(coarse.field("T"), dtype=np.float64) - (0.9 + 0.2 * (np.arange(H + 2) - 0.5) / H))[:, :, 1:-1].max()), 2.0e-5)

@pytest.mark.parametrize("bits", ["f32", "f16s"])
def test_in_3d_tiles_over_a_box_equal_a_fixed_patch(lb, device, storage, bits):
    patch, tiles, coarse = (in_3d(lb, device, bits, "blob") for _ in range(3))
    patch.add_refinement(*BOX)
    follow(tiles, region=BOX, refine=1.0e-9)
    for sim in (patch, tiles, coarse):
        sim.run(200)
    assert len(tiles.amr_tiles(1)) == 2
    for name in ("T", "u", "rho"):
        a = np.asarray(tiles.amr_composite(name))[16:32, 16:32, 16:48]
        assert np.array_equal(a, np.asarray(patch.field(name, patch=1))), name
    rise = float(np.asarray(patch.field("u", patch=1))[..., 2].max())
    print(f"{bits}: largest u_z in the box {rise:.3e}, coarse grid {float(np.asarray(coarse.field('u'))[8:16, 8:16, 8:24, 2].max()):.3e}")
    assert rise > 1.0e-3

def test_a_rising_blob_is_nearer_to_the_uniform_fine_grid(lb, device):
    fine, coarse, patch, tiles = blob(lb, device, 2), blob(lb, device), blob(lb, device), follow(blob(lb, device))
    patch.add_refinement((16, 40), (48, 72))
    for sim, n in ((fine, 4000), (coarse, 2000), (patch, 2000), (tiles, 2000)):
        sim.run(n)
    box = (slice(32, 96), slice(78, 142))   # the patch, without the wall layers
    for name in ("T", "u"):
        f = np.asarray(fine.field(name), dtype=np.float64)[:, 1:-1, 0]
        mean = f.reshape(BNX, 2, BH, 2, -1).mean(axis=(1, 3)).repeat(2, axis=0).repeat(2, axis=1).reshape(f.shape)
        def error(get, sim, where=(slice(None), slice(None))):
            a, on = get(sim, name)
            on = on[:, 2:-2].reshape(on.shape[0], -1, *([1] * (f.ndim - 2)))
            return float(np.sqrt(np.mean((a[:, 2:-2] - np.where(on, f, mean))[where] ** 2)))
        e = {"coarse": error(composite, coarse), "tiles": error(tile_composite, tiles), "coarse, box": error(composite, coarse, box), "patch, box": error(composite, patch, box)}
        print(name, {k: f"{v:.2e}" for k, v in e.items()})
        assert e["tiles"] <= 0.6 * e["coarse"] and e["patch, box"] <= 0.6 * e["coarse, box"]
    info = tiles.amr_info()
    assert info["added"] > 0 and info["removed"] > 0

def state(sim):
    names = ("T", "u", "rho")
    if len(sim.patches) > 1:
        return [np.asarray(sim.field(n, patch=p)).tobytes() for n in names for p in range(len(sim.patches))]
    return [np.asarray(sim.amr_composite(n)).tobytes() for n in names] + [sim.amr_tiles(1).tobytes()]

def test_tiles_over_a_box_equal_a_fixed_patch(lb, device, storage):
    patch, tiles = blob(lb, device), follow(blob(lb, device), region=PATCH, refine=1.0e-9)
    patch.add_refinement(*PATCH)
    passive = blob(lb, device, beta=0.0)
    passive.add_refinement(*PATCH)
    for sim in (patch, tiles, passive):
        sim.run(200)
    for name in ("T", "u", "rho"):
        a, on = composite(patch, name)
        b, tiles_on = tile_composite(tiles, name)
        assert on.sum() == 32 * 32 and np.array_equal(on, tiles_on)
        assert np.array_equal(a, b), name
    assert not np.array_equal(composite(passive, "u")[0], composite(patch, "u")[0])

def test_without_a_tile_and_with_tiles_everywhere_the_run_is_that_of_the_uniform_grid(lb, device, storage):
    plain, none = blob(lb, device), choose(blob(lb, device), {1: []})
    for sim in (plain, none):
        sim.run(200)
    assert len(none.amr_tiles(1)) == 0
    for name in ("T", "u", "rho"):
        assert np.array_equal(plain.field(name), none.field(name)), name
    if storage == "slots":
        return   # only levels that are stored whole are filled up
    fine, full = blob(lb, device, 2), follow(blob(lb, device), fill=True)
    fine.run(400)
    full.run(200)
    level = full.amr_info()["levels"][0]
    assert level["tiles"] == level["candidates"]
    for name in ("T", "u", "rho"):
        assert np.array_equal(np.asarray(fine.field(name))[:, 1:-1, 0], tile_composite(full, name)[0][:, 2:-2]), name

def test_both_forms_of_storage_give_the_same_bits(lb, device, monkeypatch):
    got = []
    for form in ("whole", "slots"):
        monkeypatch.setenv("TURBOLBM_AMR_TILES", form)
        sim = follow(blob(lb, device), levels=2)
        sim.run(600)
        assert len(sim.amr_tiles(2)) > 0 and sim.amr_info()["added"] > 0 and all(level["whole"] == (form == "whole") for level in sim.amr_info()["levels"])
        got.append(state(sim) + [sim.amr_tiles(2).tobytes()])
    assert got[0] == got[1]

def refined(lb, device, mode, tmp=None, **kw):
    sim = blob(lb, device, **kw)
    if mode == "patch":
        sim.add_refinement(*PATCH)
    else:
        follow(sim, every=10)
    if tmp is not None:
        sim.checkpoint(tmp, every=10**9, keep=1)
    return sim

@pytest.mark.parametrize("mode", ["patch", "tiles"])
def test_parameters_that_change_in_the_run_and_a_restart(lb, device, storage, mode, tmp_path):
    down, none = (0.0, -1.5 * BG, 0.0), (0.0, 0.0, 0.0)
    old = refined(lb, device, mode)
    orders = ([("beta", 0.7), ("gravity", down), ("T0", 0.95)], [("gravity", none), ("beta", 0.0), ("T0", 0.95), ("gravity", down), ("beta", 0.7)], [("beta", 0.0), ("gravity", none), ("beta", 0.7), ("gravity", down), ("T0", 0.95)])
    runs = [refined(lb, device, mode, tmp_path / str(i)) for i in range(3)]
    old.run(50)
    now = []
    for sim, order in zip(runs, orders):
        sim.run(20)
        for name, value in order:
            sim.set_parameter(name, value)
        for name, bad in (("beta", (0.1, 0.2)), ("beta", float("nan")), ("gravity", (0.0, float("inf"), 0.0)), ("T0", float("nan"))):   # refused, and the old value stays
            with pytest.raises((lb.ConfigurationError, ValueError, TypeError)):
                sim.set_parameter(name, bad)
        sim.run(30)
        sim.write_checkpoint()
        now.append(state(sim))
        sim.run(30)
    assert now[0] == now[1] == now[2] != state(old)
    assert state(runs[0]) == state(runs[1]) == state(runs[2])
    for i in range(3):
        again = lb.Simulation.restart(str(tmp_path / str(i)))
        again.run(30)
        assert state(again) == state(runs[0]), i

@pytest.mark.parametrize("mode", ["patch", "tiles"])
def test_a_restart_while_beta_or_gravity_is_zero(lb, device, mode, tmp_path):
    down, none = (0.0, -BG, 0.0), (0.0, 0.0, 0.0)
    for name, off, on in (("beta", 0.0, 1.0), ("gravity", none, down)):   # set up with buoyancy: it can come back after the restart
        sim = refined(lb, device, mode, tmp_path / name)
        sim.run(20)
        sim.set_parameter(name, off)
        sim.run(20)
        sim.write_checkpoint()
        again = lb.Simulation.restart(str(tmp_path / name))
        for s in (sim, again):
            s.run(10)
        before = state(sim)
        assert state(again) == before
        for s in (sim, again):
            s.set_parameter(name, on)
            s.run(20)
        assert state(again) == state(sim) != before, name
    # Set up without it: gravity is the first name in the record of the run, and beta still has its old value when that is read.
    sim = refined(lb, device, mode, tmp_path / "b", gravity=0.0)
    sim.run(10)
    for name, value in (("gravity", none), ("beta", 0.0), ("gravity", down)):
        sim.set_parameter(name, value)
    sim.run(10)
    with pytest.raises(lb.ConfigurationError, match="cannot be switched on"):
        sim.set_parameter("beta", 1.0)
    sim.write_checkpoint()
    again = lb.Simulation.restart(str(tmp_path / "b"))
    with pytest.raises(lb.ConfigurationError, match="cannot be switched on"):
        again.set_parameter("beta", 1.0)
    for s in (sim, again):
        s.run(20)
    assert state(again) == state(sim)

@pytest.mark.parametrize("mode", ["patch", "tiles"])
def test_the_force_stays_when_the_smagorinsky_constant_changes(lb, device, mode):
    def make(cs):
        sim = refined(lb, device, mode)
        sim.add(lb.Subgrid("smagorinsky", cs))
        return sim
    declared, other, changed = make(0.17), make(0.10), make(0.10)
    changed.finalize()
    changed.set_parameter("les_cs", 0.17)
    for sim in (declared, other, changed):
        sim.run(60)
    assert state(declared) != state(other)
    assert state(declared) == state(changed)

@pytest.mark.parametrize("what, text", [("free slip", "wet faces"), ("regularised inlet", "wet faces"), ("sponge", "sponge"), ("interpolated", "interpolated")])
@pytest.mark.parametrize("mode", ["patch", "tiles"])
def test_what_does_not_go_with_a_temperature_stays_refused(lb, device, what, text, mode):
    sim = lb.Simulation(shape=(64, 64), lattice="D2Q9", collision=lb.SRT(viscosity=BNU), devices=device, modules=[lb.Thermal(alpha=BNU, beta=1.0, gravity=(0.0, -G, 0.0))])
    with pytest.raises(lb.ConfigurationError, match=text) as e:
        sim.boundary("y-", lb.Wall())
        sim.boundary("y+", lb.FreeSlip() if what == "free slip" else lb.Wall())
        if what in ("regularised inlet", "sponge"):
            sim.boundary("x-", lb.RegularisedInlet((0.02, 0.0, 0.0)) if what == "regularised inlet" else lb.VelocityInlet((0.02, 0.0, 0.0)))
            sim.boundary("x+", lb.PressureOutlet(1.0))
        if what == "sponge":
            sim.sponge("x+", thickness=10, strength=0.3)
        if what == "interpolated":
            sim.geometry.add(lb.Cylinder((48.3, 36.1, 0.0), 5.0, axis="z"), kind="wall", interpolated=True)
        if mode == "patch":
            sim.add_refinement((16, 16), (32, 32))
        else:
            follow(sim)
        sim.finalize()
    print(what, "->", e.value)
