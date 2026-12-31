# Checkpoints of a run with sim.amr: a restart goes on bit for bit, also in the other form of storage, and what an inconsistent checkpoint is refused for.
import re
import shutil

import h5py
import numpy as np
import pytest

from adaptive import reference as ref
from adaptive import test_adaptive as cases
from adaptive import test_adaptive_fill as filling
from adaptive import test_adaptive_front as front
from adaptive.reference import tiles_of

UREF = 0.05
TINY = 1e-7      # every block with a gradient is wanted
FILLED = 2**32 - 1   # the count of a tile that only filling has switched on

def with_root(sim, root):
    sim.checkpoint(str(root), 10**8)
    return sim

def only(sim, *drop):
    return {k: v for k, v in sim.amr_info().items() if k not in ("seconds", *drop)}

def level_tables(root):
    """(slots, idle) per level from the newest checkpoint."""
    text = sorted(root.glob("ckpt_*"))[-1].joinpath("checkpoint.toml").read_text()
    lists = [[int(v) for v in re.findall(r"\d+", m)] for m in re.findall(r"(?:slots|idle) = \[([^\]]*)\]", text)]
    names = re.findall(r"(slots|idle) = \[", text)
    slots, idle = [v for n, v in zip(names, lists) if n == "slots"], [v for n, v in zip(names, lists) if n == "idle"]
    return list(zip(slots, idle))

# the same bits as without the restart
@pytest.fixture(params=["whole", "slots", "whole, then slots", "slots, then whole"])
def forms(request, monkeypatch):
    """The form of storage before and after the restart: a function that switches to the second one."""
    first, then = (request.param.split(", then ") * 2)[:2]

    def use(form):
        if form == "slots":
            monkeypatch.setenv("TURBOLBM_AMR_TILES", "slots")
        else:
            monkeypatch.delenv("TURBOLBM_AMR_TILES", raising=False)
    use(first)
    return lambda: use(then)


@pytest.mark.parametrize("name,at", [("d2q9", 27), ("d2q9", 30), ("d3q19", 27), ("scalar", 27), ("walls", 27)])
def test_restart(lb, device, tmp_path, forms, name, at):
    """Across later regrids too. at = 30 is a multiple of `every`: the regrid of step 30 is not in the checkpoint and runs after the restart. The run in two parts also shows
    that splitting run() changes nothing."""
    par = dict(cases.MOVING) | (dict(sensor="scalar", u_ref=1.0, refine=0.02, coarsen=0.01) if name == "scalar" else dict(refine=0.3, coarsen=0.2) if name == "d3q19" else {})
    end = 73
    whole, c = cases.make(lb, device, name, "vortex", **par)
    whole.run(end)
    first, _ = cases.make(lb, device, name, "vortex", **par)
    with_root(first, tmp_path / "ck")
    first.run(at)
    first.write_checkpoint()
    middle, info = cases.state(first, c), only(first, "levels", "cost")
    forms()
    second = lb.Simulation.restart(tmp_path / "ck")
    assert second.time == at
    cases.assert_same(middle, cases.state(second, c), "directly after the restart")
    assert only(second, "levels", "cost") == info
    second.run(end - at)
    after = cases.state(second, c)
    assert any(middle["tiles", l].tobytes() != after["tiles", l].tobytes() for l in range(1, c.levels + 1)), "test case: no regrid changed the set after the restart"
    cases.assert_same(cases.state(whole, c), after, "at the end")
    assert only(second, "levels", "cost") == only(whole, "levels", "cost")
    first.run(end - at)
    cases.assert_same(cases.state(whole, c), cases.state(first, c), "one run against two")

def test_restart_with_regularised(lb, device, tmp_path, forms):
    """The strain that the hybrid collision keeps from one step to the next is in the checkpoint."""

    def make(root=None):
        sim = lb.Simulation(shape=(32, 32), lattice="D2Q9", collision=lb.Regularised(viscosity=5e-4, sigma=0.9), devices=device)
        sim.init("u", "0.04*sin(2*pi*y/32) - 0.04*((y-11)/3)*exp(-0.5*(((x-12)/3)**2 + ((y-11)/3)**2)), 0.04*((x-12)/3)*exp(-0.5*(((x-12)/3)**2 + ((y-11)/3)**2))")
        sim.amr(levels=2, block=4, every=6, u_ref=0.05, refine=0.03, buffer=2, fill=False)
        if root is not None:
            sim.checkpoint(str(root), 10**9)
        return sim

    def state(sim):
        out = [np.array(sim.field(n)) for n in ("rho", "u")]
        for level in (1, 2):
            tiles, a = sim.amr_field("u", level)
            out += [np.array(tiles), np.array(a)]
        return out

    whole = make()
    whole.run(21)
    first = make(tmp_path / "ck")
    first.run(9)
    first.write_checkpoint()
    forms()
    second = lb.Simulation.restart(tmp_path / "ck")
    second.run(12)
    for a, b in zip(state(whole), state(second)):
        assert a.shape == b.shape and a.tobytes() == b.tobytes()

def test_restart_with_open_faces(lb, device, tmp_path, forms):
    U = 0.04
    sim = lb.Simulation(shape=(64, 32), lattice="D2Q9", collision=lb.TRT(viscosity=0.02), storage="f32", devices=device)
    sim.boundary("y-", lb.EquilibriumBoundary(density=1.0, velocity=(U, 0.0, 0.0)))
    sim.boundary("y+", lb.PressureOutlet(density=1.0))
    sim.init("u", f"{U} + {U}*sin(6.2831853*y/16)*cos(6.2831853*x/16), {U}*cos(6.2831853*y/16)*sin(6.2831853*x/16)")
    sim.checkpoint(str(tmp_path / "ck"), 40)
    sim.amr(levels=2, block=4, buffer=2, u_ref=U, refine=0.05, every=8, max_tiles=10**6)
    sim.run(40)
    forms()
    second = lb.Simulation.restart(tmp_path / "ck")
    assert second.time == 40
    for s in (sim, second):
        s.run(24)
    assert front.fields(sim) == front.fields(second)

@pytest.mark.parametrize("at", [23, 40])
@pytest.mark.parametrize("walls", [False, True], ids=["periodic", "walls"])
def test_restart_with_filling(lb, device, tmp_path, walls, at):
    """at = 40 is a multiple of `every`: the regrid of that step follows after the restart."""
    end = 101
    whole, first = filling.moving(lb, device, walls=walls), with_root(filling.moving(lb, device, walls=walls), tmp_path / "ck")
    bare = filling.moving(lb, device, walls=walls, fill=False)
    whole.run(end)
    bare.run(end)
    assert sum(map(len, filling.sets(whole))) > sum(map(len, filling.sets(bare))), "test case: nothing was filled"
    first.run(at)
    first.write_checkpoint()
    second = lb.Simulation.restart(tmp_path / "ck")
    filling.assert_same(filling.state(first), filling.state(second), "directly after the restart")
    before = filling.sets(second)
    second.run(end - at)
    assert filling.sets(second) != before, "test case: the set did not change after the restart"
    filling.assert_same(filling.state(whole), filling.state(second), "uninterrupted against restarted")
    first.run(end - at)
    filling.assert_same(filling.state(whole), filling.state(first), "one run against two")

@pytest.mark.parametrize("at", [50, 640, 641])
def test_restart_while_every_is_stretched(lb, device, tmp_path, at):
    whole, first = filling.decaying(lb, device, refine=0.05), with_root(filling.decaying(lb, device, refine=0.05), tmp_path / "ck")   # tiles are given back at step 1280
    first.run(at)
    assert filling.is_full(first)
    first.write_checkpoint()
    second = lb.Simulation.restart(tmp_path / "ck")
    second.run(1400 - at)
    whole.run(1400)
    assert not filling.is_full(whole), "test case: no tile was given back after the restart"
    filling.assert_same(filling.state(whole), filling.state(second), "uninterrupted against restarted")

@pytest.mark.parametrize("make", [filling.moving, filling.decaying])
def test_a_stop_file_leaves_a_state_to_go_on_from(lb, device, tmp_path, make):
    """The stop ends the run at a step of its own choice (2 steps more than without tiles at most). There the state is that of a run that ended at this step."""
    sim = with_root(make(lb, device), tmp_path / "ck")
    sim.run(3)
    (tmp_path / "ck" / "STOP").write_text("stop\n")
    sim.run(1000)
    assert sim.stopped and sim.stop_reason == "file" and 3 < sim.time <= 3 + 102, sim.time
    at = sim.time
    twin = make(lb, device)
    twin.run(at)
    filling.assert_same(filling.state(sim), filling.state(twin), "at the stop")
    again = lb.Simulation.restart(tmp_path / "ck")   # the checkpoint that the stop has written
    assert again.time == at
    if (tmp_path / "ck" / "STOP").exists():
        (tmp_path / "ck" / "STOP").unlink()
    for s in (sim, twin, again):
        s.run(61)
        assert not s.stopped
    filling.assert_same(filling.state(sim), filling.state(twin), "after the stop")
    filling.assert_same(filling.state(again), filling.state(twin), "restarted after the stop")

@pytest.mark.parametrize("before", [0, 100])
@pytest.mark.parametrize("n", [102, 103, 202, 302])
def test_a_stop_is_not_lost_near_the_target(lb, device, tmp_path, n, before):
    """every = 0: nothing cuts the run into chunks but the stop itself. The request is there from the first chunk on, so the run ends before its target, also when 2 steps would remain."""
    sim = with_root(filling.moving(lb, device, every=0), tmp_path / "ck")
    sim.finalize()
    if before:
        sim.run(before)
    (tmp_path / "ck" / "STOP").write_text("stop\n")
    sim.run(n)
    assert sim.stopped and sim.stop_reason == "file" and before < sim.time < before + n, (sim.time, sim.stop_reason)
    assert lb.Simulation.restart(tmp_path / "ck").time == sim.time
    twin = filling.moving(lb, device, every=0)
    twin.run(sim.time)
    filling.assert_same(filling.state(sim), filling.state(twin), "at the stop")

def test_filled_counts_survive_a_restart(lb, device, tmp_path):
    first = with_root(filling.moving(lb, device, every=20), tmp_path / "ck")
    first.run(23)
    first.write_checkpoint()
    written = level_tables(tmp_path / "ck")
    assert any(FILLED in idle for _, idle in written) and any(0 in idle for _, idle in written)
    second = lb.Simulation.restart(tmp_path / "ck")
    tables = []
    for s in (first, second):   # both write to the same folder
        for d in (tmp_path / "ck").glob("ckpt_*"):
            shutil.rmtree(d)
        s.run(3)   # no regrid between 21 and 40
        s.write_checkpoint()
        tables.append(level_tables(tmp_path / "ck"))
    assert tables[0] == tables[1] == written
    for s in (first, second):
        s.run(40)
    filling.assert_same(filling.state(first), filling.state(second), "after two more regrids")

@pytest.mark.parametrize("fill", [False, True])
def test_the_counts_of_the_start_with_three_levels(lb, device, tmp_path, fill):
    """All dwell counters are 0 when the run starts, also those of tiles that only a child has kept on through the repetitions of the start; filled tiles have the count kFilled."""
    sim = with_root(filling.vortex(lb, device, levels=3, refine=0.13, coarsen=0.129, every=0, fill=fill), tmp_path / "ck")
    one = filling.vortex(lb, device, levels=1, refine=0.13, coarsen=0.129, every=0, fill=False)
    one.finalize()
    sim.finalize()
    assert len(sim.amr_tiles(3)) > 0 and len(sim.amr_tiles(1)) > len(one.amr_tiles(1)), "test case: no tile of level 1 is there for a child only"
    sim.run(1)
    sim.write_checkpoint()
    counts = {c for _, idle in level_tables(tmp_path / "ck") for c in idle}
    assert counts <= ({0, FILLED} if fill else {0}), counts
    assert not fill or FILLED in counts, "test case: nothing was filled"

CASES = {
    "periodic": dict(),
    "region": dict(region=((8, 4, 0), (36, 28, 8))),
    "walls and open faces": dict(walls=True),
}

@pytest.mark.parametrize("what", CASES)
def test_fill_adds_eligible_nested_tiles(lb, device, tmp_path, what):
    """Exactly the same state with and without filling: one checkpoint of a run without it, restarted twice, once with the stored parameter `fill` set. every = 0: nothing but this test chooses tiles."""
    par = CASES[what]
    around = not par.get("walls", False)
    spec = ref.Spec(3, 4, filling.BOX, (around, around, True), levels=2)
    probe = filling.moving(lb, device, every=0, fill=False, **par)   # what is eligible: a choice of all blocks keeps exactly these
    probe.finalize()
    probe.amr_regrid(tiles={l: [tuple(b) for b in np.ndindex(*spec.candidates(l))] for l in (1, 2)})
    eligible = filling.sets(probe)
    assert what == "periodic" or len(eligible[0]) < 192
    run = with_root(filling.moving(lb, device, every=0, fill=False, **par), tmp_path / "ck")
    added = 0
    for time in (12, 60):
        run.run(until=time)
        run.write_checkpoint()
        text = sorted((tmp_path / "ck").glob("ckpt_*"))[-1].joinpath("checkpoint.toml").read_text()
        assert len(re.findall(r"(?m)^\s*fill = false$", text)) == 1
        both = []
        for fill in ("false", "true"):
            copy = tmp_path / f"{time} {fill}"
            shutil.copytree(tmp_path / "ck", copy)
            sorted(copy.glob("ckpt_*"))[-1].joinpath("checkpoint.toml").write_text(re.sub(r"(?m)^(\s*)fill = false$", rf"\1fill = {fill}", text))
            both.append(lb.Simulation.restart(copy))
        free, filled = both
        filling.assert_same(filling.state(run), filling.state(free), "restart")
        filling.assert_same(filling.state(run), filling.state(filled), "restart with filling")
        for s in both:
            s.amr_regrid()
        a, b = filling.sets(free), filling.sets(filled)
        for l in (0, 1):
            assert a[l] <= b[l], (time, "level", l + 1, "missing", sorted(a[l] - b[l]))
            assert b[l] <= eligible[l], (time, "level", l + 1, "not eligible", sorted(b[l] - eligible[l]))
        assert all(spec.parents(2, t) <= b[0] for t in b[1]), time
        added += sum(len(y - x) for x, y in zip(a, b))
    assert added > 0, "test case: nothing was filled"

# the checkpoint

def test_restart_after_the_regrid_of_the_step(lb, device, tmp_path):
    """A checkpoint written after amr_regrid() at a scheduled step: the restart does not evaluate that step again."""
    first = with_root(front.make(lb, device, fill=False), tmp_path / "ck")
    first.run(30)
    first.amr_regrid()
    first.write_checkpoint()
    second = lb.Simulation.restart(tmp_path / "ck")
    for s in (first, second):
        s.run(20)
    assert front.fields(first) == front.fields(second) and only(first) == only(second)

@pytest.mark.parametrize("tiles", [{}, {1: [(2, 2)]}])
def test_restart_with_an_empty_level(lb, device, tmp_path, tiles):
    first = with_root(front.make(lb, device, every=20), tmp_path / "ck")
    first.run(5)
    first.amr_regrid(tiles=tiles)
    first.write_checkpoint()
    second = lb.Simulation.restart(tmp_path / "ck")
    assert len(second.amr_tiles(2)) == 0
    for s in (first, second):
        s.run(40)   # the regrids of steps 20 and 40: an empty level 1 gets its tiles first, level 2 one regrid later
    assert len(second.amr_tiles(2)) > 0 and front.fields(first) == front.fields(second) and only(first) == only(second)

def test_restart_that_switches_on_wall_tiles_later(lb, device, tmp_path):
    first = front.with_cylinder(lb, device, every=10)
    first = with_root(first[0] if isinstance(first, tuple) else first, tmp_path / "ck")
    first.run(4)
    first.amr_regrid(tiles={})
    first.write_checkpoint()
    second = lb.Simulation.restart(tmp_path / "ck")
    for s in (first, second):
        s.run(30)
    kinds = second.amr_field("celltype", 1)[1]
    assert len(np.unique(kinds)) >= 3 and len(second.amr_tiles(2)) > 0
    assert front.fields(first) == front.fields(second) and only(first) == only(second)

def test_the_dwell_counters_start_at_zero(lb, device, tmp_path):
    """Also those of the tiles of level 1 that only a child keeps on."""
    sim, one = with_root(front.make(lb, device, refine=0.2, coarsen=0.19, fill=False), tmp_path / "ck"), front.make(lb, device, levels=1, refine=0.2, coarsen=0.19, fill=False)
    one.finalize()
    sim.run(1)
    assert len(sim.amr_tiles(1)) > len(one.amr_tiles(1)) and len(sim.amr_tiles(2)) > 0
    sim.write_checkpoint()
    text = next((tmp_path / "ck").glob("ckpt_*/checkpoint.toml")).read_text()
    counters = re.findall(r"idle = \[([^\]]*)\]", text)
    assert len(counters) == 2 and all(set(re.findall(r"\d+", c)) == {"0"} for c in counters), counters

def filled(lb, device, root, **amr):
    sim = with_root(filling.moving(lb, device, **amr), root)
    sim.run(23)
    sim.write_checkpoint()
    return sim

def test_a_restart_in_another_form_warns(lb, device, tmp_path, monkeypatch):
    """Only levels stored whole are filled. So with `fill` the other form chooses other tiles, and the restart says so; in the same form, and without `fill`, there is nothing to say."""
    first = filled(lb, device, tmp_path / "ck")
    assert 0 < len(first.amr_tiles(2)) < first.amr_info()["levels"][1]["candidates"]
    bare = filled(lb, device, tmp_path / "bare", fill=False)
    same = lb.Simulation.restart(tmp_path / "ck")
    assert not [w for w in same.warnings() if "another way" in w]
    monkeypatch.setenv("TURBOLBM_AMR_TILES", "slots")
    other, plain = lb.Simulation.restart(tmp_path / "ck"), lb.Simulation.restart(tmp_path / "bare")
    (text,) = [w for w in other.warnings() if "another way" in w]
    assert "level 1 was stored whole" in text and "now tile by tile" in text
    assert not [w for w in plain.warnings() if "another way" in w]
    for sim in (first, same, other, bare, plain):
        sim.run(78)
    filling.assert_same(filling.state(first), filling.state(same), "in the same form")
    assert filling.sets(other) != filling.sets(first), "test case: the form made no difference"
    skip = lambda s: {k: v for k, v in s.items() if k != "info"}
    filling.assert_same(skip(filling.state(bare)) | {"info": 0}, skip(filling.state(plain)) | {"info": 0}, "without fill")

def test_a_restart_with_other_room_warns(lb, device, tmp_path):
    first = filled(lb, device, tmp_path / "ck")
    file = tmp_path / "ck" / "ckpt_000000000023" / "checkpoint.toml"
    text = file.read_text()
    file.write_text(re.sub(r"capacity = \d+", "capacity = 90", text, count=1))
    (w,) = [w for w in lb.Simulation.restart(tmp_path / "ck").warnings() if "another way" in w]
    assert "level 1 was stored whole, room for 90 tiles, now whole, room for " + str(first.amr_info()["levels"][0]["capacity"]) in w
    file.write_text(re.sub(r"capacity = \d+", "capacity = 4000000", text, count=1))
    with pytest.raises(ValueError, match="has room for 4000000 of"):
        lb.Simulation.restart(tmp_path / "ck")

def test_warnings_come_again_after_a_restart(lb, device, tmp_path):
    """No tile for a wanted block, and the narrow buffer. The step and the count are those of the restart."""
    sim = filled(lb, device, tmp_path / "ck", max_tiles=5, fill=False, buffer=2)
    dropped = sim.amr_info()["dropped"]
    assert dropped > 0 and any("there was no tile" in w for w in sim.warnings())
    again = lb.Simulation.restart(tmp_path / "ck")
    (w,) = [w for w in again.warnings() if "there was no tile" in w]
    assert f"up to the restart at step 23 there was no tile for {dropped} wanted block(s)" in w
    assert len([w for w in again.warnings() if "buffer = 2 is below 3 cells" in w]) == 1
    again.run(40)
    assert again.amr_info()["dropped"] > dropped and len([w for w in again.warnings() if "there was no tile" in w]) == 1

@pytest.mark.parametrize("what", ["les_cs", "wale", "f16s"])
def test_restart_of_models(lb, device, tmp_path, what):
    """A parameter set before the checkpoint, the lagged eddy viscosity of WALE, and 16-bit populations."""
    def make():
        sim = lb.Simulation(shape=(32, 32), lattice="D2Q9", collision=lb.TRT(viscosity=0.002) if what == "f16s" else lb.Regularised(viscosity=0.002, sigma=1.0), storage="f16s" if what == "f16s" else "f32", devices=device)
        if what != "f16s":
            sim.add(lb.Subgrid("wale", 0.5) if what == "wale" else lb.Subgrid("smagorinsky", 0.1))
        sim.init("u", "0.05*tanh((0.25 - abs((y + 0.5)/32 - 0.5))*30), 0.002*sin(6.2831853*(x + 0.5)/32)")
        sim.amr(levels=2, block=8, buffer=3, u_ref=0.05, refine=0.1, every=10, fill=False)
        return sim
    whole, first = make(), with_root(make(), tmp_path / "ck")
    for sim in (whole, first):
        sim.run(12)
        if what == "les_cs":
            sim.set_parameter("les_cs", 0.2)
        sim.run(11)
    first.write_checkpoint()
    second = lb.Simulation.restart(tmp_path / "ck")
    for sim in (whole, second):
        sim.run(40)
    assert len(second.amr_tiles(2)) > 0
    filling.assert_same(filling.state(whole), filling.state(second), what)

def test_checkpoint_format_and_refusals(lb, device, tmp_path):
    sim = with_root(front.make(lb, device, region=((0, 0), (28, 24))), tmp_path / "ck")
    sim.run(3)
    sim.write_checkpoint()
    d = tmp_path / "ck" / "ckpt_000000000003"
    file = d / "checkpoint.toml"
    text = file.read_text()
    assert "format_version = 4" in text and all(int(h5py.File(f).attrs["format_version"]) == 4 for f in d.glob("*.h5"))
    edits = {
        "without [amr]": (r"\[front_end\.amr\]", "[front_end.other]", "has no .amr. table"),
        "version 2": (r"format_version = 4", "format_version = 2", "has format_version 4, checkpoint.toml format_version 2"),
        "a version of the future": (r"format_version = 4", "format_version = 5", "is newer than the version 4"),
        "a tile that is missing": (r"slots = \[\s*\d+,\s*", "slots = [", "do not fit"),
        "a tile outside the level": (r"slots = \[\s*\d+", "slots = [ 4000000", "unknown or repeated tile"),
        "eligibility": (r"eligible = \[\s*\d+", "eligible = [ 3", "more eligible blocks"),
    }
    for what, (old, new, why) in edits.items():
        assert re.search(old, text), what
        file.write_text(re.sub(old, new, text, count=1))
        with pytest.raises(ValueError, match=why):
            lb.Simulation.restart(tmp_path / "ck")
    file.write_text(text)
    assert only(lb.Simulation.restart(tmp_path / "ck")) == only(sim)

def test_a_restart_without_room_for_the_tiles_is_refused(lb, device, tmp_path):
    sim = with_root(front.make(lb, device), tmp_path / "ck")
    sim.run(3)
    sim.write_checkpoint()
    file = tmp_path / "ck" / "ckpt_000000000003" / "checkpoint.toml"
    text = file.read_text()
    file.write_text(re.sub(r"max_tiles = \[[^\]]*\]", "max_tiles = [ 2 ]", text, count=1))
    with pytest.raises(ValueError, match="holds 48 tiles of level 1, this device has room for 2"):
        lb.Simulation.restart(tmp_path / "ck")
    file.write_text(re.sub(r"max_tiles = \[[^\]]*\]", "max_tiles = []", text, count=1))
    again = lb.Simulation.restart(tmp_path / "ck")
    assert [q["capacity"] for q in again.amr_info()["levels"]] == [48, 192] and "room for 192 of 192" in again.describe()

def test_a_checkpoint_with_damaged_walls_is_refused(lb, device, tmp_path):
    sim = lb.Simulation(shape=(32, 24), lattice="D2Q9", collision=lb.TRT(viscosity=1 / 64), storage="f32", devices=device)
    sim.geometry.add(lb.Cylinder((12.3, 11.6, 0.0), 3.3, axis="z"), kind="wall")
    sim.geometry.add(lb.Box((25, 8, -1), (27, 9, 1)), kind="moving_wall", velocity=(0, 0, 0))   # blocks that are not eligible
    sim.init("u", "0.04*sin(2*pi*(y+0.5)/24), 0")
    sim.checkpoint(str(tmp_path / "ck"), 10**8)
    sim.amr(levels=1, block=4, buffer=2, u_ref=UREF, refine=TINY, every=0)
    sim.run(2)
    sim.write_checkpoint()
    good = next((tmp_path / "ck").glob("ckpt_*"))
    with h5py.File(good / "patch_1.h5") as h:
        ids, words = h["wall_tiles"][:], h["wall_words"][:]
    n = len(words) // len(ids)
    assert len(ids) > 4 and len(sim.amr_tiles(1)) > 4
    refused = 6 + 8 * 2   # block (6, 2) holds the moving wall
    assert refused not in ids and refused > ids[0]
    text = (good / "checkpoint.toml").read_text()
    assert f"wall_tiles = {len(ids)}" in text
    other = words.copy()
    other[: n // 2] ^= 1
    moved = np.sort(np.append(ids[1:], refused))
    cases = {   # ids, words, the number in checkpoint.toml, the message
        "an entry less": (ids[1:], words[n:], len(ids), "has 7 wall_tiles, checkpoint.toml says 8"),
        "an entry less, the number too": (ids[1:], words[n:], len(ids) - 1, "differ from those of the list of walls"),
        "words without ids": (ids[:0], words, 0, "bytes of cell types for 0 blocks"),
        "ids without words": (ids, words[:0], len(ids), "0 bytes of cell types for 8 blocks"),
        "words cut short": (ids, words[:-1], len(ids), "bytes of cell types for 8 blocks"),
        "a block that is not eligible": (moved, words, len(ids), "has walls and is not eligible"),
        "not in order": (ids[::-1], words, len(ids), "not in ascending order"),
        "other cell types": (ids, other, len(ids), "differ from those of the list of walls"),
    }
    for k, (what, (i, w, count, why)) in enumerate({"nothing": (ids, words, len(ids), ""), **cases}.items()):
        root = tmp_path / f"bad{k}"
        shutil.copytree(good, root / good.name)
        with h5py.File(root / good.name / "patch_1.h5", "r+") as h:
            for name, v in (("wall_tiles", i), ("wall_words", w)):
                kind = h[name].dtype
                del h[name]
                h.create_dataset(name, data=np.asarray(v, dtype=kind))
        (root / good.name / "checkpoint.toml").write_text(text.replace(f"wall_tiles = {len(ids)}", f"wall_tiles = {count}"))
        if what == "nothing":
            lb.Simulation.restart(root)
            continue
        with pytest.raises(ValueError, match=why):
            lb.Simulation.restart(root)
