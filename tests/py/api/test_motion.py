import glob
import threading
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
SHAPE = (48, 32, 1)

def sim_of(lb, device, shape=SHAPE, **kw):
    return lb.Simulation(shape=shape, lattice="D2Q9", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device, **kw)

def body_mask(sim):
    return (sim.fields["celltype"].host() & 7) != 0

def state(sim):
    mask = np.array(body_mask(sim))
    rho = np.array(sim.fields["rho"].host())
    rho[mask] = 0.0
    return rho, np.array(sim.fields["u"].host()), mask

def osc_position(t):
    return (3.0 * np.sin(2 * np.pi * t / 250.0), 1.5 * np.sin(2 * np.pi * t / 250.0 + 0.3), 0.0)

def disc(lb):
    return lb.Sphere((24.0, 16.0, 0.0), 3.3)

def test_motion_table_moves_the_body(lb, device):
    sim = sim_of(lb, device)
    m = lb.Motion(position=([0.0, 30.0, 60.0], [(0.0, 0.0, 0.0), (2.4, 0.6, 0.0), (4.2, 0.6, 0.0)]), point=(20.0, 16.0, 0.0))
    sim.geometry.add(lb.Sphere((20.0, 16.0, 0.0), 3.3), kind="moving_wall", motion=m)
    mask0 = np.array(body_mask(sim))
    assert mask0.sum() > 20
    sim.run(60)
    mask1 = body_mask(sim)
    assert not np.array_equal(mask0, mask1)
    i, j = np.meshgrid(np.arange(SHAPE[0]), np.arange(SHAPE[1]), indexing="ij")
    want = ((i - 24.2) ** 2 + (j - 16.6) ** 2 <= 3.3 ** 2)[:, :, None]
    assert np.count_nonzero(mask1 != want) <= 10, "the mask is not the disc near x = 24.2, y = 16.6"

def test_motion_lambda_oscillating_disc_changes_cells(lb, device):
    calls = []
    caller = threading.get_ident()

    def pos(t):
        calls.append((threading.get_ident(), t))
        return osc_position(t)
    sim = sim_of(lb, device)
    sim.geometry.add(disc(lb), kind="moving_wall", motion=lb.Motion(position=lambda t: pos(t), point=(24.0, 16.0, 0.0)))
    mask0 = np.array(body_mask(sim))
    sim.run(100)
    assert sim.time == 100
    assert not np.array_equal(mask0, body_mask(sim)), "the cell set did not change"
    assert len(calls) >= 100, "the callable is evaluated at least once per step (the jump bound)"
    assert all(ident == caller for ident, _ in calls), "a callable ran on another thread than the caller"
    assert sim.warnings() == []

def test_motion_rotating_bar_table_angle(lb, device):
    sim = sim_of(lb, device)
    m = lb.Motion(angle=([0.0, 60.0], [0.0, 0.6]), axis="z", point=(24.0, 16.0, 0.0))
    sim.geometry.add(lb.Box((18.7, 14.7, -1.0), (29.3, 17.3, 1.0)), kind="moving_wall", motion=m)
    mask0 = np.array(body_mask(sim))
    sim.run(60)
    mask1 = body_mask(sim)
    assert not np.array_equal(mask0, mask1)
    i, j = np.meshgrid(np.arange(SHAPE[0]), np.arange(SHAPE[1]), indexing="ij")
    c, s = np.cos(0.6), np.sin(0.6)
    dx, dy = i - 24.0, j - 16.0
    qx, qy = c * dx + s * dy, -s * dx + c * dy
    want = ((np.abs(qx) <= 5.3) & (np.abs(qy) <= 1.3))[:, :, None]
    assert np.count_nonzero(mask1 != want) <= 12, "the mask is not the bar turned by 0.6 rad (right-handed about +z)"

def test_motion_table_equals_callable(lb, device):
    def run(motion):
        sim = sim_of(lb, device)
        sim.geometry.add(lb.Sphere((16.0, 16.0, 0.0), 3.3), kind="moving_wall", motion=motion)
        sim.run(60)
        return state(sim)
    table = lb.Motion(position=([0.0, 100.0], [(0.0, 0.0, 0.0), (8.0, 0.0, 0.0)]), point=(16.0, 16.0, 0.0))
    call = lb.Motion(position=lambda t: (0.08 * max(t, 0.0), 0.0, 0.0), point=(16.0, 16.0, 0.0))
    a, b = run(table), run(call)
    assert not np.array_equal(a[2], np.zeros_like(a[2]))
    for x, y, what in zip(a, b, ("rho", "u", "body mask")):
        assert np.array_equal(x, y), f"{what} differs between the table and the callable"

def test_motion_equals_cpp_result(lb, device):
    pkg = Path(lb.__file__).resolve().parent
    preset = pkg.parent.parent
    ref_dir = preset / "tests" / "l1" / "test-output" / "api" / "m311b_disc_ref"
    cands = [(int(p.stem.split("_")[1]), p) for p in ref_dir.glob("rho_*.bin") if p.stem.split("_")[1].isdigit()]
    if not cands:
        pytest.skip(f"no C++ reference in {ref_dir} (run turbolbm_m311b_tests of this build tree first)")
    step, rho_file = max(cands)
    exts = glob.glob(str(pkg / "_turbolbm*.pyd")) + glob.glob(str(pkg / "_turbolbm*.so"))
    if exts and rho_file.stat().st_mtime < max(Path(e).stat().st_mtime for e in exts):
        pytest.skip("C++ reference older than the extension module: run turbolbm_m311b_tests of this build tree first")
    sim = sim_of(lb, device)
    m = lb.Motion(position=([0.0, 30.0, 60.0], [(0.0, 0.0, 0.0), (2.4, 0.6, 0.0), (4.2, 0.6, 0.0)]), point=(20.0, 16.0, 0.0))
    sim.geometry.add(lb.Sphere((20.0, 16.0, 0.0), 3.3), kind="moving_wall", motion=m)
    sim.run(step)
    body = ((np.asarray(sim.fields["celltype"].host()) & 7) != 0)
    assert np.ascontiguousarray(body.transpose(2, 1, 0)).astype(np.uint8).tobytes() == (rho_file.parent / f"body_{step}.bin").read_bytes(), "the body mask differs from the C++ result"
    rho = np.array(sim.fields["rho"].host())
    rho[body] = 0.0
    rho = np.ascontiguousarray(rho.transpose(2, 1, 0))
    u = np.ascontiguousarray(np.asarray(sim.fields["u"].host()).transpose(3, 2, 1, 0))
    ref = np.frombuffer(rho_file.read_bytes(), dtype=np.float32).reshape(rho.shape).copy()
    ref[np.ascontiguousarray(body.transpose(2, 1, 0))] = 0.0
    assert rho.tobytes() == ref.tobytes(), "rho differs from the C++ result on fluid cells"
    assert u.tobytes() == (rho_file.parent / f"u_{step}.bin").read_bytes(), "u differs from the C++ result"

def test_motion_si_equals_lattice(lb, device):
    units = lb.Units(length=(8.0, 16), velocity=(2.0, 0.0625), density=(4.0, 1.0))

    def run(si):
        sim = sim_of(lb, device, shape=(40, 24, 1), units=units)
        if si:
            m = lb.Motion(position=([0.0, 1.0, 2.0], [(0.0, 0.0, 0.0), (1.0, 0.25, 0.0), (1.5, 0.25, 0.0)]), point=(5.0, 6.0, 0.0))
            sim.geometry.add(lb.Sphere((5.0, 6.0, 0.0), 1.6), kind="moving_wall", motion=m, si=True)
        else:
            m = lb.Motion(position=([0.0, 64.0, 128.0], [(0.0, 0.0, 0.0), (2.0, 0.5, 0.0), (3.0, 0.5, 0.0)]), point=(10.0, 12.0, 0.0))
            sim.geometry.add(lb.Sphere((10.0, 12.0, 0.0), 3.2), kind="moving_wall", motion=m)
        sim.run(80)
        return state(sim)
    a, b = run(True), run(False)
    assert a[2].sum() > 20
    assert not np.array_equal(a[2], np.zeros_like(a[2]))
    for x, y, what in zip(a, b, ("rho", "u", "body mask")):
        assert np.array_equal(x, y), f"{what}: si=True differs from the lattice declaration"
    sim = sim_of(lb, device)
    with pytest.raises(ValueError, match="IO-2"):
        sim.geometry.add(disc(lb), kind="moving_wall", motion=lb.Motion(position=([0.0, 1.0], [(0, 0, 0), (1, 0, 0)])), si=True)

def test_motion_callable_by_name(lb, device, tmp_path):
    def osc_disc(t):
        return osc_position(t)

    def declare(root):
        sim = sim_of(lb, device)
        sim.geometry.add(disc(lb), kind="moving_wall", motion=lb.Motion(position=osc_disc, point=(24.0, 16.0, 0.0)))
        sim.checkpoint(str(root), 10 ** 6)
        return sim
    a = declare(tmp_path / "A")
    a.run(120)
    ref = state(a)
    b = declare(tmp_path / "B")
    b.run(60)
    b.write_checkpoint()
    del b
    with pytest.raises((ValueError, lb.ConfigurationError), match="IO-19"):
        lb.Simulation.restart(tmp_path / "B")
    with pytest.raises((ValueError, lb.ConfigurationError), match="IO-19"):
        lb.Simulation.restart(tmp_path / "B", motions={"another_name": osc_disc})
    r = lb.Simulation.restart(tmp_path / "B", motions={"osc_disc": osc_disc})
    assert r.time == 60
    r.run(60)
    got = state(r)
    assert not np.array_equal(ref[2], np.zeros_like(ref[2]))
    for x, y, what in zip(ref, got, ("rho", "u", "body mask")):
        assert np.array_equal(x, y), f"{what} differs after the restart"

def test_motion_refusals(lb, device):
    m = lb.Motion(position=([0.0, 10.0], [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]), point=(24.0, 16.0, 0.0))
    sim = sim_of(lb, device)
    with pytest.raises(ValueError, match="IO-6"):
        sim.geometry.add(disc(lb), kind="wall", motion=m)
    sim = sim_of(lb, device, shape=(40, 40, 1))
    for k in range(3):
        sim.geometry.add(lb.Sphere((20.0, 6.0 + 10.0 * k, 0.0), 3.3), kind="moving_wall", motion=m)
    with pytest.raises(ValueError, match="IO-6"):
        sim.geometry.add(lb.Sphere((20.0, 36.0, 0.0), 3.3), kind="moving_wall", motion=m)
        sim.finalize()
    sim = sim_of(lb, device, wall_mode="implicit")
    with pytest.raises(lb.ConfigurationError, match="IO-6"):
        sim.geometry.add(disc(lb), kind="moving_wall", motion=m)
        sim.finalize()
    sim = sim_of(lb, device)
    with pytest.raises(ValueError):
        sim.geometry.add(disc(lb), kind="moving_wall", motion=lb.Motion(position=([0.0, 10.0, 5.0], [(0, 0, 0), (1, 0, 0), (2, 0, 0)])))

def test_motion_jump_bound(lb, device):
    def run(v, steps):
        sim = sim_of(lb, device)
        m = lb.Motion(position=([0.0, 20.0], [(0.0, 0.0, 0.0), (20.0 * v, 0.0, 0.0)]), point=(24.0, 16.0, 0.0))
        sim.geometry.add(disc(lb), kind="moving_wall", motion=m)
        return sim, steps
    sim, n = run(0.8, 10)
    with pytest.raises(lb.NumericalError, match="IO-6"):
        sim.run(n)
    assert sim.time == 0
    sim, n = run(0.3, 6)
    sim.run(n)
    assert sum("IO-6" in w for w in sim.warnings()) == 1
    sim, n = run(0.1, 6)
    sim.run(n)
    assert sum("IO-6" in w for w in sim.warnings()) == 0

def test_motion_si_callable_restart(lb, device, tmp_path):
    units = lb.Units(length=(8.0, 16), velocity=(2.0, 0.0625), density=(4.0, 1.0))

    def osc_si(ts):
        steps = ts * 64.0
        return (1.5 * np.sin(2 * np.pi * steps / 250.0), 0.75 * np.sin(2 * np.pi * steps / 250.0 + 0.3), 0.0)

    def declare(root):
        sim = sim_of(lb, device, units=units)
        sim.geometry.add(lb.Sphere((12.0, 8.0, 0.0), 1.65), kind="moving_wall", motion=lb.Motion(position=osc_si, point=(12.0, 8.0, 0.0)), si=True)
        sim.checkpoint(str(root), 10 ** 6)
        return sim
    a = declare(tmp_path / "A")
    a.run(120)
    ref = state(a)
    b = declare(tmp_path / "B")
    b.run(60)
    b.write_checkpoint()
    del b
    r = lb.Simulation.restart(tmp_path / "B", motions={"osc_si": osc_si})
    assert r.time == 60
    r.run(60)
    got = state(r)
    assert ref[2].sum() > 20
    for x, y, what in zip(ref, got, ("rho", "u", "body mask")):
        assert np.array_equal(x, y), f"{what} differs after the restart of an SI callable"

def test_motion_refused_on_the_face_layer_at_finalisation(lb, device):
    sim = sim_of(lb, device, shape=(32, 24, 1))
    sim.boundary("x+", lb.Wall())
    sim.geometry.add(lb.Sphere((28.0, 12.0, 0.0), 3.3), kind="moving_wall", motion=lb.Motion(position=([0.0, 100.0], [(0, 0, 0), (5, 0, 0)]), point=(28.0, 12.0, 0.0)))
    with pytest.raises(ValueError, match="IO-6"):
        sim.finalize()
    assert sim.time == 0

def test_callable_names_unique_python(lb, device):
    sim = sim_of(lb, device, shape=(48, 40, 1))
    sim.geometry.add(lb.Sphere((24.0, 8.0, 0.0), 3.3), kind="moving_wall", motion=lb.Motion(position=lambda t: (0.01 * t, 0.0, 0.0), point=(24.0, 8.0, 0.0)))
    with pytest.raises(ValueError, match="IO-19"):
        sim.geometry.add(lb.Sphere((24.0, 22.0, 0.0), 3.3), kind="moving_wall", motion=lb.Motion(position=lambda t: (0.01 * t, 0.0, 0.0), point=(24.0, 22.0, 0.0)))
    sim = sim_of(lb, device)
    with pytest.raises(ValueError, match="IO-19"):
        sim.geometry.add(lb.Box((18.7, 14.7, -1.0), (29.3, 17.3, 1.0)), kind="moving_wall", motion=lb.Motion(position=lambda t: (0.0, 0.0, 0.0), angle=lambda t: 0.001 * t, point=(24.0, 16.0, 0.0)))

def test_motion_restart_named_position_and_angle(lb, device, tmp_path):
    def pos_fn(t):
        return (1.5 * np.sin(2 * np.pi * t / 250.0), 0.0, 0.0)

    def ang_fn(t):
        return 0.2 * np.sin(2 * np.pi * t / 250.0)

    def declare(root):
        sim = sim_of(lb, device)
        sim.geometry.add(lb.Box((18.7, 14.7, -1.0), (29.3, 17.3, 1.0)), kind="moving_wall", motion=lb.Motion(position=pos_fn, angle=ang_fn, point=(24.0, 16.0, 0.0)))
        sim.checkpoint(str(root), 10 ** 6)
        return sim
    a = declare(tmp_path / "A")
    a.run(120)
    ref = state(a)
    b = declare(tmp_path / "B")
    b.run(60)
    b.write_checkpoint()
    del b
    with pytest.raises((ValueError, lb.ConfigurationError), match="IO-19"):
        lb.Simulation.restart(tmp_path / "B", motions={"pos_fn": pos_fn})
    r = lb.Simulation.restart(tmp_path / "B", motions={"pos_fn": pos_fn, "ang_fn": ang_fn})
    r.run(60)
    got = state(r)
    assert ref[2].sum() > 10
    for x, y, what in zip(ref, got, ("rho", "u", "body mask")):
        assert np.array_equal(x, y), f"{what} differs after the restart"

def test_callable_exception_propagates_and_rows_survive(lb, device):
    def raiser(t):
        if t >= 30.0:
            raise RuntimeError("boom in the callable")
        return (0.07 * t, 0.0, 0.0)
    sim = sim_of(lb, device)
    body = sim.geometry.add(disc(lb), kind="moving_wall", motion=lb.Motion(position=raiser, point=(24.0, 16.0, 0.0)), force=True)
    diag = sim.diagnostics.add(lb.BodyForce(body, every=5, flush=1000, name="f"))
    with pytest.raises(RuntimeError, match="boom in the callable"):
        sim.run(60)
    rows = np.asarray(diag.values())
    assert rows.shape[0] >= 4, f"only {rows.shape[0]} force rows survived"
    assert rows[:, 0].max() <= 29

SPLITS = {
    "x": ((24, 10, 10), (2, 1, 1), (17.0, 5.0, 5.0), (0.08, 0.0, 0.0)),
    "y": ((10, 24, 10), (1, 2, 1), (5.0, 17.0, 5.0), (0.0, 0.08, 0.0)),
    "z": ((10, 10, 24), (1, 1, 2), (5.0, 5.0, 17.0), (0.0, 0.0, 0.08)),
}
MOVE_STEP = 8

def box_in_second_block(lb, device, split, blocks, out=None, **kw):
    shape, _, c, v = SPLITS[split]
    sim = lb.Simulation(shape=shape, lattice="D3Q19", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device, blocks=blocks, **kw)
    m = lb.Motion(position=([0.0, 100.0], [(0.0, 0.0, 0.0), tuple(100.0 * x for x in v)]), point=c)
    sim.geometry.add(lb.Box([x - 1.6 for x in c], [x + 1.6 for x in c]), kind="moving_wall", motion=m)
    if out is not None:
        sim.output.add(lb.Fields(str(out), fields=["rho", "u"], every=MOVE_STEP))
    return sim

@pytest.mark.parametrize("output", [True, False])
@pytest.mark.parametrize("split", ["x", "y", "z"])
def test_fields_at_the_step_of_a_move_do_not_depend_on_the_blocks(lb, device, tmp_path, split, output):
    one = box_in_second_block(lb, device, split, (1, 1, 1), tmp_path / "one" if output else None)
    several = box_in_second_block(lb, device, split, SPLITS[split][1], tmp_path / "several" if output else None)
    masks = {}
    for steps in (MOVE_STEP - 1, 1, 1):
        one.run(steps)
        several.run(steps)
        a, b = state(one), state(several)
        masks[one.time] = a[2]
        for x, y, what in zip(a, b, ("rho", "u", "body mask")):
            n = int(np.count_nonzero(x != y))
            assert n == 0, f"step {one.time}: {n} values of {what} differ between one block and {SPLITS[split][1]}"
        assert one.fields["u"].valid_time == several.fields["u"].valid_time == one.time
    assert not np.array_equal(masks[MOVE_STEP - 1], masks[MOVE_STEP]), "precondition: the body moved at the step of the output"

@pytest.mark.parametrize("blocks", [(1, 1, 1), (2, 1, 1)])
def test_strict_read_at_the_step_of_a_move_is_refused(lb, device, tmp_path, blocks):
    sim = box_in_second_block(lb, device, "x", blocks, tmp_path / "f", policy="strict")
    sim.run(MOVE_STEP)
    for name in ("rho", "u"):
        with pytest.raises(ValueError, match="strict read"):
            sim.fields[name].host()

@pytest.mark.parametrize("blocks", [(1, 1, 1), (2, 1, 1)])
def test_checkpoint_at_the_step_of_a_move_restarts_on_other_blocks(lb, device, tmp_path, blocks):
    sim = box_in_second_block(lb, device, "x", blocks, tmp_path / "f")
    sim.checkpoint(str(tmp_path / "ck"), 10 ** 6)
    sim.run(MOVE_STEP)
    sim.write_checkpoint()
    r = lb.Simulation.restart(tmp_path / "ck", blocks=(1, 2, 1))
    for x, y, what in zip(state(sim), state(r), ("rho", "u", "body mask")):
        assert np.array_equal(x, y), f"{what} differs after the restart"
