import shutil
import threading
import time
import tomllib
from pathlib import Path

import h5py
import numpy as np
import pytest

from pyhelpers import case_with_body, ckpt_dir, ckpt_steps, output_files, shear_wave, wave_amplitude

def read_manifest(directory):
    with open(directory / "run_manifest.toml", "rb") as f:
        return tomllib.load(f)

def count_links(inside):
    dirs = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if 0 < dx * dx + dy * dy + dz * dz <= 2]
    assert len(dirs) == 18
    n = 0
    for (x, y, z) in np.argwhere(inside):
        for d in dirs:
            if not inside[(x + d[0]) % inside.shape[0], (y + d[1]) % inside.shape[1], (z + d[2]) % inside.shape[2]]:
                n += 1
    return n

def test_forces_at_rest_and_in_a_stream(lb, device):
    S = (12, 12, 12)
    x, y, z = np.meshgrid(*[np.arange(n) for n in S], indexing="ij")
    inside = (x - 6) ** 2 + (y - 6) ** 2 + (z - 6) ** 2 <= 4
    assert inside.sum() == 33
    links = count_links(inside)
    assert links > 100

    sim = lb.Simulation(shape=S, lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device)
    body = sim.geometry.add(lb.Sphere((6.0, 6.0, 6.0), 2.0), kind="wall")
    sim.diagnostics.add(lb.BodyForce(body, every=1000))
    sim.run(6)
    f = sim.forces(body)
    assert set(f) >= {"force", "torque", "links", "step"}
    assert f["step"] == 6 and f["links"] == links
    assert f["force"].shape == (3,) and f["torque"].shape == (3,)
    assert np.all(f["force"] == 0.0)
    assert np.all(np.abs(f["torque"]) < 1e-9)

    sim = lb.Simulation(shape=S, lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device)
    sim.init("u", "0.05, 0, 0")
    body = sim.geometry.add(lb.Sphere((6.0, 6.0, 6.0), 2.0), kind="wall")
    sim.diagnostics.add(lb.BodyForce(body, every=1000))
    sim.run(10)
    f = sim.forces(body)
    assert f["step"] == 10 and f["links"] == links
    assert f["force"][0] > 1e-6
    assert abs(f["force"][1]) < 1e-4 * f["force"][0] and abs(f["force"][2]) < 1e-4 * f["force"][0]

def test_diagnostics_values(lb, device, tmp_path):
    sim, body = case_with_body(lb, device)
    sim.run(10)
    sim.set_parameter("body_force", (4e-5, 0.0, 0.0))
    sim.run(30)
    assert sim.time == 40
    rows = sim.diagnostics[f"force_{body.id}"].values()
    assert isinstance(rows, np.ndarray) and rows.dtype == np.float64 and rows.ndim == 2 and rows.shape[1] == 7
    t = rows[:, 0]
    assert len(t) >= 7 and np.all(np.diff(t) == 5.0) and t[-1] == 40.0
    assert np.max(np.abs(rows[:, 1])) > 1e-9
    assert not np.array_equal(rows[0], rows[-1])
    assert np.array_equal(rows, sim.diagnostics[f"force_{body.id}"].values())
    f = sim.forces(body)
    assert f["step"] == 40 and f["links"] > 0
    assert np.array_equal(rows[-1, 1:4], f["force"]) and np.array_equal(rows[-1, 4:7], f["torque"])
    with pytest.raises(ValueError, match="IO-13"):
        sim.diagnostics["never_declared"].values()

def test_diagnostics_explicit_name(lb, device):
    sim, body = case_with_body(lb, device, name="drag")
    sim.run(10)
    assert sim.diagnostics["drag"].values().shape[1] == 7
    with pytest.raises(ValueError, match="IO-13"):
        sim.diagnostics[f"force_{body.id}"].values()

def test_run_time_and_chunks(lb, device):
    sim = shear_wave(lb, device)
    assert sim.time == 0
    sim.run(7)
    assert sim.time == 7
    sim.run(250)
    assert sim.time == 257
    sim.run(0)
    assert sim.time == 257 and sim.stopped is False

def test_run_matches_the_chunked_run(lb, device):
    a = shear_wave(lb, device)
    a.run(30)
    b = shear_wave(lb, device)
    b.run(10)
    b.run(20)
    assert np.array_equal(a.fields["u"].host(), b.fields["u"].host())
    assert np.array_equal(a.fields["rho"].host(), b.fields["rho"].host())

def test_restart_with_custom_modules(lb, device, tmp_path):
    modules = shutil.copytree(Path(lb.__file__).parent / "modules", tmp_path / "modules")
    kernel = modules / "force/uniform/uniform_force.clh"
    kernel.write_text(kernel.read_text().replace("P.body_force[0]", "3.0f * P.body_force[0]"))

    sim = lb.Simulation(shape=(16, 16), lattice="D2Q9", collision=lb.TRT(viscosity=0.1),
                        devices=device, modules_dir=modules)
    sim.add(lb.BodyForce((1e-4, 0, 0)))
    checkpoints = tmp_path / "checkpoints"
    sim.checkpoint(str(checkpoints), every=10)
    sim.run(10)
    resumed = lb.Simulation.restart(checkpoints, modules_dir=modules)
    sim.run(10)
    resumed.run(10)
    assert sim.field("u")[..., 0].mean() == pytest.approx(0.006, abs=1e-6)
    np.testing.assert_array_equal(resumed.field("u"), sim.field("u"))

def test_python_restart(lb, device, tmp_path):
    out_a, out_b, ck_b = tmp_path / "out_a", tmp_path / "out_b", tmp_path / "ck_b"
    A, _ = case_with_body(lb, device, out=out_a)
    A.run(10)
    A.set_parameter("body_force", (4e-5, 0.0, 0.0))
    A.run(30)
    assert A.time == 40
    ref = {n: A.fields[n].host() for n in ("rho", "u", "celltype")}

    B, body = case_with_body(lb, device, out=out_b, ckpt=ck_b)
    name = f"force_{body.id}"
    B.run(10)
    B.set_parameter("body_force", (4e-5, 0.0, 0.0))
    B.run(10)
    B.write_checkpoint()
    assert B.time == 20
    rows_b = B.diagnostics[name].values()
    assert ckpt_steps(ck_b) == [20]
    del B

    C = lb.Simulation.restart(str(ck_b))
    assert C.time == 20 and C.stopped is False
    C.run(20)
    assert C.time == 40
    for n in ("rho", "u", "celltype"):
        got = C.fields[n].host()
        assert got.dtype == ref[n].dtype and got.shape == ref[n].shape
        assert np.array_equal(got, ref[n]), f"{n} differs after the restart"
        assert C.fields[n].valid_time == 40
    assert np.any(ref["u"])

    R, rbody = case_with_body(lb, device)
    R.run(10)
    R.set_parameter("body_force", (4e-5, 0.0, 0.0))
    R.run(30)
    rows_ref = R.diagnostics[f"force_{rbody.id}"].values()
    rows_c = C.diagnostics[name].values()
    assert len(rows_c) == len(rows_ref) and len(rows_b) < len(rows_c)
    assert np.array_equal(rows_b, rows_ref[:len(rows_b)])
    assert np.array_equal(rows_c, rows_ref)

    files_a, files_b = output_files(out_a), output_files(out_b)
    assert sorted(files_a) == [10, 20, 30, 40] and sorted(files_b) == [10, 20, 30, 40]
    for step in (10, 20, 30, 40):
        with h5py.File(files_a[step], "r") as fa, h5py.File(files_b[step], "r") as fb:
            for ds in ("rho", "u"):
                assert np.array_equal(fa[f"VTKHDF/PointData/{ds}"][...], fb[f"VTKHDF/PointData/{ds}"][...]), f"{ds} of step {step}"

def test_negative_control(lb, device, tmp_path):
    ck = tmp_path / "ck"
    A, _ = case_with_body(lb, device, ckpt=ck)
    A.run(20)
    A.write_checkpoint()
    A.run(20)
    C = lb.Simulation.restart(str(ck))
    C.run(19)
    assert C.time == 39
    assert not np.array_equal(C.fields["u"].host(), A.fields["u"].host())

def test_restart_root_and_directory(lb, device, tmp_path):
    ck = tmp_path / "ck"
    sim, _ = case_with_body(lb, device, ckpt=ck)
    sim.run(10)
    sim.write_checkpoint()
    sim.run(10)
    sim.write_checkpoint()
    assert ckpt_steps(ck) == [10, 20]
    assert lb.Simulation.restart(str(ck)).time == 20
    assert lb.Simulation.restart(str(ckpt_dir(ck, 20))).time == 20
    older = lb.Simulation.restart(str(ckpt_dir(ck, 10)))
    assert older.time == 10
    older.run(10)
    assert np.array_equal(older.fields["u"].host(), sim.fields["u"].host())
    with pytest.raises(OSError):
        lb.Simulation.restart(str(tmp_path / "no_such_checkpoint"))

def test_checkpoint_rotation(lb, device, tmp_path):
    ck = tmp_path / "ck"
    sim = shear_wave(lb, device)
    sim.checkpoint(str(ck), 10, keep=2)
    sim.run(40)
    assert ckpt_steps(ck) == [30, 40]
    assert (ckpt_dir(ck, 40) / "checkpoint.toml").exists()

def folder_bytes(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() if p.is_file() else None for p in root.rglob("*")}

@pytest.mark.parametrize("blocks, patch", [((1, 1, 1), False), ((2, 1, 1), False), ((1, 1, 1), True)], ids=["one block", "two blocks", "refined"])
def test_a_new_run_in_a_folder_with_checkpoints_is_refused(lb, device, tmp_path, blocks, patch):
    ck, out = tmp_path / "ck", tmp_path / "out"

    def make(amplitude):
        s = lb.Simulation(shape=(16, 16, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), devices=device, blocks=blocks)
        s.init("u", f"{amplitude}*sin(2*pi*y/Ny), 0")
        if patch:
            s.add_refinement((4, 4), (12, 12))
        s.checkpoint(str(ck), 4, keep=2)
        return s
    first = make(0.02)
    first.run(8)
    first.run(4)
    assert ckpt_steps(ck) == [8, 12]
    before = folder_bytes(ck)
    second = make(0.01)
    second.output.add(lb.Fields(str(out), fields=["rho"], every=4))
    for start in (lambda: second.run(4), second.write_checkpoint):
        with pytest.raises(ValueError, match="IO-22") as e:
            start()
        for word in (str(ck), "2 checkpoint(s)", "step 12", "restart", "another folder", "empty"):
            assert word in str(e.value), f"{word!r} is missing in: {e.value}"
        assert folder_bytes(ck) == before
        assert not out.exists()
    shutil.rmtree(ck)
    second.run(4)
    second.run(4)
    assert second.time == 8
    assert ckpt_steps(ck) == [4, 8]
    assert sorted(output_files(out)) == [4, 8]

def test_a_checkpoint_that_was_set_aside_counts_as_used_folder(lb, device, tmp_path):
    ck = tmp_path / "ck"
    sim = shear_wave(lb, device)
    sim.checkpoint(str(ck), 10)
    sim.run(10)
    aside = ck / f".tmp_replaced_{ckpt_dir(ck, 10).name}"
    ckpt_dir(ck, 10).rename(aside)
    before = folder_bytes(ck)
    new = shear_wave(lb, device)
    new.checkpoint(str(ck), 5)
    with pytest.raises(ValueError, match="step 10"):
        new.run(5)
    assert folder_bytes(ck) == before
    assert lb.Simulation.restart(str(ck)).time == 10

def test_a_new_run_accepts_a_checkpoint_folder_with_other_files(lb, device, tmp_path):
    (tmp_path / "notes.txt").write_text("notes")
    (tmp_path / ".tmp_ckpt_000000000099").mkdir()
    sim = shear_wave(lb, device)
    sim.checkpoint(str(tmp_path), 5)
    sim.run(5)
    assert ckpt_steps(tmp_path) == [5]
    assert (tmp_path / "notes.txt").read_text() == "notes"

def test_a_restarted_run_writes_and_rotates_in_its_own_folder(lb, device, tmp_path):
    ck = tmp_path / "ck"
    sim = shear_wave(lb, device)
    sim.checkpoint(str(ck), 10, keep=2)
    sim.run(40)
    assert ckpt_steps(ck) == [30, 40]
    from_root = lb.Simulation.restart(str(ck))
    from_root.run(20)
    assert ckpt_steps(ck) == [50, 60]
    from_older = lb.Simulation.restart(str(ckpt_dir(ck, 50)))
    from_older.run(5)
    from_older.write_checkpoint()
    assert ckpt_steps(ck) == [50, 55]

@pytest.mark.parametrize("patch", [False, True], ids=["one block", "refined"])
@pytest.mark.parametrize("setup", ["field", "parameter"])
def test_a_folder_used_after_the_setup_of_a_run_is_refused_at_its_start(lb, device, tmp_path, setup, patch):
    ck = tmp_path / "ck"

    def make():
        s = shear_wave(lb, device, n=16)
        s.add(lb.BodyForce((1e-6, 0.0, 0.0)))
        if patch:
            s.add_refinement((4, 4), (12, 12))
        s.checkpoint(str(ck), 4)
        if setup == "field":
            s.fields["u"].host()
        else:
            s.set_parameter("body_force", (2e-6, 0.0, 0.0))
        return s
    first, second = make(), make()
    first.run(8)
    assert ckpt_steps(ck) == [4, 8]
    before = folder_bytes(ck)
    for start in (lambda: second.run(4), lambda: second.run(until=4), second.write_checkpoint):
        with pytest.raises(ValueError, match="IO-22.*step 8"):
            start()
        assert second.time == 0
        assert folder_bytes(ck) == before
    first.run(4)
    assert ckpt_steps(ck) == [8, 12]
    shutil.rmtree(ck)
    second.run(4)
    second.run(4)
    assert ckpt_steps(ck) == [4, 8]
    shutil.rmtree(ck)
    second.run(4)
    assert ckpt_steps(ck) == [12]

@pytest.mark.parametrize("patch", [False, True], ids=["one block", "refined"])
def test_a_failed_first_checkpoint_can_be_tried_again_and_does_not_count_as_own(lb, device, tmp_path, patch):
    ck = tmp_path / "ck"

    def make():
        s = shear_wave(lb, device, n=16)
        if patch:
            s.add_refinement((4, 4), (12, 12))
        s.checkpoint(str(ck), 4)
        return s
    sim = make()
    sim.finalize()
    shutil.rmtree(ck)
    ck.write_text("not a folder")
    with pytest.raises(OSError):
        sim.run(4)
    ck.unlink()
    make().run(8)
    with pytest.raises(ValueError, match="IO-22.*step 8"):
        sim.write_checkpoint()
    assert ckpt_steps(ck) == [4, 8]
    shutil.rmtree(ck)
    leftover = ck / f".tmp_{ckpt_dir(ck, 4).name}"
    leftover.mkdir(parents=True)
    (leftover / "block_0.h5").write_bytes(b"part")
    sim.write_checkpoint()
    sim.run(4)
    assert ckpt_steps(ck) == [4, 8]
    assert not leftover.exists()

def test_restart_from_a_renamed_checkpoint_continues_in_its_folder(lb, device, tmp_path):
    ck = tmp_path / "ck"
    sim = shear_wave(lb, device)
    sim.checkpoint(str(ck), 10, keep=2)
    sim.run(20)
    ckpt_dir(ck, 10).rename(ck / "saved")
    again = lb.Simulation.restart(str(ck / "saved"))
    assert again.time == 10
    again.run(5)
    again.write_checkpoint()
    assert ckpt_steps(ck) == [15]

def test_a_used_checkpoint_folder_does_not_hide_other_errors(lb, device, tmp_path):
    ck = tmp_path / "ck"
    sim = shear_wave(lb, device)
    sim.checkpoint(str(ck), 5)
    sim.run(5)
    plain = shear_wave(lb, device)
    plain.init("rho", "log(-1)")
    refined = shear_wave(lb, device, n=16, blocks=(2, 1, 1))
    refined.add_refinement((4, 4), (12, 12))
    for new, message in ((plain, "not finite"), (refined, "multi-device blocks")):
        new.checkpoint(str(ck), 5)
        with pytest.raises((ValueError, lb.ConfigurationError), match=message):
            new.run(5)

def test_output(lb, device, tmp_path):
    shape = (8, 6, 4)

    def make():
        s = lb.Simulation(shape=shape, lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device)
        s.init("u", "0.02*sin(2*pi*y/Ny), 0.01*x/Nx, 0")
        return s
    sim = make()
    sim.output.add(lb.Fields(str(tmp_path / "all"), fields=["rho", "u"], every=10, formats=("vtkhdf", "vtk")))
    sim.output.add(lb.Fields(str(tmp_path / "sub"), fields=["rho"], every=20, box=((1, 0, 1), (5, 4, 3)), stride=2))
    sim.run(30)
    final_with_output = sim.fields["u"].host()

    ref = make()
    ref.run(20)
    rho20, u20 = ref.fields["rho"].host(), ref.fields["u"].host()
    ref.run(10)
    rho30, u30 = ref.fields["rho"].host(), ref.fields["u"].host()
    assert np.array_equal(final_with_output, u30)
    assert not np.array_equal(u20, u30)

    files = output_files(tmp_path / "all")
    assert sorted(files) == [10, 20, 30]
    with h5py.File(files[20], "r") as f:
        rho, u = f["VTKHDF/PointData/rho"][...], f["VTKHDF/PointData/u"][...]
        assert rho.shape == (4, 6, 8) and u.shape == (4, 6, 8, 3)
        assert np.array_equal(rho, rho20.transpose(2, 1, 0))
        assert np.array_equal(u, u20.transpose(2, 1, 0, 3))
        assert list(f["VTKHDF"].attrs["WholeExtent"]) == [0, 7, 0, 5, 0, 3]
        assert list(f["VTKHDF"].attrs["Origin"]) == [0.0, 0.0, 0.0]
        assert list(f["VTKHDF"].attrs["Spacing"]) == [1.0, 1.0, 1.0]
        assert int(np.asarray(f["VTKHDF"].attrs["turbolbm_step"]).ravel()[0]) == 20
    with h5py.File(files[30], "r") as f:
        assert np.array_equal(f["VTKHDF/PointData/u"][...], u30.transpose(2, 1, 0, 3))
        assert np.array_equal(f["VTKHDF/PointData/rho"][...], rho30.transpose(2, 1, 0))

    legacy = sorted((tmp_path / "all").glob("*.vtk"))
    assert len(legacy) == 3 and legacy[0].name.endswith("_0000000010.vtk") and legacy[2].name.endswith("_0000000030.vtk")
    assert "vtk DataFile" in legacy[1].read_bytes().split(b"\n")[0].decode("ascii")
    series = list((tmp_path / "all").glob("*.vtkhdf.series"))
    assert len(series) == 1
    text = series[0].read_text()
    assert all(f"_{s:010d}.vtkhdf" in text for s in (10, 20, 30))

    sub = output_files(tmp_path / "sub")
    assert sorted(sub) == [20]
    with h5py.File(sub[20], "r") as f:
        v = f["VTKHDF/PointData/rho"][...]
        assert v.shape == (2, 2)
        assert np.array_equal(v, rho20[1:5:2, 0:4:2, 1].T)
        assert list(f["VTKHDF"].attrs["WholeExtent"]) == [0, 1, 0, 1, 0, 0]
        assert list(f["VTKHDF"].attrs["Origin"]) == [1.0, 0.0, 1.0]
        assert list(f["VTKHDF"].attrs["Spacing"]) == [2.0, 2.0, 2.0]
        assert "u" not in f["VTKHDF/PointData"]

def test_stop(lb, device, tmp_path):
    def make(d):
        s = shear_wave(lb, device)
        s.output.add(lb.Fields(str(d), fields=["rho"], every=1000))
        s.checkpoint(str(d), 100000)
        return s
    ref_dir, stop_dir = tmp_path / "ref", tmp_path / "stop"
    ref = make(ref_dir)
    ref.run(200)
    assert ref.time == 200 and ref.stopped is False
    m = read_manifest(ref_dir)
    assert m["run"]["status"] == "completed" and m["run"]["last_step"] == 200

    s = make(stop_dir)
    s.finalize()
    (stop_dir / "STOP").write_text("stop\n")
    s.run(1000)
    assert s.stopped is True and s.time == 100
    assert not (stop_dir / "STOP").exists()
    assert ckpt_steps(stop_dir) == [100]
    m = read_manifest(stop_dir)
    assert m["run"]["status"] == "stopped" and m["run"]["last_step"] == 100

    c = lb.Simulation.restart(str(stop_dir))
    assert c.time == 100 and c.stopped is False
    c.run(100)
    assert c.time == 200
    assert np.array_equal(c.fields["u"].host(), ref.fields["u"].host())
    assert np.array_equal(c.fields["rho"].host(), ref.fields["rho"].host())
    assert np.any(ref.fields["u"].host())

def test_manifest(lb, device, tmp_path):
    sim = shear_wave(lb, device)
    sim.output.add(lb.Fields(str(tmp_path), fields=["rho"], every=1000))
    sim.finalize()
    assert read_manifest(tmp_path)["run"]["status"] == "running"
    sim.run(30)
    m = read_manifest(tmp_path)
    assert m["run"]["status"] == "completed" and m["run"]["last_step"] == 30

def blow_up(lb, device, blocks=(1, 1, 1), patch=False):
    s = lb.Simulation(shape=(16, 16, 1), lattice="D2Q9", collision=lb.SRT(viscosity=1e-5), devices=device, blocks=blocks)
    s.init("u", "0.1*sin(2*pi*y/Ny) + 0.05*sin(4*pi*x/Nx), 0.1*sin(2*pi*x/Nx)")
    if patch:
        s.add_refinement((4, 4), (12, 12))
    return s

KINDS = pytest.mark.parametrize("kind", [{}, {"blocks": (2, 1, 1)}, {"patch": True}], ids=["one block", "two blocks", "refined"])

@KINDS
def test_short_run_that_blows_up_fails(lb, device, kind):
    s = blow_up(lb, device, **kind)
    with pytest.raises(lb.NumericalError, match="health check"):
        s.run(450 if "patch" in kind else 900)

@KINDS
def test_checkpoints_of_a_failed_run_are_good(lb, device, tmp_path, kind):
    s = blow_up(lb, device, **kind)
    s.checkpoint(str(tmp_path), 50)
    with pytest.raises(lb.NumericalError, match="health check"):
        s.run(3000)
    assert read_manifest(tmp_path)["run"]["status"] == "failed"
    steps = ckpt_steps(tmp_path)
    assert len(steps) == 2 and max(steps) == s.time - 50
    r = lb.Simulation.restart(str(tmp_path))
    assert r.time == max(steps) and np.isfinite(r.field("u")).all()

@pytest.mark.parametrize("patch", [False, True], ids=["one block", "refined"])
def test_restart_from_a_bad_checkpoint_fails(lb, device, tmp_path, patch):
    s = blow_up(lb, device, patch=patch)
    s.checkpoint(str(tmp_path), 50)
    s.run(50)
    with h5py.File(ckpt_dir(tmp_path, 50) / "block_0.h5", "r+") as f:
        names = []
        f.visititems(lambda n, d: names.append(n) if isinstance(d, h5py.Dataset) and n.split("/")[-1] == "f" else None)
        assert len(names) == 1
        f[names[0]][...] = np.nan
    with pytest.raises(lb.NumericalError, match="health check at step 50"):
        lb.Simulation.restart(str(tmp_path))

def test_health_stop(lb, device, tmp_path):
    def fast(**kw):
        s = lb.Simulation(shape=(8, 8, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), devices=device, **kw)
        s.init("u", "0.9, 0")
        return s
    s = fast()
    s.output.add(lb.Fields(str(tmp_path), fields=["rho"], every=100000))
    with pytest.raises(lb.NumericalError, match="1000"):
        s.run(1500)
    m = read_manifest(tmp_path)
    assert m["run"]["status"] == "failed" and m["run"]["last_step"] >= 1000
    assert m["health"]["step"] == 1000

    short = fast()
    with pytest.raises(lb.NumericalError, match="step 900"):
        short.run(900)
    off = fast(health=False)
    off.run(1100)
    assert off.time == 1100

@pytest.mark.full
def test_section_10_1_example(lb, device, tmp_path):
    units = lb.Units(length=(0.2, 16), velocity=(5.0, 0.05), density=(1.2, 1.0))
    nu = units.viscosity(1.0e-3)
    assert nu == pytest.approx(1.0e-3 * 16 / (0.2 * 5.0) * 0.05, rel=1e-12)

    def build(out, ck):
        sim = lb.Simulation(shape=(16, 8, 8), lattice="D3Q19", collision=lb.TRT(viscosity=nu), storage="f16s", devices=device, units=units)
        sim.add(lb.Subgrid("smagorinsky"))
        body = sim.geometry.add(lb.Sphere((6.0, 4.0, 4.0), 1.5), kind="wall")
        sim.boundary("x-", lb.VelocityInlet((0.05, 0.0, 0.0)))
        sim.boundary("x+", lb.PressureOutlet(density=1.0))
        sim.diagnostics.add(lb.BodyForce(body, every=10))
        sim.output.add(lb.Fields(str(out), fields=["rho", "u"], every=20))
        sim.checkpoint(str(ck), every=40, keep=2)
        return sim, body

    sim, body = build(tmp_path / "out", tmp_path / "ck")
    text = sim.describe()
    assert isinstance(text, str) and "storage self-test: f16s" in text
    sim.run(steps=40)
    u = sim.fields["u"].host()
    assert u.shape == (16, 8, 8, 3) and sim.fields["u"].valid_time == sim.time == 40
    assert np.any(u)
    with sim.fields["u"].edit() as a:
        a[0, 1:7, 1:7, 0] = np.float32(0.05)
    assert sorted(output_files(tmp_path / "out")) == [20, 40]
    assert ckpt_steps(tmp_path / "ck") == [40]
    sim.run(40)

    sim2 = lb.Simulation.restart(str(ckpt_dir(tmp_path / "ck", 40)))
    assert sim2.time == 40
    with sim2.fields["u"].edit() as a:
        a[0, 1:7, 1:7, 0] = np.float32(0.05)
    sim2.run(40)
    assert np.array_equal(sim2.fields["u"].host(), sim.fields["u"].host())
    assert np.array_equal(sim2.fields["rho"].host(), sim.fields["rho"].host())

@pytest.mark.full
def test_run_releases_the_gil(lb, device):
    sim = lb.Simulation(shape=(16, 16, 16), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device)
    sim.init("u", "0.01, 0, 0")
    sim.run(1)
    steps, elapsed = 100, 0.0
    while elapsed < 0.3 and steps <= 409600:
        t0 = time.perf_counter()
        sim.run(steps)
        elapsed = time.perf_counter() - t0
        steps *= 2
    assert elapsed >= 0.3, "the run is too fast to observe the GIL"
    ticks, stop = [], threading.Event()

    def ticker():
        while not stop.is_set():
            ticks.append(time.perf_counter())
            time.sleep(0.002)
    th = threading.Thread(target=ticker)
    th.start()
    time.sleep(0.05)
    t0 = time.perf_counter()
    sim.run(steps)
    t1 = time.perf_counter()
    stop.set()
    th.join()
    during = sum(1 for t in ticks if t0 <= t <= t1)
    assert during >= max(10, 0.05 * (t1 - t0) / 0.002), f"{during} ticks in {t1 - t0:.2f} s: the GIL was held"
