import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest

from pyhelpers import cavity, ckpt_steps, shear_wave

def manifest(directory):
    with open(Path(directory) / "run_manifest.toml", "rb") as f:
        return tomllib.load(f)

def fast_failing(lb, device, out):
    s = lb.Simulation(shape=(8, 8, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), devices=device)
    s.init("u", "0.9, 0")
    s.output.add(lb.Fields(str(out), fields=["rho"], every=100000))
    return s

def test_fix1_failed_run_is_not_rebuilt(lb, device, tmp_path):
    s = fast_failing(lb, device, tmp_path)
    with pytest.raises(lb.NumericalError):
        s.run(3000)
    t_fail = s.time
    assert t_fail > 0
    assert manifest(tmp_path)["run"]["status"] == "failed"
    try:
        s.fields["rho"].host()
    except Exception:
        pass
    assert s.time == t_fail
    assert manifest(tmp_path)["run"]["status"] == "failed"
    assert manifest(tmp_path)["health"]["step"] == 1000

def test_fix1_failed_run_other_calls(lb, device, tmp_path):
    s = fast_failing(lb, device, tmp_path)
    with pytest.raises(lb.NumericalError):
        s.run(3000)
    t_fail = s.time
    for call in (lambda: s.describe(), lambda: s.warnings()):
        try:
            call()
        except Exception:
            pass
        assert s.time == t_fail
    with pytest.raises(lb.NumericalError):
        s.run(1)
    with pytest.raises(lb.NumericalError):
        s.run(500)
    assert s.time == t_fail
    assert manifest(tmp_path)["run"]["status"] == "failed"

def sim2d(lb, device):
    return lb.Simulation(shape=(6, 6, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), devices=device)

BAD = {
    "face_string": (lambda lb, s: s.boundary("q-", lb.Wall()), ValueError, "IO-8"),
    "face_int": (lambda lb, s: s.boundary(3, lb.Wall()), (TypeError, ValueError), None),
    "shape_kind": (lambda lb, s: s.geometry.add(lb.Sphere((3.0, 3.0, 0.0), 1.0), kind="banana"), ValueError, "IO-"),
    "init_expression": (lambda lb, s: s.init("u", "0.01*q, 0"), ValueError, "IO-28"),
    "init_components": (lambda lb, s: s.init("u", "1, 2, 3"), ValueError, "IO-28"),
    "init_unknown_field": (lambda lb, s: s.init("nonexistent", "1"), ValueError, None),
}

@pytest.mark.parametrize("key", list(BAD))
def test_fix2_declarations_are_checked_when_made(lb, device, key):
    declare, exc, req = BAD[key]
    s = sim2d(lb, device)
    with pytest.raises(exc) as e:
        declare(lb, s)
    if req:
        assert req in str(e.value)
    s.boundary("x-", lb.Wall())
    s.run(2)
    assert s.time == 2
    assert np.max(np.abs(s.fields["u"].host())) < 1e-5

def test_fix2_unknown_field_is_a_keyerror_always(lb, device):
    s = sim2d(lb, device)
    with pytest.raises(KeyError):
        s.fields["nope"].host()
    with pytest.raises((ValueError, TypeError)):
        s.boundary("q-", lb.Wall())
    with pytest.raises(KeyError):
        s.fields["nope"].host()
    s.run(1)
    with pytest.raises(KeyError):
        s.fields["nope"].host()

def test_fix3_body_of_another_simulation(lb, device):
    def make():
        s = lb.Simulation(shape=(8, 8, 8), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device)
        return s, s.geometry.add(lb.Sphere((4.0, 4.0, 4.0), 1.5), kind="wall")
    a, body_a = make()
    b, body_b = make()
    assert body_a.id == body_b.id
    with pytest.raises(ValueError, match="IO-13") as e:
        b.diagnostics.add(lb.BodyForce(body_a, every=10))
    assert "another simulation" in str(e.value)
    b.diagnostics.add(lb.BodyForce(body_b, every=10))
    b.run(2)
    with pytest.raises(ValueError, match="IO-13") as e:
        b.forces(body_a)
    assert "another simulation" in str(e.value)
    assert b.forces(body_b)["step"] == 2

def test_fix4_ctrl_c_stops_cleanly(lb, device, tmp_path):
    def make(d):
        s = shear_wave(lb, device, n=8)
        s.output.add(lb.Fields(str(d), fields=["rho"], every=10**9))
        s.checkpoint(str(d), 10**9)
        return s
    s = make(tmp_path)
    s.finalize()
    before = signal.getsignal(signal.SIGINT)
    timer = threading.Timer(0.5, lambda: signal.raise_signal(signal.SIGINT))
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            s.run(300000)
    finally:
        timer.cancel()
    assert 0 < s.time < 300000
    assert s.stopped is True
    assert s.stop_reason == "signal"
    assert signal.getsignal(signal.SIGINT) is before
    m = manifest(tmp_path)
    assert m["run"]["status"] == "stopped" and m["run"]["last_step"] == s.time
    assert ckpt_steps(tmp_path) == [s.time]
    t = s.time
    c = lb.Simulation.restart(str(tmp_path))
    assert c.time == t
    c.run(50)
    ref = shear_wave(lb, device, n=8)
    ref.run(t + 50)
    assert np.array_equal(c.fields["u"].host(), ref.fields["u"].host())
    assert np.array_equal(c.fields["rho"].host(), ref.fields["rho"].host())

def test_ctrl_c_in_a_run_too_short_to_stop_is_not_lost(lb, device):
    s = shear_wave(lb, device, n=32)
    s.run(100)
    start = time.perf_counter()
    s.run(100)
    half = (time.perf_counter() - start) / 2
    before = signal.getsignal(signal.SIGINT)
    timer = threading.Timer(half, lambda: signal.raise_signal(signal.SIGINT))
    with pytest.raises(KeyboardInterrupt):
        timer.start()
        s.run(100)
        timer.join()
    assert s.stopped is False and s.stop_reason == "none"
    assert signal.getsignal(signal.SIGINT) is before
    s.run(20)
    assert s.stopped is False

def test_fix4_stop_file_returns_normally(lb, device, tmp_path):
    s = shear_wave(lb, device, n=8)
    s.output.add(lb.Fields(str(tmp_path), fields=["rho"], every=10**9))
    s.checkpoint(str(tmp_path), 10**9)
    s.finalize()
    (tmp_path / "STOP").write_text("stop\n")
    s.run(1000)
    assert s.stopped is True and s.time == 100
    assert s.stop_reason == "file"
    assert manifest(tmp_path)["run"]["status"] == "stopped"

def test_fix4_stop_reason_none_after_a_normal_run(lb, device):
    s = shear_wave(lb, device, n=8)
    assert s.stop_reason == "none"
    s.run(20)
    assert s.stop_reason == "none" and s.stopped is False

def test_fix4_stop_file_is_never_ctrl_c(lb, device, tmp_path):
    s = shear_wave(lb, device, n=8)
    s.output.add(lb.Fields(str(tmp_path), fields=["rho"], every=10**9))
    s.finalize()
    (tmp_path / "STOP").write_text("stop\n")
    s.run(500)
    assert s.stopped is True and s.stop_reason == "file"
    assert s.time == 100

    q = shear_wave(lb, device, n=8)
    d2 = tmp_path / "quick"
    q.output.add(lb.Fields(str(d2), fields=["rho"], every=10**9))
    q.finalize()
    done = threading.Event()

    def flicker():
        while not done.is_set():
            (d2 / "STOP").write_text("stop\n")
            try:
                (d2 / "STOP").unlink()
            except OSError:
                pass
    th = threading.Thread(target=flicker)
    th.start()
    try:
        for _ in range(200):
            q.run(100)
            if q.stopped:
                break
    finally:
        done.set()
        th.join()
    assert q.stop_reason in ("none", "file")
    assert q.stop_reason == ("file" if q.stopped else "none")

def test_fix5_configuration_error(lb, device):
    s = lb.Simulation(shape=(12, 12, 4), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device)
    for b in range(4):
        body = s.geometry.add(lb.Sphere((2.0 + 2.5 * b, 5.0, 2.0), 0.6), kind="wall")
        s.diagnostics.add(lb.BodyForce(body, every=1000))
    with pytest.raises(lb.ConfigurationError, match="IO-13") as e:
        s.finalize()
    assert type(e.value) is lb.ConfigurationError and isinstance(e.value, RuntimeError) and not isinstance(e.value, ValueError)

def test_fix5_invalid_argument(lb, device):
    s = sim2d(lb, device)
    s.run(1)
    with pytest.raises(ValueError, match="IO-1") as e:
        s.boundary("x-", lb.Wall())
    assert type(e.value) is ValueError

def test_fix5_numerical(lb, device, tmp_path):
    s = fast_failing(lb, device, tmp_path)
    with pytest.raises(lb.NumericalError, match="1000") as e:
        s.run(1500)
    assert type(e.value) is lb.NumericalError and isinstance(e.value, ArithmeticError)

def test_fix5_io_error(lb, device, tmp_path):
    blocker = tmp_path / "a_file"
    blocker.write_text("x")
    s = sim2d(lb, device)
    with pytest.raises(OSError, match="IO-"):
        s.output.add(lb.Fields(str(blocker / "out"), fields=["rho"], every=10))
        s.finalize()
        s.run(10)

def test_fix5_unknown_field_keyerror(lb, device):
    with pytest.raises(KeyError, match="ARCH-25"):
        sim2d(lb, device).fields["nope"].host()

def test_fix5_untested_kinds_listed(lb):
    assert issubclass(lb.DeviceError, Exception) and issubclass(lb.InternalError, Exception)

def _run_clean(lb, code, cwd, extra_env=None):
    root = str(Path(lb.__file__).resolve().parent.parent)
    env = {k: v for k, v in os.environ.items() if k != "TURBOLBM_MODULES_DIR"}
    env["PYTHONPATH"] = root
    env.update(extra_env or {})
    return subprocess.run([sys.executable, "-c", code], cwd=str(cwd), env=env, capture_output=True, text=True, timeout=120)

def test_fix6_no_environment_writes(lb, device, tmp_path):
    code = (
        "import os, json\n"
        "before = dict(os.environ)\n"
        "import turbolbm as lb\n"
        "a = dict(os.environ)\n"
        f"s = lb.Simulation(shape=(6, 6, 1), lattice='D2Q9', collision=lb.TRT(viscosity=0.1), devices={device!r})\n"
        "s.run(2)\n"
        "b = dict(os.environ)\n"
        "print(json.dumps({'new_after_import': sorted(set(a) - set(before)), 'new_after_sim': sorted(set(b) - set(before)), 'time': s.time}))\n")
    r = _run_clean(lb, code, tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["time"] == 2
    assert out["new_after_import"] == [] and out["new_after_sim"] == []

def test_fix6_modules_dir_keyword_honoured(lb, device, tmp_path):
    wrong = tmp_path / "wrong_modules_folder"
    wrong.mkdir()
    code = (
        "import turbolbm as lb\n"
        f"s = lb.Simulation(shape=(6, 6, 1), lattice='D2Q9', collision=lb.TRT(viscosity=0.1), devices={device!r}, modules_dir={str(wrong)!r})\n"
        "try:\n    s.finalize()\nexcept Exception as e:\n    print('RAISED', e)\n")
    r = _run_clean(lb, code, tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "RAISED" in r.stdout and "wrong_modules_folder" in r.stdout

def test_restart_finds_the_modules_of_a_new_simulation(lb, device, tmp_path):
    shutil.copytree(Path(lb.__file__).resolve().parent, tmp_path / "pkg" / "turbolbm")
    code = (
        "import turbolbm as lb\n"
        f"s = lb.Simulation(shape=(6, 6, 1), lattice='D2Q9', collision=lb.TRT(viscosity=0.1), devices={device!r})\n"
        "s.checkpoint('ck', 5)\n"
        "s.run(5)\n"
        "r = lb.Simulation.restart('ck')\n"
        "r.run(2)\n"
        "print(r.time)\n")
    r = _run_clean(lb, code, tmp_path, {"PYTHONPATH": str(tmp_path / "pkg")})
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.split()[-1] == "7"

CASE = """[simulation]
shape = [6, 6]
lattice = "D2Q9"
steps = 5
[simulation.collision]
kind = "TRT"
viscosity = 0.1
[[output]]
path = "OUT"
fields = ["u"]
every = 5
[checkpoint]
path = "OUT"
every = 5
"""
UNICODE_NAME = "\ud55c\uae00 \u0639\u0631\u0628\u064a \u03bb\u00e9"

@pytest.fixture(scope="module")
def unicode_install(lb, tmp_path_factory):
    root = tmp_path_factory.mktemp("install") / UNICODE_NAME
    pkg = root / "turbolbm"
    shutil.copytree(Path(lb.__file__).resolve().parent, pkg)
    if (pkg / "_paths.py").is_file():
        with open(pkg / "_paths.py", "a", encoding="utf-8") as f:
            f.write("\nmodules_dir = None\n")
    shutil.copytree(lb._api._DEFAULT_MODULES_DIR, pkg / "modules", dirs_exist_ok=True)
    return root

def _run_unicode(lb, install, code, tmp_path, **extra_env):
    env = {"PYTHONPATH": str(install), "PYTHONUTF8": "1", "LOCALAPPDATA": str(install / "cache"), "XDG_CACHE_HOME": str(install / "cache"), **extra_env}
    r = _run_clean(lb, "import json, sys\nimport turbolbm as lb\n" + code, tmp_path, env)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])

def _small(device, **options):
    more = "".join(f", {k}={v!r}" for k, v in options.items())
    return f"lb.Simulation(shape=(6, 6, 1), lattice='D2Q9', collision=lb.TRT(viscosity=0.1), devices={device!r}{more})"

def test_run_output_restart_and_kernel_cache_in_a_unicode_folder(lb, device, tmp_path, unicode_install):
    out = tmp_path / UNICODE_NAME
    code = (
        f"out = {str(out)!r}\n"
        f"s = {_small(device)}\n"
        "s.output.add(lb.Fields(out, fields=['u'], every=5, formats=['vtkhdf', 'vtk']))\n"
        "s.checkpoint(out, 5)\n"
        "s.run(5)\n"
        "r = lb.Simulation.restart(out)\n"
        "r.run(5)\n"
        "print(json.dumps([r.time, lb._api._DEFAULT_MODULES_DIR]))\n")
    time_reached, modules = _run_unicode(lb, unicode_install, code, tmp_path)
    assert time_reached == 10
    assert Path(modules) == unicode_install / "turbolbm" / "modules"
    assert [p.name for p in tmp_path.iterdir()] == [UNICODE_NAME]
    names = {p.name for p in out.iterdir()}
    assert {"run_manifest.toml", "fields.vtkhdf.series"} <= names
    assert ckpt_steps(out) == [5, 10]
    assert sum(n.endswith(".vtkhdf") for n in names) >= 2 and sum(n.endswith(".vtk") for n in names) >= 2
    assert UNICODE_NAME in str(manifest(out))
    assert list((unicode_install / "cache" / "turbolbm" / "kernels").glob("*.bin"))

@pytest.mark.parametrize("how", ["keyword", "environment"])
def test_modules_dir_in_a_unicode_folder(lb, device, tmp_path, unicode_install, how):
    modules = tmp_path / UNICODE_NAME / "m"
    shutil.copytree(unicode_install / "turbolbm" / "modules", modules)
    code = f"s = {_small(device, **({'modules_dir': str(modules)} if how == 'keyword' else {}))}\ns.run(2)\nprint(json.dumps(s.time))\n"
    env = {"TURBOLBM_MODULES_DIR": str(modules)} if how == "environment" else {}
    assert _run_unicode(lb, unicode_install, code, tmp_path, **env) == 2

def test_errors_name_a_unicode_path(lb, device, tmp_path, unicode_install):
    broken = tmp_path / UNICODE_NAME / "broken"
    shutil.copytree(unicode_install / "turbolbm" / "modules", broken)
    bad = next(iter(sorted(broken.rglob("module.toml"))))
    bad.write_text("[module\n")
    missing = tmp_path / UNICODE_NAME / "missing"
    code = (
        "got = []\n"
        f"for md in ({str(broken)!r}, {str(missing)!r}):\n"
        f"    s = {_small(device)[:-1]}, modules_dir=md)\n"
        "    try:\n        s.finalize()\n    except Exception as e:\n        got.append(str(e))\n"
        f"try:\n    lb.Simulation.restart({str(missing)!r})\nexcept Exception as e:\n    got.append(str(e))\n"
        f"ck = {str(tmp_path / UNICODE_NAME / 'ck')!r}\n"
        f"s = {_small(device)}\n"
        "s.checkpoint(ck, 5)\n"
        "s.finalize()\n"
        "import shutil\n"
        "shutil.rmtree(ck)\n"
        "open(ck, 'w').close()\n"
        "try:\n    s.run(5)\nexcept Exception as e:\n    got.append(str(e))\n"
        "print(json.dumps(got))\n")
    got = _run_unicode(lb, unicode_install, code, tmp_path)
    assert len(got) == 4
    assert "module.toml" in got[0] and "TOML syntax error" in got[0]
    for text in got:
        assert UNICODE_NAME in text, text

def test_image_names_and_folder_with_unicode_characters(lb, device, tmp_path):
    if not lb._turbolbm.graphics:
        pytest.skip("build without graphics")
    out = tmp_path / UNICODE_NAME
    def images():
        cam = lb.Camera("\u0639\u0631", (20.0, 20.0, 20.0), (4.0, 4.0, 4.0))
        return lb.Images(str(out), 5, [cam], name="\ud55c", size=(32, 24))
    s = lb.Simulation(shape=(8, 8, 8), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device)
    s.geometry.add(lb.Sphere((4.0, 4.0, 4.0), 2.0), kind="wall")
    s.output.add(images())
    with pytest.raises(lb.ConfigurationError, match="same files"):
        s.output.add(images())
    s.checkpoint(str(tmp_path / "ck"), 5)
    s.run(5)
    s.run(3)
    frame = out / "\ud55c_\u0639\u0631_0000000005.png"
    assert frame.exists()
    late = out / "\ud55c_\u0639\u0631_0000000010.png"
    late.write_bytes(b"")
    (out / "\u03bb.txt").write_text("")
    lb.Simulation.restart(str(tmp_path / "ck"))
    assert not late.exists()
    assert frame.exists() and (out / "\u03bb.txt").exists()

def test_case_file_and_program_in_a_unicode_folder(lb, device, tmp_path, unicode_install):
    program = Path(lb.__file__).resolve().parents[2] / "apps" / "turbolbm-run"
    if not program.is_dir():
        pytest.skip("turbolbm-run is not built")
    here = tmp_path / UNICODE_NAME
    here.mkdir()
    for f in program.iterdir():
        if f.suffix in (".exe", ".dll") or f.name == "turbolbm-run":
            shutil.copy2(f, here)
    shutil.copytree(unicode_install / "turbolbm" / "modules", here / "modules")
    case = here / f"{UNICODE_NAME}.toml"
    text = CASE.replace("OUT", f"{UNICODE_NAME} out")
    case.write_text(text, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "TURBOLBM_MODULES_DIR"}
    exe = next(f for f in here.iterdir() if f.stem == "turbolbm-run")
    run = lambda *a: subprocess.run([str(exe), *map(str, a)], cwd=str(tmp_path), env=env, capture_output=True, encoding="utf-8", timeout=120)
    r = run(case, "--device", device)
    assert r.returncode == 0, r.stderr
    out = here / f"{UNICODE_NAME} out"
    assert (out / "case" / case.name).read_text(encoding="utf-8") == text
    r = run(case, "--restart", out, "--steps", 8)
    assert r.returncode == 0 and "step 8" in r.stdout, r.stderr
    r = run(here / "missing.toml")
    assert r.returncode == 1 and UNICODE_NAME in r.stderr

def _edit_inlet(lb, device, assign):
    s = cavity(lb, device)
    s.run(5)
    base = s.fields["u"].host()
    with s.fields["u"].edit() as a:
        assign(a)
    return base, s.fields["u"].host()

VALS = (0.03 + 0.001 * np.arange(8)).reshape(4, 2)

@pytest.mark.parametrize("name,make", [
    ("float64", lambda: VALS.astype(np.float64)),
    ("float32_c_order", lambda: np.ascontiguousarray(VALS.astype(np.float32))),
    ("fortran_order", lambda: np.asfortranarray(VALS.astype(np.float32))),
    ("strided_source", lambda: np.repeat(np.repeat(VALS, 2, axis=0), 3, axis=1)[::2, ::3]),
    ("int_source", lambda: np.arange(8).reshape(4, 2)),
])
def test_fix7_assigned_arrays_land_in_the_right_cells(lb, device, name, make):
    src = make()
    base, after = _edit_inlet(lb, device, lambda a: a.__setitem__((0, slice(1, 5), slice(1, 3), 0), src))
    expected = base[0].copy()
    expected[1:5, 1:3, 0] = np.asarray(src).astype(np.float32)
    assert np.array_equal(after[0], expected)
    assert np.array_equal(after[2:], base[2:])

def test_fix7_strided_destination(lb, device):
    vals = np.float32([0.04, 0.05, 0.06, 0.07])
    def assign(a):
        a[0, 1:5:2, 1:3, 0] = vals.reshape(2, 2)
    base, after = _edit_inlet(lb, device, assign)
    expected = base[0].copy()
    expected[1:5:2, 1:3, 0] = vals.reshape(2, 2)
    assert np.array_equal(after[0], expected)
    assert np.array_equal(after[2:], base[2:])

def test_fix7_wrong_shape_is_refused(lb, device):
    s = cavity(lb, device)
    s.run(5)
    base = s.fields["u"].host()
    with pytest.raises(ValueError):
        with s.fields["u"].edit() as a:
            a[0, 1:5, 1:3, 0] = np.ones((3, 5), np.float32)
    assert np.array_equal(s.fields["u"].host(), base)

def test_fix7_reshaped_work_array_is_never_written_wrongly(lb, device):
    s = cavity(lb, device)
    s.run(5)
    base = s.fields["u"].host()
    try:
        with s.fields["u"].edit() as a:
            try:
                a.shape = (a.size,)
            except (ValueError, AttributeError):
                pass
    except (ValueError, TypeError):
        pass
    assert np.array_equal(s.fields["u"].host(), base)

def test_fix8_no_user_name_in_the_repository_paths():
    needle = "us" + "ers/" + "ko" + "rea"
    root = Path(__file__).resolve().parents[3]
    hits = []
    for base in (root / "tests" / "py", root / "python"):
        for p in base.rglob("*"):
            if p.is_file() and p.suffix in (".py", ".cpp", ".txt", ".hpp"):
                if needle in p.read_text(encoding="utf-8", errors="replace").replace("\\", "/").lower():
                    hits.append(str(p.relative_to(root)))
    assert hits == []
