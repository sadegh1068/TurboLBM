import inspect
import os
import re
import shutil
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "tests" / "data" / "case"

def runner():
    build = Path(os.environ.get("TURBOLBM_BUILD_DIR", ROOT / "build" / "dev"))
    for cand in (build / "apps" / "turbolbm-run" / "turbolbm-run.exe", build / "apps" / "turbolbm-run" / "turbolbm-run"):
        if cand.exists():
            return cand
    pytest.skip("turbolbm-run is not built (target turbolbm-run)")

def case_text(name):
    t = (DATA / name).read_text().replace("\r", "")
    return t.replace("@MODULES@", (ROOT / "modules").as_posix())

def run_case(folder, text, *args):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "case.toml").write_text(text)
    r = subprocess.run([str(runner()), str(folder / "case.toml"), *args], cwd=folder, capture_output=True, text=True, timeout=600)
    if "no cpu device among" in r.stderr:
        pytest.skip("no OpenCL driver for a CPU on this machine")
    return r

def vtk(folder, step, name):
    p = next((folder / "out").glob(f"*_{step:010d}.vtkhdf"))
    with h5py.File(p, "r") as f:
        return np.array(f[f"/VTKHDF/PointData/{name}"])

def test_turbolbm_run_drop_on_wall_equals_python(lb, device, tmp_path):
    r = run_case(tmp_path / "cpp", case_text("m5_9_drop_on_wall.toml"))
    assert r.returncode == 0, r.stderr
    sim = lb.Simulation(shape=(8, 8, 8), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device, modules=[lb.FreeSurface(sigma=0.0)])
    for f in ("x-", "x+", "y-", "y+"):
        sim.boundary(f, lb.Periodic())
    for f in ("z-", "z+"):
        sim.boundary(f, lb.Wall())
    sim.init("fill_level", "min(max(0.5 - (sqrt((x-3.5)**2 + (y-3.5)**2 + (z-1.5)**2) - 2.6), 0), 1)")
    out = tmp_path / "py" / "out"
    sim.output.add(lb.Fields(str(out), fields=["fill_level", "rho", "u"], every=1))
    sim.run(2)
    for name in ("fill_level", "rho", "u"):
        a = vtk(tmp_path / "cpp", 2, name)
        with h5py.File(next(out.glob("*_0000000002.vtkhdf")), "r") as f:
            b = np.array(f[f"/VTKHDF/PointData/{name}"])
        assert np.array_equal(a, b), name
    for step in (1, 2):
        phi, u, rho = (vtk(tmp_path / "cpp", step, n) for n in ("fill_level", "u", "rho"))
        liquid = phi[1:-1] > 0
        assert abs(float(np.sum(phi[1:-1])) - 59.32) <= 0.01, step
        assert np.max(np.abs(u[1:-1][liquid])) <= 1e-6 and np.max(np.abs(rho[1:-1][liquid] - 1.0)) <= 1e-6, step

def test_turbolbm_run_unknown_key_names_key_and_line(lb, tmp_path):
    text = case_text("m5_9_drop_on_wall.toml")
    for k, bad in (("init_repair", text.replace("sigma = 0.0\n", 'sigma = 0.0\ninit_repair = "promotx"\n')), ("sigmaa", text.replace("sigma = 0.0\n", "sigmaa = 0.0\n"))):
        r = run_case(tmp_path / k, bad)
        assert r.returncode != 0
        assert k in r.stderr and re.search(r"line \d+", r.stderr), r.stderr

def test_turbolbm_run_twice_in_one_folder_is_refused_and_restart_continues(lb, tmp_path):
    text = case_text("m4_10_particles_run.toml")
    d = tmp_path / "run"
    r = run_case(d, text)
    assert r.returncode == 0, r.stderr
    before = {p.relative_to(d): p.read_bytes() for p in d.rglob("*") if p.is_file()}
    assert any("ckpt_000000000010" in p.parts for p in before)
    again = run_case(d, text)
    assert again.returncode == 1, again.stderr
    assert "IO-22" in again.stderr and "step 10" in again.stderr, again.stderr
    assert {p.relative_to(d): p.read_bytes() for p in d.rglob("*") if p.is_file()} == before
    on = subprocess.run([str(runner()), "--restart", str(d / "ckpt"), "--steps", "20"], cwd=d, capture_output=True, text=True, timeout=600)
    assert on.returncode == 0, on.stderr

def test_case_keys_equal_python_keywords(lb):
    from turbolbm import _turbolbm as ext
    keys = set(ext._schema_keys())
    fs_py = {p for p in inspect.signature(lb.FreeSurface.__init__).parameters if p != "self"}
    assert fs_py == {"sigma", "mark_epsilon", "velocity_clamp", "curvature", "init_repair"}
    assert {f"simulation.modules.{k}" for k in fs_py} <= keys
    fill_keys = {k.split(".", 1)[1] for k in keys if k.startswith("fill.") and not k.startswith("fill.with.")}
    with_keys = {k[len("fill.with."):] for k in keys if k.startswith("fill.with.")}
    shapes = [getattr(lb, n).__init__ for n in ("Sphere", "Box", "Cylinder", "Cone", "Torus", "HalfSpace")]
    py = {p for f in shapes + [lb.Simulation.fill] for p in inspect.signature(f).parameters if p != "self"}
    py.discard("shape")
    assert fill_keys - py == {"shape", "op", "with"} or fill_keys - py == {"shape", "op"}, fill_keys - py
    assert py - fill_keys == set(), f"Python keywords without a fill key: {py - fill_keys}"
    assert with_keys - {"shape", "op", "with"} == py - {"si"}, (with_keys, py)
    assert {"shape", "op"} <= with_keys
