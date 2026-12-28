import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
STEPS, RECORD, OUT_EVERY = 200, 10, 50

def out_dir():
    build = Path(os.environ.get("TURBOLBM_BUILD_DIR", ROOT / "build" / "dev"))
    d = build / "test-output" / "m5_9_quickstart"
    d.mkdir(parents=True, exist_ok=True)
    return d

def test_dam_break_quick_start(lb, device):
    shape = (24, 10, 16)
    sim = lb.Simulation(shape=shape, lattice="D3Q19", collision=lb.TRT(viscosity=0.05), storage="f32", devices=device, modules=["free_surface"])
    for f in ("y-", "y+"):
        sim.boundary(f, lb.Periodic())
    for f in ("x-", "x+", "z-", "z+"):
        sim.boundary(f, lb.Wall())
    sim.add(lb.BodyForce((0.0, 0.0, -2e-4)))
    sim.fill(lb.Box((0.5, -0.5, 0.5), (8.5, 9.5, 10.5)))
    folder = out_dir()
    shutil.rmtree(folder / "fields", ignore_errors=True)
    out = folder / "fields"
    sim.output.add(lb.Fields(str(out), fields=["fill_level", "rho", "u"], every=OUT_EVERY))
    f0 = sim.fields["fill_level"].host()
    assert np.all(f0 == f0[:, :1, :]), "the column is uniform in y (a Box is the exact overlap)"
    assert abs(float(np.sum(f0[1:-1, :, 1:-1].astype(np.float64))) - 8 * 10 * 10) <= 1e-9, "the non-wall sum is exactly the declared volume"
    rows = [dict(sim.mass_total())]
    com = [float(np.sum(np.arange(shape[0])[:, None, None] * sim.fields["fill_level"].host()) / np.sum(sim.fields["fill_level"].host()))]
    for _ in range(STEPS // RECORD):
        sim.run(RECORD)
        rows.append(dict(sim.mass_total()))
    fill = sim.fields["fill_level"].host()
    com.append(float(np.sum(np.arange(shape[0])[:, None, None] * fill) / np.sum(fill)))
    u = sim.fields["u"].host()
    with open(folder / "m5_9_quickstart.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["step", "mass", "fluid_mass", "n_f", "n_i", "n_g"])
        for r in rows:
            w.writerow([r["step"], repr(float(r["mass"])), repr(float(r["fluid_mass"])), r["n_f"], r["n_i"], r["n_g"]])
    h = (fill > 0.5).sum(axis=2).mean(axis=1)
    h0 = np.zeros(shape[0])
    h0[1:9] = 10.0
    with open(folder / "m5_9_quickstart_profile.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["x", "h_step0", f"h_step{STEPS}"])
        for x in range(shape[0]):
            w.writerow([x, h0[x], h[x]])
    files = sorted(out.glob("*.vtkhdf"))
    steps = sorted(int(p.stem.rsplit("_", 1)[1]) for p in files)
    assert steps == list(range(OUT_EVERY, STEPS + 1, OUT_EVERY)), steps
    last = next(p for p in files if p.stem.endswith(f"{STEPS:010d}"))
    with h5py.File(last, "r") as f:
        phi_f, rho_f, u_f = (np.array(f[f"/VTKHDF/PointData/{n}"]) for n in ("fill_level", "rho", "u"))
    assert phi_f.shape == (16, 10, 24) and rho_f.shape == (16, 10, 24) and u_f.shape == (16, 10, 24, 3)
    assert np.array_equal(phi_f, np.transpose(fill, (2, 1, 0)))
    assert np.array_equal(u_f, np.transpose(u, (2, 1, 0, 3)))
    assert np.all(np.isfinite(rho_f)) and np.all(np.isfinite(u_f))
    m0, n_i = rows[0]["mass"], [r["n_i"] for r in rows]
    for r in rows[1:]:
        D = abs(r["mass"] - m0) / (2.0 ** -24 * np.sqrt(max(r["step"], 100) * (r["n_f"] + r["n_i"])))
        assert D <= 150.0, (r["step"], D)
    assert com[-1] - com[0] > 0.5, f"centre of mass moved by {com[-1] - com[0]} cells (provisional bound 0.5)"
    assert float(np.max(np.abs(u[..., 0]))) > 1e-3
    assert len(set(n_i)) > 1, "the interface census changes during the run"
    script = ROOT / "tools" / "plots" / "plot_m5_9_quickstart.py"
    r = subprocess.run([sys.executable, str(script), str(folder)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    png = folder / "m5_9_quickstart.png"
    assert png.exists() and png.stat().st_size > 10_000
