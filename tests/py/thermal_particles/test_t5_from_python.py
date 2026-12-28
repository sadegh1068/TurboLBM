import csv
import subprocess
import sys

import numpy as np
import pytest

from m4_helpers import ROOT, out_dir, slab_mask, slab_t5

N, W, U = 128, 20, 0.05

def fluid(sim_t, t):
    return ~slab_mask(t, N, W, U)

def test_a_fixed_temperature_body_keeps_the_fluid_at_T_w(lb, device):
    sim = slab_t5(lb, device, "fixed", steps_hint=400)
    sim.run(400)
    T = sim.fields["T"].host()[:, 0, 0].astype(np.float64)
    f = fluid(None, 400)
    dev = np.max(np.abs(T[f] - 1.3) / 1.3)
    assert f.sum() == N - W
    assert dev <= 6.0e-7, f"max |T - T_w| / T_w = {dev}"

def test_b_adiabatic_body_keeps_the_fluid_at_1p3(lb, device):
    sim = slab_t5(lb, device, "adiabatic", steps_hint=400)
    sim.run(400)
    T = sim.fields["T"].host()[:, 0, 0].astype(np.float64)
    f = fluid(None, 400)
    dev = np.max(np.abs(T[f] - 1.3) / 1.3)
    assert dev <= 6.0e-7, f"max |T - 1.3| / 1.3 = {dev}"

def heat_history(lb, device, kind, steps=800, every=20):
    sim = slab_t5(lb, device, "heat", steps_hint=steps)
    if kind == "fixed":
        import turbolbm as lbx
        sim = lbx.Simulation(shape=(N, 1, 1), lattice="D2Q9", collision=lbx.SRT(viscosity=0.1), storage="f32", devices=device, health=False, modules=[lbx.Thermal(tau=0.8, beta=0.0, T0=1.0, T_ref=1.0)])
        sim.init("rho", "1.0")
        sim.init("u", f"{U}, 0")
        sim.init("T", "1.0+0.1*sin(2*pi*x/Nx)")
        sim.geometry.add(lbx.Box((0.0, 0.0, 0.0), (W - 0.01, 0.99, 0.99)), kind="moving_wall", motion=lbx.Motion(position=((-1.0, float(steps) + 1.0), ((10.5 - U, 0.0, 0.0), (10.5 + U * (steps + 1), 0.0, 0.0))), threshold=0.01), temperature=1.0)
    x = np.arange(N)
    T0 = 1.0 + 0.1 * np.sin(2 * np.pi * x / N)
    f0 = ~slab_mask(0, N, W, U)
    H0 = np.sum(T0[f0] - 1.0)
    scale = np.sum(np.abs(T0[f0] - 1.0))
    rows = [(0, 0.0)]
    t = 0
    while t < steps:
        sim.run(every)
        t += every
        T = sim.fields["T"].host()[:, 0, 0].astype(np.float64)
        f = ~slab_mask(t, N, W, U)
        rows.append((t, (np.sum(T[f] - 1.0) - H0) / scale))
    return rows

def test_d_heat_drift_within_the_threshold_and_negative_with_data_and_plot(lb, device):
    rows = heat_history(lb, device, "adiabatic")
    drift = rows[-1][1]
    d = out_dir("t5")
    with open(d / "t5d_python.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["step", "drift", "reference", "threshold"])
        for s, v in rows:
            w.writerow([s, v, -1.29e-3, 1.94e-3])
    assert abs(drift) <= 1.94e-3, f"|drift| = {abs(drift)} (reference 1.29e-3, threshold 1.94e-3)"
    assert drift < 0.0, "the heat drift of the adiabatic body is negative (heat is lost), a positive drift is another mechanism"
    script = ROOT / "tools" / "plots" / "m4_10_t5_python.py"
    assert script.is_file(), f"{script} is missing"
    r = subprocess.run([sys.executable, str(script), str(d / "t5d_python.csv"), str(d / "t5d_python.png")], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert (d / "t5d_python.png").stat().st_size > 5000

def test_d_control_a_fixed_temperature_body_is_far_outside_the_threshold(lb, device):
    drift = heat_history(lb, device, "fixed")[-1][1]
    assert abs(drift) > 10 * 1.94e-3, f"the control drift {drift} is not clearly outside the threshold (the case cannot see the body kind)"

def test_body_temperature_given_as_a_table_or_a_callable_is_refused(lb, device):
    sim = lb.Simulation(shape=(N, 1, 1), lattice="D2Q9", devices=device, health=False, modules=[lb.Thermal(tau=0.8)])
    box = lb.Box((0.0, 0.0, 0.0), (W - 0.01, 0.99, 0.99))
    motion = lb.Motion(position=((0.0, 10.0), ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))), threshold=0.25)
    for bad in (((0.0, 10.0), (1.0, 2.0)), lambda t: 1.0 + 0.01 * t):
        with pytest.raises((TypeError, ValueError, lb.ConfigurationError), match="EXT-50|IO-29|constant"):
            sim.geometry.add(box, kind="moving_wall", motion=motion, temperature=bad)
    sim.geometry.add(box, kind="moving_wall", motion=motion, temperature=1.3)
