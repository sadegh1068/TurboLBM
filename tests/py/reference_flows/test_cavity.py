import numpy as np
import pytest

import cases
import references as ref

def _frozen(key):
    data = cases.load_frozen()
    if "cavity" not in data or key not in data["cavity"]:
        pytest.fail(f"tests/l3/data/frozen.toml has no [cavity.{key}]: run tests/py/reference_flows/freeze.py (VAL-10)")
    return data["cavity"]

def _run(lb, device, Re, N):
    try:
        return cases.cavity_cached(lb, device, Re, N)
    except lb.DeviceError as e:
        pytest.fail(f"device {device!r} cannot be opened: {e}")

def test_cavity_reduced(lb, device):
    r = cases.run_cavity(lb, device, 100, 32, max_steps=60000)
    cases.write_cavity(r, "val_cav_reduced")
    assert r["steps"] <= 60000
    assert r["converged"], f"steady state not reached in {r['steps']} steps (last change {r['history'][-1][1]:.2e}, limit {cases.CAVITY_TOL:g})"
    assert r["error"] < ref.CAVITY_REDUCED_THRESHOLD, f"error {r['error']:.4f}"
    assert r["warnings"] == []

def _check_row(lb, gate_device, Re, N):
    assert ref.VERIFIED
    section = _frozen(f"re{Re}")
    row = section[f"re{Re}"]
    r = _run(lb, gate_device, Re, N)
    cases.write_cavity(r)
    assert r["converged"], (f"steady state not reached in {r['steps']} steps (largest change over the last 1000 steps "
                            f"{r['history'][-1][1]:.2e}, limit 1e-6); error at the end {r['error']:.5f}")
    assert r["error"] < row["threshold"], f"error {r['error']:.5f} above the frozen threshold {row['threshold']}"
    checked, limit = cases.baseline_check(section["provenance"], row, r["device"])
    if checked:
        assert r["error"] <= limit, f"error {r['error']:.5f} more than 20 % above the baseline {row['baseline']}"
    else:
        print(f"baseline ratio (reported only, other device): {r['error'] / row['baseline']:.3f}")
    assert r["warnings"] == []

@pytest.mark.full
def test_cavity_re100(lb, gate_device):
    _check_row(lb, gate_device, 100, 128)

@pytest.mark.full
def test_cavity_re1000(lb, gate_device):
    _check_row(lb, gate_device, 1000, 256)

@pytest.mark.full
def test_cavity_negative_control(lb, gate_device):
    section = _frozen("re100")
    thr = section["re100"]["threshold"]
    r = _run(lb, gate_device, 100, 128)
    assert r["converged"]
    wrong = max(np.abs(r["u_s"] - np.asarray(ref.GHIA_U[1000])).max(), np.abs(r["v_s"] - np.asarray(ref.GHIA_V[1000])).max())
    print(f"Re=100 profile against the Re=1000 columns: {wrong:.4f}; threshold {thr}")
    assert wrong > thr
    assert wrong > 10 * r["error"]
