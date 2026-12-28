import math

import numpy as np
import pytest

import cases
import osc_cases as osc

def only_unexpected(warnings):
    return [w for w in warnings if "empty" not in w.lower()]

def test_oscillating_reduced(lb, device):
    r = osc.run_oscillating(lb, device, osc.REDUCED_D, periods=2)
    osc.write_oscillating({osc.REDUCED_D: r}, name="val_osc_reduced")
    assert r["moved"] > 30, f"only {r['moved']} cells changed after a quarter period: the body did not move"
    assert r["rows"].shape[0] >= 2 * r["T"] // osc.FORCE_EVERY - 2, f"{r['rows'].shape[0]} force samples"
    assert np.all(np.isfinite(r["rows"][:, 1:4]))
    assert math.isfinite(r["cd"]) and math.isfinite(r["cm"])
    assert 0.3 < r["cd"] < 6.0, f"C_d = {r['cd']}"
    assert 0.1 < r["cm"] < 5.0, f"C_m = {r['cm']}"
    assert abs(r["drift"][1]) < 1e-2, f"density drift of period 2: {r['drift'][1]}"
    assert only_unexpected(r["warnings"]) == [], r["warnings"]
    assert r["empty_activation_count"] >= 0, "[run] empty_activation_count is missing from the manifest"
    assert r["fit"]["rms_resid"] < r["fit"]["rms_force"], "the Morison fit does not reduce the force"

def test_morison_fit_recovers_known_coefficients():
    D, T = 20, 2000
    t = np.arange(5.0, 3 * T + 1, 5.0)
    w = 2 * math.pi / T
    U = osc.U_MAX * np.sin(w * t)
    dU = osc.U_MAX * w * np.cos(w * t)
    a, b = 0.5 * 1.3 * D, 0.9 * math.pi * D * D / 4.0
    F = -(a * U * np.abs(U) + b * dU)
    cd, cm, _ = osc.morison_fit(t, F, D, T, 1, 2)
    assert abs(cd - 1.3) < 1e-9 and abs(cm - 0.9) < 1e-9
    rng = np.random.default_rng(7)
    cd2, cm2, _ = osc.morison_fit(t, F + 0.1 * np.std(F) * rng.standard_normal(F.shape), D, T, 1, 2)
    assert abs(cd2 - 1.3) / 1.3 < 0.02 and abs(cm2 - 0.9) / 0.9 < 0.02

@pytest.mark.full
def test_oscillating_cylinder(lb, gate_device):
    data = cases.load_frozen()
    if "oscillating" not in data or "cd" not in data["oscillating"]:
        pytest.fail("tests/l3/data/frozen.toml has no [oscillating.cd]: run tests/py/reference_flows/freeze_osc.py (VAL-10)")
    sec = data["oscillating"]
    try:
        runs = {D: osc.oscillating_cached(lb, gate_device, D) for D in osc.RESOLUTIONS}
    except lb.DeviceError as e:
        pytest.fail(f"device {gate_device!r} cannot be opened: {e}")
    osc.write_oscillating(runs)
    for D, r in runs.items():
        assert r["moved"] > 100, f"D = {D}: only {r['moved']} cells changed after a quarter period"
        assert np.max(np.abs(r["rows"][:, 1])) > 1e-4, f"D = {D}: no force on the body"
        assert only_unexpected(r["warnings"]) == [], f"D = {D}: {r['warnings']}"
        assert r["empty_activation_count"] >= 0, f"D = {D}: [run] empty_activation_count missing from the manifest"
    ecd, ecm = osc.agreement(runs[20], runs[40])
    for key, err in (("cd", ecd), ("cm", ecm)):
        row = sec[key]
        assert err < row["threshold"], f"{key}: the resolutions differ by {err:.5f}, above the frozen threshold {row['threshold']}"
        assert err <= osc.ACCEPT, f"{key}: the resolutions differ by {err:.5f}, above the 2 % of the spec"
        checked, limit = cases.baseline_check(sec["provenance"], row, runs[40]["device"])
        if checked:
            assert err <= limit, f"{key}: difference {err:.5f} more than 20 % above the baseline {row['baseline']}"
        else:
            print(f"{key}: baseline ratio (reported only, other device): {err / row['baseline']:.3f}")
    print("reported numbers, FROM MEMORY, UNVERIFIED, not gated: Duetsch et al. 1998 (Re = 100, KC = 5, large domain) about C_d 2.09, inertia coefficient 1.45; computed C_d, C_m:",
          {D: (round(runs[D]["cd"], 3), round(runs[D]["cm"], 3)) for D in osc.RESOLUTIONS})
    for D in osc.RESOLUTIONS:
        row = sec[f"drift_d{D}"]
        drift = abs(runs[D]["drift_baseline"])
        print(f"D = {D}: mean density drift per period {runs[D]['drift_baseline']:.3e} (periods {runs[D]['drift']}), baseline {row['baseline']:.3e}")
        checked, limit = cases.baseline_check(sec["provenance"], row, runs[D]["device"])
        if checked:
            assert drift <= limit, f"D = {D}: |drift| {drift:.3e} more than 20 % above the baseline {row['baseline']:.3e}"
