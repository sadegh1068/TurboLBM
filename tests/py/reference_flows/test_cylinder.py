import pytest

import cases
import references as ref

@pytest.mark.full
def test_cylinder_2d1(lb, gate_device):
    assert ref.VERIFIED
    data = cases.load_frozen()
    if "cylinder" not in data or "cd" not in data["cylinder"]:
        pytest.fail("tests/l3/data/frozen.toml has no [cylinder.cd]: run tests/py/reference_flows/freeze.py (VAL-10)")
    sec = data["cylinder"]
    try:
        r = cases.cylinder_cached(lb, gate_device)
    except lb.DeviceError as e:
        pytest.fail(f"device {gate_device!r} cannot be opened: {e}")
    cases.write_cylinder(r)
    assert r["mask_ok"], "the cylinder cells of the cell-type field differ from (i - 40.5)^2 + (j - 40.5)^2 <= 100"
    assert r["links_api"] == r["links_host"] > 0, f"force links {r['links_api']} against host count {r['links_host']}"
    assert r["converged"], f"drag coefficient not steady in {r['steps']} steps (last values {r['history'][-2:]})"
    for key, err in (("cd", r["err_cd"]), ("dp", r["err_dp"])):
        row = sec[key]
        assert err < row["threshold"], f"{key}: error {err:.5f} above the frozen threshold {row['threshold']}"
        checked, limit = cases.baseline_check(sec["provenance"], row, r["device"])
        if checked:
            assert err <= limit, f"{key}: error {err:.5f} more than 20 % above the baseline {row['baseline']}"
        else:
            print(f"{key}: baseline ratio (reported only, other device): {err / row['baseline']:.3f}")
    assert r["warnings"] == []
