import os

import pytest

import cases

def _read_back(files, n_points):
    if os.environ.get("TURBOLBM_GATE_ALLOW_NO_VTK") == "1":
        vtk = pytest.importorskip("vtk", reason="vtk missing and TURBOLBM_GATE_ALLOW_NO_VTK=1: the VTKHDF read-back was NOT done")
    else:
        try:
            import vtk
        except ImportError:
            pytest.fail("the vtk module is not installed: the VTKHDF read-back cannot run (set TURBOLBM_GATE_ALLOW_NO_VTK=1 to skip it knowingly)")
    assert files, "no VTKHDF file written"
    for p in files:
        rd = vtk.vtkHDFReader()
        rd.SetFileName(str(p))
        rd.Update()
        out = rd.GetOutput()
        names = {}
        for data in (out.GetPointData(), out.GetCellData()):
            for k in range(data.GetNumberOfArrays()):
                a = data.GetArray(k)
                names[a.GetName()] = a.GetNumberOfTuples()
        assert "rho" in names and "u" in names, f"arrays {sorted(names)}"
        assert names["rho"] == n_points and names["u"] == n_points, f"tuples {names}, expected {n_points}"

@pytest.mark.full
def test_vtkhdf_readable(lb, gate_device, tmp_path):
    from pyhelpers import output_files
    N = 128
    try:
        r1 = cases.cavity_cached(lb, gate_device, 100, N)
        r2 = cases.cylinder_cached(lb, gate_device)
    except lb.DeviceError as e:
        pytest.fail(f"device {gate_device!r} cannot be opened: {e}")
    assert r1["converged"] and r2["converged"]
    d1 = tmp_path / "cavity"
    r1b = cases.run_cavity(lb, gate_device, 100, N, fixed_steps=r1["steps"], output=d1)
    files = output_files(d1)
    assert r1["steps"] in files, f"no output at the last step {r1['steps']}: {sorted(files)}"
    _read_back([files[r1["steps"]]], (N + 2) * (N + 2))
    assert abs(r1b["error"] - r1["error"]) <= 1e-3 * r1["error"]

    d2 = tmp_path / "cylinder"
    cases.run_cylinder(lb, gate_device, fixed_steps=r2["steps"], output=d2)
    files = output_files(d2)
    assert r2["steps"] in files, f"no output at the last step {r2['steps']}: {sorted(files)}"
    _read_back([files[r2["steps"]]], cases.NX * cases.NY)
