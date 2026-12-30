"""The hybrid collision (HRR) takes the strain from the populations alone in the cells beside the edge of a patch. Their marks are set anew at a restart; they do not come from the checkpoint alone."""
import h5py
import numpy as np
import pytest
from patch_cases import arr


@pytest.mark.parametrize("levels", [1, 2])
def test_marks_are_set_at_a_restart(lb, device, tmp_path, levels):
    sim = lb.Simulation(shape=(32, 32), lattice="D2Q9", collision=lb.Regularised(viscosity=0.005, sigma=0.8), storage="f32", devices=device)
    sim.init("u", "0.05 + 0.04*sin(2*pi*y/Ny), 0.04*sin(4*pi*x/Nx)")
    p = sim.add_refinement((8, 8), (24, 24))
    if levels == 2:
        sim.add_refinement((8, 8), (24, 24), parent=p)
    sim.checkpoint(str(tmp_path / "ck"), 10**9)
    sim.run(10)
    sim.write_checkpoint()
    files = sorted((tmp_path / "ck").rglob("*.h5"))
    cleared = 0
    for name in files:
        with h5py.File(name, "r+") as f:
            if "fields/reg_s" not in f:
                continue
            s = f["fields/reg_s"][...]
            cleared += int((s > 1.0e29).sum())
            f["fields/reg_s"][...] = np.where(s > 1.0e29, np.float32(0.0), s)
    assert cleared > 0, files
    sim.run(5)
    again = lb.Simulation.restart(str(tmp_path / "ck"))
    again.run(5)
    for q in range(levels + 1):
        assert np.array_equal(arr(again, "u", q), arr(sim, "u", q)), q
