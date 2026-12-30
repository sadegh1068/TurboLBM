"""A force diagnostic in a run with refined patches: the rows that forces() gives between runs, in units of the unrefined grid; a body that a patch cuts is refused."""
import copy

import numpy as np
import pytest
from patch_cases import arr, cylinder
from pyhelpers import build_output_dir

BIG = 10**9


BODIES = {"inside": (24.25, 16.25), "root": (6.25, 16.25)}


def series_case(lb, device, order, where, levels, every=10, start=0, checkpoint=None, diag=True):
    """A forced channel with a cylinder in a patch (levels 1 or 2), or in the root away from it (`where` = "root"). order "first": the diagnostic is declared before the patches."""
    sim = lb.Simulation(shape=(48, 32), lattice="D2Q9", collision=lb.TRT(viscosity=0.05), storage="f32", devices=device)
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.add(lb.BodyForce((2e-5, 0.0, 0.0)))
    sim.init("u", "0.02, 0.002*sin(2*pi*x/Nx)")
    body = sim.geometry.add(lb.Cylinder((*BODIES[where], 0.0), 3.0, axis="z"), kind="wall", force=True)

    def diagnostic():
        return sim.diagnostics.add(lb.BodyForce(body, every=every, start=start, flush=3, name="drag")) if diag else None

    d = diagnostic() if order == "first" else None
    sim.add_refinement((14, 8), (34, 24))
    if levels == 2:
        sim.add_refinement((8, 6), (34, 28), parent=1)
    if order == "last":
        d = diagnostic()
    if checkpoint is not None:
        sim.checkpoint(str(checkpoint), BIG)
    return sim, body, d


def sampled(sim, body, steps):
    """The rows of forces() read between runs at the root steps of `steps`."""
    rows = []
    for t in steps:
        if t > sim.time:
            sim.run(t - sim.time)
        f = sim.forces(body)
        rows.append([float(sim.time), *f["force"], *f["torque"]])
    return np.array(rows)


@pytest.mark.parametrize("order", ["first", "last"])
@pytest.mark.parametrize("where,levels", [("inside", 1), ("inside", 2), ("root", 1)])
def test_series_equals_forces(lb, device, order, where, levels):
    out = build_output_dir(lb, "patches")
    sim, _, d = series_case(lb, device, order, where, levels)
    other, body, _ = series_case(lb, device, order, where, levels, diag=False)
    sim.run(130)
    sim.run(70)
    want = sampled(other, body, range(10, 201, 10))
    got = d.values()
    np.savez(out / f"series_{where}_{levels}_{order}.npz", series=got, forces=want)
    assert got.shape == want.shape and np.array_equal(got, want), (got[:3], want[:3])
    for p in range(len(sim.patches)):   # the diagnostic does not change the flow
        assert np.array_equal(arr(sim, "u", p), arr(other, "u", p)), p


def test_series_start_and_every(lb, device):
    sim, _, d = series_case(lb, device, "last", "inside", 2, every=7, start=3)
    other, body, _ = series_case(lb, device, "last", "inside", 2, diag=False)
    sim.run(60)
    want = sampled(other, body, range(3, 61, 7))
    assert np.array_equal(d.values(), want), (d.values(), want)


def test_series_across_a_restart(lb, device, tmp_path):
    sim, _, d = series_case(lb, device, "last", "inside", 2, checkpoint=tmp_path / "ck")
    sim.run(45)
    sim.write_checkpoint()
    sim.run(55)
    again = lb.Simulation.restart(str(tmp_path / "ck"))
    again.run(55)
    d2 = copy.copy(d)
    d2._sim = again
    assert d.values().shape == (10, 7)
    assert np.array_equal(d2.values(), d.values()), (d2.values(), d.values())


@pytest.mark.parametrize("order", ["first", "last"])
def test_series_of_a_cut_body_is_refused(lb, device, order):
    sim = lb.Simulation(shape=(64, 48), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device)
    body = sim.geometry.add(cylinder(1), kind="wall", force=True)

    def diagnostic():
        sim.diagnostics.add(lb.BodyForce(body, every=10))

    if order == "first":
        diagnostic()
    sim.add_refinement((31, 14), (48, 34))
    if order == "last":
        diagnostic()
    with pytest.raises(Exception, match="IO-13.*force_1.*patch"):
        sim.run(10)


@pytest.mark.parametrize("levels", [1, 2])
def test_series_with_huge_start_or_every(lb, device, levels):
    """The steps of a patch are 2^level times those of the unrefined grid; times beyond the counter never come."""
    sim, _, d = series_case(lb, device, "last", "inside", levels, start=2**62)
    sim.run(20)
    assert d.values().shape[0] == 0
    sim, _, d = series_case(lb, device, "last", "inside", levels, every=2**63, start=5)
    sim.run(20)
    assert d.values()[:, 0].tolist() == [5.0]


def test_failure_names_the_step_of_the_run(lb, device, tmp_path):
    """A force that is not finite, found by the series of a body on level 2: the message gives the step of the unrefined grid, the run refuses to go on, and its record says that it failed."""
    sim, _, _ = series_case(lb, device, "last", "inside", 2)
    sim.output.add(lb.Fields(str(tmp_path / "out"), fields=["rho"], every=1000))
    sim.run(25)
    sim.set_parameter("body_force", (1e30, 0.0, 0.0))
    with pytest.raises(Exception, match=r"ARCH-33.* at step 30\b"):
        sim.run(35)
    with pytest.raises(Exception, match="unusable after an earlier failure"):
        sim.time
    record = next(tmp_path.rglob("run_manifest.toml")).read_text()
    assert 'status = "failed"' in record and "at step 30" in record
