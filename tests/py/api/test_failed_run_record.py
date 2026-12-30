"""The run record (run_manifest.toml) of a run that fails: status "failed", the step that the run reached and the message of the error that the user gets."""
import pytest
from test_run_output import read_manifest

GRIDS = {"one block": {}, "two blocks": dict(blocks=(2, 1, 1)), "body on the unrefined grid": dict(patch=True, at=6.25), "body in a patch": dict(patch=True)}


def channel(lb, device, out, patch=False, at=24.25, series=True, **kw):
    """A channel with a cylinder at x = `at`, whose force is recorded every 10 steps and read after 3 samples."""
    sim = lb.Simulation(shape=(48, 32), lattice="D2Q9", collision=lb.TRT(viscosity=0.05), storage="f32", devices=device, **kw)
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.add(lb.BodyForce((2e-5, 0.0, 0.0)))
    body = sim.geometry.add(lb.Cylinder((at, 16.25, 0.0), 3.0, axis="z"), kind="wall", force=True)
    if patch:
        sim.add_refinement((14, 8), (34, 24))
    if series:
        sim.diagnostics.add(lb.BodyForce(body, every=10, flush=3, name="drag"))
    sim.output.add(lb.Fields(str(out), fields=["rho"], every=1000))
    return sim


@pytest.mark.parametrize("first", [0, 25], ids=["first run", "after a good run"])
@pytest.mark.parametrize("grid", GRIDS)
def test_force_that_is_not_finite(lb, device, tmp_path, grid, first):
    """The solver can't be used after this error, not even to ask for its step."""
    sim = channel(lb, device, tmp_path, **GRIDS[grid])
    if first:
        sim.run(first)
        run = read_manifest(tmp_path)["run"]
        assert (run["status"], run["last_step"]) == ("completed", first)
    sim.set_parameter("body_force", (1e30, 0.0, 0.0))
    with pytest.raises(lb.NumericalError, match=r"^ARCH-33.* at step \d+") as e:
        sim.run(35)
    run = read_manifest(tmp_path)["run"]
    assert run["status"] == "failed" and run["message"] == str(e.value) and "ended_utc" in run
    reached = 30 if grid in ("one block", "two blocks") else 29   # a refined grid has not finished step 30 when the force of the first 3 samples is read
    assert reached <= run["last_step"] <= first + 35, run
    with pytest.raises(Exception, match="unusable after an earlier failure"):
        sim.time
    with pytest.raises(lb.NumericalError, match="^ARCH-33"):
        sim.run(5)
    assert read_manifest(tmp_path)["run"] == run


@pytest.mark.parametrize("grid", GRIDS)
def test_failed_health_check(lb, device, tmp_path, grid):
    """The solver stays usable: the record has the step that sim.time gives."""
    sim = channel(lb, device, tmp_path, series=False, **GRIDS[grid])
    sim.run(25)
    sim.set_parameter("body_force", (1e30, 0.0, 0.0))
    with pytest.raises(lb.NumericalError, match="health check") as e:
        sim.run(35)
    run = read_manifest(tmp_path)["run"]
    assert run["status"] == "failed" and run["last_step"] == sim.time and run["message"] == str(e.value)
