"""A warning at set-up when one parent cell of fluid lies between a face of a refined patch and a wall, beyond the face or inside the box."""
import numpy as np
import pytest
from patch_cases import array_case, arr, centres, cylinder, gap_warnings
from pyhelpers import build_output_dir


CH_NY, CH_U0, CH_NU = 34, 0.02, 0.1


def channel(lb, device, lo_y, hi_y=None, wall="face"):
    """Channel with walls at j = 0 and j = 33, a patch of 16 x 12 root cells."""
    sim = lb.Simulation(shape=(48, CH_NY), lattice="D2Q9", collision=lb.TRT(viscosity=CH_NU), storage="f32", devices=device)
    if wall == "face":
        sim.boundary("y-", lb.Wall())
        sim.boundary("y+", lb.Wall())
    else:   # the same walls as shapes
        sim.geometry.add(lb.Box((-1.0, -1.0, -1.0), (48.0, 0.25, 1.0)) | lb.Box((-1.0, CH_NY - 1.25, -1.0), (48.0, CH_NY, 1.0)), kind="wall")
        sim.boundary("y-", lb.Periodic())
        sim.boundary("y+", lb.Periodic())
    sim.add(lb.BodyForce((8.0 * CH_NU * CH_U0 / (CH_NY - 2.0) ** 2, 0.0, 0.0)))
    sim.init("u", f"{4.0 * CH_U0}*((y-0.5)/{CH_NY - 2.0})*(1-(y-0.5)/{CH_NY - 2.0}), 0")
    return sim, sim.add_refinement((16, lo_y), (32, lo_y + 12 if hi_y is None else hi_y))


def parabola_error(sim, p):
    e = 0.0
    for q in (0, p):
        y = centres(sim, q, 1)
        fluid = (y > 0.5) & (y < CH_NY - 1.5)
        s = (y - 0.5) / (CH_NY - 2.0)
        d = arr(sim, "u", q)[:, :, 0, 0] - 4.0 * CH_U0 * s * (1.0 - s)
        e = max(e, float(np.abs(d[:, fluid]).max()) / CH_U0)
    return e


@pytest.mark.parametrize("wall", ["face", "shape"])
def test_gap_warning_and_error(lb, device, wall):
    """The error against the parabola at the three distances from the lower wall; the warning is given for one parent cell of fluid only, at either wall."""
    out = build_output_dir(lb, "patches")
    errors, profiles, warned = {}, {}, {}
    for lo_y in (1, 2, 3, 4):
        sim, p = channel(lb, device, lo_y, wall=wall)
        e = []
        for i in range(10):
            sim.run(100)
            if i >= 2:
                e.append(parabola_error(sim, p))
        errors[lo_y] = max(e)
        warned[lo_y] = gap_warnings(sim)
        profiles[f"root_{lo_y}"] = arr(sim, "u", 0)[:, :, 0, 0]
        profiles[f"patch_{lo_y}"] = arr(sim, "u", p)[:, :, 0, 0]
        profiles[f"y_{lo_y}"] = centres(sim, p, 1)
        profiles[f"x_{lo_y}"] = centres(sim, p, 0)
    print(wall, "error / U0 by the lower corner of the patch:", errors, warned[2])
    np.savez(out / f"gap_{wall}.npz", ny=CH_NY, u0=CH_U0, errors=np.array([[k, v] for k, v in errors.items()]), **profiles)
    assert [bool(warned[k]) for k in (1, 2, 3, 4)] == [False, True, False, False], warned
    assert len(warned[2]) == 1 and "patch 1" in warned[2][0] and "y-" in warned[2][0]
    assert errors[2] > 2.5 * max(errors[1], errors[3])   # what the warning is about (measured 1.25e-3 against 4.3e-4 and 4.1e-4)


@pytest.mark.parametrize("hi_y,expected", [(31, False), (32, True), (33, False)])
def test_gap_warning_upper_wall(lb, device, hi_y, expected):
    sim, _ = channel(lb, device, hi_y - 12, hi_y)
    sim.run(1)
    w = gap_warnings(sim)
    assert bool(w) == expected, sim.warnings()
    if expected:
        assert "y+" in w[0]


def test_gap_warning_nested(lb, device):
    """A child patch one cell of its parent (level 1) from the wall."""
    for lo_y, expected in ((3, True), (4, False)):   # the parent patch from root y = 0: its cells 0 and 1 are the wall (j = 0), its fluid begins at cell 2
        sim = lb.Simulation(shape=(48, CH_NY), lattice="D2Q9", collision=lb.TRT(viscosity=CH_NU), storage="f32", devices=device)
        sim.boundary("y-", lb.Wall())
        sim.boundary("y+", lb.Wall())
        sim.add_refinement((8, 0), (40, 20))
        sim.add_refinement((16, lo_y), (48, 24), parent=1)
        sim.run(1)
        w = gap_warnings(sim)
        assert bool(w) == expected, (lo_y, sim.warnings())
        if expected:
            assert "patch 2" in w[0]


@pytest.mark.parametrize("clear,expected", [(1, True), (2, False)])
def test_gap_warning_wall_inside_the_box(lb, device, clear, expected):
    """One parent cell of fluid between a face of the patch and a body inside it (the cylinder covers the root cells 25 to 36 in x, 19 to 30 in y)."""
    sim, _, _ = array_case(lb, device, 1, cylinder, [((25 - clear, 19 - clear), (37 + clear, 31 + clear))])
    sim.run(1)
    w = gap_warnings(sim)
    assert bool(w) == expected, sim.warnings()
    if expected:
        assert "the wall inside the box" in w[0] and "beyond the face" not in w[0]


def test_gap_warning_patch_one_cell_wide(lb, device):
    """A box one parent cell wide has no second cell inside: a wall that touches its face x- is not a wall inside the box at x+."""
    sim = lb.Simulation(shape=(48, 34), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device)
    sim.geometry.add(lb.Box((10.0, 8.0, -1.0), (15.25, 26.0, 1.0)), kind="wall")
    sim.add_refinement((16, 12), (17, 22))
    sim.run(1)
    assert gap_warnings(sim) == []
