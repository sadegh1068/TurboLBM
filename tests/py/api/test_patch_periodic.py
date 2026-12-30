"""A refined patch at a periodic end of the domain: its ghost cells hold the shapes of the cells that they stand for, so a case equals the same case shifted by half a period."""
import numpy as np
import pytest
from patch_cases import arr, centres
from pyhelpers import build_output_dir


NX, NY = 32, 24


def periodic_case(lb, device, side, shift, moving=False):
    """A channel, periodic in x, driven by a body force, with a cylinder just across the periodic end from a patch at the other end (`side`: the end of x at which the patch lies). With `shift` = NX / 2 the
    same case stands in the middle of the domain, where no cell of the patch leaves it."""
    cx = NX - 3.25 if side == "lo" else 2.25
    x0 = 0 if side == "lo" else NX - 10
    cx, x0 = (cx + shift) % NX, (x0 + shift) % NX
    sim = lb.Simulation(shape=(NX, NY), lattice="D2Q9", collision=lb.TRT(viscosity=0.05), storage="f32", devices=device)
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.add(lb.BodyForce((2e-5, 0.0, 0.0)))
    shape = lb.Cylinder((cx, 11.75, 0.0), 2.5, axis="z")
    body = sim.geometry.add(shape, kind="moving_wall", velocity=(0.0, 0.01, 0.0)) if moving else sim.geometry.add(shape, kind="wall", force=True)
    p = sim.add_refinement((x0, 6), (x0 + 10, 18))
    return sim, p, body, cx


def outcome(sim, body):
    """What forces() gives: the value and the links, or the message of the refusal."""
    try:
        f = sim.forces(body)
    except Exception as e:
        return ("refused", str(e))
    return ("value", f["force"].tolist(), f["links"])


@pytest.mark.parametrize("side", ["lo", "hi"])
def test_periodic_patch_equals_shifted(lb, device, side):
    out = build_output_dir(lb, "patches")
    a, p, body_a, cx = periodic_case(lb, device, side, 0)
    b, _, body_b, cx_b = periodic_case(lb, device, side, NX // 2)
    a.run(400)
    b.run(400)
    ra, rb = arr(a, "u", 0), arr(b, "u", 0)
    pa, pb = arr(a, "u", p), arr(b, "u", p)
    back = np.roll(rb, -NX // 2, axis=0)
    force_a, force_b = outcome(a, body_a), outcome(b, body_b)   # the body reaches the ghost cells of the patch: the same value or the same refusal, with the same links
    np.savez(out / f"periodic_{side}.npz", root=ra[:, :, 0, :], shifted=back[:, :, 0, :], patch=pa[:, :, 0, :], patch_shifted=pb[:, :, 0, :], px=centres(a, p, 0), py=centres(a, p, 1), nx=NX, ny=NY,
             cx=cx, cy=11.75, r=2.5)
    d = {"root": float(np.abs(ra - back).max()), "patch": float(np.abs(pa - pb).max()), "u": float(np.abs(rb).max())}
    print(side, "difference to the shifted case:", d, "forces():", force_a)
    assert np.abs(rb).max() > 2e-3                                   # the flow has started
    assert np.array_equal(pa, pb) and np.array_equal(ra, back), d    # translation by a whole number of cells: bit for bit
    assert force_a == force_b


def test_periodic_patch_refuses_moving_wall_across_the_end(lb, device):
    """A moving wall keeps 4 clear rows of the patch's level from its interface. The shifted case is refused; the same body just across the periodic end of the patch has to be refused too."""
    for shift in (NX // 2, 0):
        sim, _, _, _ = periodic_case(lb, device, "lo", shift, moving=True)
        with pytest.raises(Exception, match="BND-16: the moving-wall cell"):
            sim.run(1)
