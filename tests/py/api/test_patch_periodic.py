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


@pytest.mark.parametrize("outer_box", ["at the end", "whole period"])
def test_nested_patches_at_the_end_in_3d(lb, device, outer_box):
    """A patch at the periodic end, or over the whole period, with a patch of level 2 inside it, and a sphere just across the end: the same as the case shifted by half a period. In the second case the ghost cells of
    the inner patch reach over the end too."""
    sims = []
    for shift in (0, 12):
        sim = lb.Simulation(shape=(24, 16, 16), lattice="D3Q19", collision=lb.TRT(viscosity=0.05), storage="f32", devices=device)
        sim.add(lb.BodyForce((2e-5, 0.0, 1e-5)))
        sim.geometry.add(lb.Sphere(((21.75 + shift) % 24, 7.75, 8.25), 1.7), kind="wall")
        if outer_box == "at the end":
            outer = sim.add_refinement((shift, 3, 3), (shift + 8, 13, 13))
            sim.add_refinement((2, 6, 6), (10, 14, 14), parent=outer)
        else:
            outer = sim.add_refinement((0, 3, 3), (24, 13, 13))
            sim.add_refinement((2 * shift, 6, 6), (2 * shift + 8, 14, 14), parent=outer)
        sim.run(60)
        sims.append(sim)
    a, b = sims
    assert np.abs(arr(b, "u", 2)).max() > 1e-4
    assert np.array_equal(arr(a, "u", 0), np.roll(arr(b, "u", 0), -12, axis=0))
    outer_b = arr(b, "u", 1) if outer_box == "at the end" else np.roll(arr(b, "u", 1), -24, axis=0)
    assert np.array_equal(arr(a, "u", 1), outer_b)
    assert np.array_equal(arr(a, "u", 2), arr(b, "u", 2))


BOX = np.array([(0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6), (0, 1, 4), (1, 5, 4), (2, 6, 3), (3, 6, 7), (0, 4, 2), (2, 4, 6), (1, 3, 5), (3, 7, 5)])   # sides z-, z+, y-, y+, x-, x+, two triangles each


@pytest.mark.parametrize("missing,notes", [((2, 3), 0), ((8,), 1)])
def test_open_mesh_at_the_end(lb, device, tmp_path, missing, notes):
    """A plate mesh along the whole of x that is not watertight. Its cells depend on the axis of the rays, which has to be one for the whole patch, also where the patch reaches over the periodic end. Without the upper
    side (triangles 2, 3) only rays along z miss a crossing; without a triangle of the end x- the rays along x do, and one warning tells so."""
    corners = np.array([(x, y, z) for z in (3.75, 12.25) for y in (6.75, 9.25) for x in (-3.0, 27.0)])
    lines = [f"v {x} {y} {z}" for x, y, z in corners] + [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in np.delete(BOX, missing, axis=0)]
    (tmp_path / "plate.obj").write_text("\n".join(lines) + "\n")
    mesh = lb.Mesh(tmp_path / "plate.obj")
    seen = {}
    for x0 in (8, 0, 16):
        sim = lb.Simulation(shape=(24, 16, 16), lattice="D3Q19", collision=lb.TRT(viscosity=0.05), storage="f32", devices=device)
        sim.add(lb.BodyForce((2e-5, 0.0, 0.0)))
        sim.geometry.add(mesh, kind="wall")
        sim.add_refinement((x0, 2, 1), (x0 + 8, 14, 15))
        sim.run(40)
        seen[x0] = (arr(sim, "u", 1), [w for w in sim.warnings() if "IO-5" in w and "(patch 1)" in w])
    assert len(seen[8][1]) == notes, seen[8][1]
    for x0 in (0, 16):
        assert np.array_equal(seen[x0][0], seen[8][0]), x0
        assert seen[x0][1] == seen[8][1]
