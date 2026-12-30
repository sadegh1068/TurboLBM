"""Cases and readers that the test_patch_*.py files share."""
import numpy as np


def arr(sim, name, p=0):
    n = sim.patches[p]["interior"]
    return np.array(sim.field(name, patch=p), dtype=np.float64).reshape(n[0], n[1], n[2], -1)


def centres(sim, p, a):
    q = sim.patches[p]
    return q["origin"][a] + q["dx"] * np.arange(q["interior"][a])


G = 1.0e-5


def array_case(lb, device, s, body, patches=(), shape=(64, 48), nu=0.2, dim=2):
    """A periodic array of one body per box, driven by a body force along x; s = 1: the grid of the root, s = 2: a uniform grid of the fine cells (acoustic scaling). `body(s)`: the shape in the cells of that grid."""
    lat = "D2Q9" if dim == 2 else "D3Q19"
    sim = lb.Simulation(shape=tuple(s * n for n in shape), lattice=lat, collision=lb.TRT(viscosity=s * nu), storage="f32", devices=device)
    sim.add(lb.BodyForce((G / s, 0.0, 0.0)))
    h = sim.geometry.add(body(s), kind="wall", force=True)
    ids = [sim.add_refinement(*box) for box in patches]
    return sim, h, ids


def cylinder(s, c=(30.25, 24.25), r=6.0):
    import turbolbm as lb
    return lb.Cylinder((s * c[0] + 0.5 * (s - 1), s * c[1] + 0.5 * (s - 1), 0.0), s * r, axis="z")


def gap_warnings(sim):
    return [w for w in sim.warnings() if "BND-16" in w and "one parent cell" in w]
