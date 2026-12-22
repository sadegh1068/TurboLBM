"""Grid refinement: the vortex street of a free cylinder at Re = 100 on a coarse grid, on the same grid with two nested 2:1 patches around the cylinder, and on a uniform grid as fine as the finest patch.

References: the uniform fine grid of this script, and the published values of cylinder_free.py (Williamson 1989, Park et al. 1998).
D2Q9, regularised collision, interpolated bounce-back; box and time as in cylinder_free.py, but with the free stream prescribed on all four sides (equilibrium boundary), because velocity inlets and pressure outlets cannot be combined with refinement yet. The patches --inner and --outer are given in diameters from the cylinder centre: x from, x to, half height.
"""
import time

import numpy as np

from vcommon import Frames, curl2d, numbers, setup, write

def run(lb, a, grid):
    fine = 4 if grid == "uniform fine" else 1
    D, U, Re = a.d * fine, a.u, 100.0
    bl, bw = numbers(a.box)
    nx, ny = int(bl * D), int(bw * D)
    cx, cy = nx / 3.0, ny / 2.0 - 0.5
    sim = lb.Simulation(shape=(nx, ny), lattice="D2Q9", collision=lb.Regularised(viscosity=U * D / Re), devices=a.device)
    for face in ("x-", "x+", "y-", "y+"):
        sim.boundary(face, lb.EquilibriumBoundary(density=1.0, velocity=(U, 0.0, 0.0)))
    body = sim.geometry.add(lb.Cylinder((cx, cy, 0.0), D / 2, axis="z"), kind="wall", force=True, interpolated=True)
    sim.init("u", f"{U}, {0.2 * U}*exp(-((x - {cx + 2 * D})*(x - {cx + 2 * D}) + (y - {cy})*(y - {cy}))/{D * D})")
    if grid == "refined":
        box = lambda t: [int(round(cx + t[0] * D)), int(round(cy + 0.5 - t[2] * D)), int(round(cx + t[1] * D)), int(round(cy + 0.5 + t[2] * D))]
        o, i = box(numbers(a.outer)), box(numbers(a.inner))
        first = sim.add_refinement((o[0], o[1]), (o[2], o[3]))
        sim.add_refinement((2 * (i[0] - o[0]), 2 * (i[1] - o[1])), (2 * (i[2] - o[0]), 2 * (i[3] - o[1])), parent=first)
    sim.finalize()
    patches = sim.patches
    cells = [int(np.prod(p["interior"])) for p in patches]
    work = sum(n / p["dx"] for n, p in zip(cells, patches)) * fine
    unit, scale, rows, n = D / U, 2.0 / (U * U * D), [], 0
    fr = Frames(a.frames if grid == "refined" else None, "cylinder_refined", D=D, cx=cx, cy=cy, dx=[p["dx"] for p in patches], origin=[p["origin"][:2] for p in patches])
    seconds = 0.0
    while sim.time < a.time * unit:
        n += 1
        start = time.perf_counter()
        sim.run(int(round(n * unit / 40)) - sim.time)
        F = sim.forces(body)["force"]
        seconds += time.perf_counter() - start
        rows.append([sim.time / unit, scale * F[0], scale * F[1]])
        if fr.path and a.time * unit - sim.time < 24 * unit and n % 3 == 0:
            fr.add(sim.time / unit, **{f"w{p['level']}": curl2d(np.asarray(sim.field("u", patch=p["index"]))[:, :, 0] / U) * D / p["dx"] for p in patches})
    fr.save()
    q = np.array(rows)
    late = q[q[:, 0] > q[-1, 0] - a.time * 60 / 260]
    c = late[:, 2] - late[:, 2].mean()
    up = np.where((c[:-1] < 0) & (c[1:] >= 0))[0]
    tc = late[up, 0] - c[up] * np.diff(late[:, 0])[up] / (c[up + 1] - c[up])
    whole = (late[:, 0] >= tc[0]) & (late[:, 0] < tc[-1])
    r = [late[whole, 1].mean(), np.sqrt(np.mean(late[whole, 2] ** 2)), (len(tc) - 1) / (tc[-1] - tc[0])]
    print(f"{grid}: cells {' + '.join(map(str, cells))}, updates per coarse step {work:.3g}, cD {r[0]:.4f} cL_rms {r[1]:.4f} St {r[2]:.4f}, {seconds:.0f} s", flush=True)
    tag = grid.replace(" ", "_")
    late[:, 0] -= tc[0]
    write(a.out / f"cylinder_refined_{tag}_history.csv", ["t_U_over_D", "cD", "cL"], late[late[:, 0] >= 0], f"{grid} grid; time zero at an upward zero crossing of the lift")
    return [grid, sum(cells), work, *r, seconds]

def main():
    lb, a = setup(__doc__, grids="uniform coarse,refined,uniform fine", d=10, u=0.05, box="60,50", time=260.0, outer="-3,15,4", inner="-1.5,5,2")
    if a.quick:
        a.box, a.time = "36,20", 60.0
    rows = [run(lb, a, g) for g in a.grids.split(",")]
    write(a.out / "cylinder_refined.csv", ["grid", "cells", "updates_per_coarse_step", "cD_mean", "cL_rms", "St", "seconds"], rows, f"free cylinder, Re = 100, box {a.box} D, {a.d} cells per diameter on the coarse grid, U = {a.u}")

if __name__ == "__main__":
    main()
