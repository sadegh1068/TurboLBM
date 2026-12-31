"""Adaptive refinement: the roll-up of two thin shear layers in a periodic box on a coarse grid, on the same grid with levels of tiles that follow the layers, and on finer uniform grids up to that of the finest cells.

Reference: the uniform fine grid of this script. The flow is the thin double shear layer of Minion and Brown, J. Comput. Phys. 138, 734 (1997), at Re = 10,000 (box length N and speed U of the layers).
D2Q9, regularised collision. The error is the root mean square of the velocity difference from the uniform fine grid over the whole box, divided by U. Both velocities are first averaged over the cells of the
coarse grid, because a coarse cell holds an average. The seconds are those inside run(), without output.
"""
import time

import matplotlib
import numpy as np

from vcommon import setup, write

RE, DELTA, KICK = 1.0e4, 80.0, 0.05

def grids(a):
    """Name of each run and the number of its cells across a cell of the coarse grid (without the tiles)."""
    return {"uniform coarse": 1, **{f"uniform {a.n << l}": 1 << l for l in range(1, a.levels)}, "adaptive": 1, "uniform fine": 1 << a.levels}

def run(lb, a, grid, times):
    fine = grids(a)[grid]
    n, u = a.n * fine, a.u
    sim = lb.Simulation(shape=(n, n), lattice="D2Q9", collision=lb.Regularised(viscosity=u * n / RE), devices=a.device)
    x, y = f"((x + 0.5)/{n})", f"((y + 0.5)/{n})"
    sim.init("u", f"{u}*where({y} < 0.5, tanh({DELTA}*({y} - 0.25)), tanh({DELTA}*(0.75 - {y}))), {KICK * u}*sin(2*pi*({x} + 0.25))")
    if grid == "adaptive":
        sim.amr(levels=a.levels, block=a.block, u_ref=u, refine=a.refine)
    sim.finalize()
    fields, tiles, rows, seconds, updates = [], [], [], 0.0, 0.0
    part = max(1, n // 64)          # the tiles are counted this often
    for t in times:
        end = round(t * n / u)
        while sim.time < end:
            steps = min(part * 16, end - sim.time)
            start = time.perf_counter()
            sim.run(steps)
            seconds += time.perf_counter() - start
            cells = [n * n] + ([v["cells"] for v in sim.amr_info()["levels"]] if grid == "adaptive" else [])
            updates += steps * sum(c << l for l, c in enumerate(cells))
        fields.append(np.squeeze(np.asarray(sim.amr_composite("u") if grid == "adaptive" else sim.field("u"))).astype(np.float64) / u)
        tiles.append([sim.amr_tiles(l) for l in range(1, a.levels + 1)] if grid == "adaptive" else [])
        rows.append([grid, t, sum(cells), updates, seconds])
        print(f"{grid}, time {t}: {sum(cells):,} cells, {updates:.3g} updates, {seconds:.1f} s", flush=True)
    print(sim.warnings())
    return fields, tiles, rows

def vorticity(a, v, tiles):
    """A coarser cell repeats its value in v, so the differences are taken across the cells of its level."""
    n, out = v.shape[0], np.zeros(v.shape[:2])
    width = np.full(v.shape[:2], n // a.n if tiles else 1)      # of a cell, in values of v
    for l, level in enumerate(tiles, 1):
        side = a.block * (n // a.n) >> (l - 1)
        for x, y in level[:, :2] * side:
            width[x:x + side, y:y + side] = n // a.n >> l
    for s in np.unique(width):
        w = (np.roll(v[..., 1], -s, 0) - np.roll(v[..., 1], s, 0) - np.roll(v[..., 0], -s, 1) + np.roll(v[..., 0], s, 1)) * n / (2 * s)
        out[width == s] = w[width == s]
    return out

def difference(a, v, r):
    """Size of the difference of two velocity fields, both averaged over the cells of the coarse grid."""
    p, q = (w.reshape(a.n, w.shape[0] // a.n, a.n, w.shape[1] // a.n, -1).mean(axis=(1, 3)) for w in (v, r))
    return np.sqrt(np.sum((p - q) ** 2, axis=2))

def draw(a, runs, times, path):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    fig, axes = plt.subplots(2, 3, figsize=(11, 8.4), layout="constrained")
    k = len(times) - 1
    for ax, grid in zip(axes[0], ("uniform coarse", "adaptive", "uniform fine")):
        image = ax.imshow(vorticity(a, runs[grid][0][k], runs[grid][1][k]).T, origin="lower", extent=(0, 1, 0, 1), cmap="RdBu_r", vmin=-60, vmax=60)
        ax.set(title=grid + " grid", xlabel="x / N", ylabel="y / N")
    fig.colorbar(image, ax=axes[0], label="vorticity N / U", shrink=0.85)
    for level, tiles in enumerate(runs["adaptive"][1][k], 1):
        side = a.block / 2 ** (level - 1) / a.n
        for tile in tiles:
            axes[0][1].add_patch(plt.Rectangle(tile * side, side, side, fill=False, edgecolor="0.6" if level == 1 else "black", linewidth=0.15))
    norm = LogNorm(1e-3, 100 * difference(a, runs["uniform coarse"][0][k], runs["uniform fine"][0][k]).max(), clip=True)
    for ax, grid in zip(axes[1], ("uniform coarse", "adaptive")):
        image = ax.imshow(100 * difference(a, runs[grid][0][k], runs["uniform fine"][0][k]).T, origin="lower", extent=(0, 1, 0, 1), cmap="viridis", norm=norm)
        ax.set(title="error of the " + grid + " grid", xlabel="x / N", ylabel="y / N")
    fig.colorbar(image, ax=axes[1][:2], label="velocity error in % of U", location="bottom", shrink=0.7)
    both = axes[1][2]
    for grid, style in zip([g for g in runs if g != "uniform fine"], ("o-", "^-", "v-", "s-", "D-", "P-")):
        seconds = runs[grid][2][-1][4]
        both.semilogy(times, [100 * r[-1] for r in runs[grid][2]], style, label=f"{grid}, {seconds:.0f} s" if seconds >= 10 else f"{grid}, {seconds:.2g} s")
    both.set(title="error over time", xlabel="time, in N / U", ylabel="rms velocity error in % of U")
    both.grid(alpha=0.3)
    both.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize="small")
    fig.savefig(path, dpi=160, bbox_inches="tight")

def main():
    lb, a = setup(__doc__, n=256, levels=3, block=16, u=0.04, refine=0.02, times="0.2,0.4,0.6,0.8,1.0,1.2", plot="shear_layer_adaptive.png")
    if a.quick:
        a.n, a.block, a.refine, a.times = 128, 8, 0.08, "0.2,0.4"
    times = [float(t) for t in a.times.split(",")]
    runs = {grid: run(lb, a, grid, times) for grid in grids(a)}
    for grid, (fields, _, rows) in runs.items():
        for v, r, row in zip(fields, runs["uniform fine"][0], rows):
            row.append(float(np.sqrt(np.mean(difference(a, v, r) ** 2))))
    write(a.out / "shear_layer_adaptive.csv", ["grid", "time_U_over_N", "cells", "updates", "seconds", "velocity_error_over_U"], [r for _, _, rows in runs.values() for r in rows],
          f"double shear layer, Re = {RE:g}, {a.n} cells per side on the coarse grid, {a.levels} levels of tiles, block {a.block}, refine {a.refine}, U = {a.u}")
    draw(a, runs, times, a.out / a.plot)
    for grid, (_, _, rows) in runs.items():
        print(f"{grid}: velocity error {100 * rows[-1][-1]:.2f} % of U, {rows[-1][2]:,} cells, {rows[-1][4]:.0f} s")

if __name__ == "__main__":
    main()
