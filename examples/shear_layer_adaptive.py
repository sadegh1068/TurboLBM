"""Two shear layers roll up into vortices on an adaptive grid: the fine tiles follow the layers.

Prints the number of cells next to that of a uniform fine grid and draws vorticity and tiles at three times in shear_layer_adaptive.png.
The flow is the periodic double shear layer of M. L. Minion and D. L. Brown, J. Comput. Phys. 138, 734 (1997), here at Re = 10,000.
"""
import matplotlib.pyplot as plt
import numpy as np
import turbolbm as lb

N, levels, block = 256, 2, 8        # cells of the coarse grid per side, levels of finer tiles, coarse cells per tile and side
u, Re = 0.04, 10_000                # speed of the layers in cells per step, Reynolds number

sim = lb.Simulation(shape=(N, N), lattice="D2Q9", collision=lb.Regularised(viscosity=u * N / Re), devices="auto")
sim.init("u", f"{u}*where(y < {N / 2}, tanh(80*((y + 0.5)/{N} - 0.25)), tanh(80*(0.75 - (y + 0.5)/{N}))), {0.05 * u}*sin(2*pi*((x + 0.5)/{N} + 0.25))")
sim.amr(levels=levels, block=block, u_ref=u, refine=0.03)

fig, axes = plt.subplots(1, 3, figsize=(8, 2.7), layout="constrained")
for ax, time in zip(axes, (0.4, 0.8, 1.2)):                                         # in units of N / u
    sim.run(round(time * N / u) - sim.time)
    velocity = np.asarray(sim.amr_composite("u"), dtype=float).reshape(N << levels, N << levels, -1) / u    # on a uniform grid of the finest cells
    ux, uy = velocity[..., 0], velocity[..., 1]
    h = 1 / (N << levels)
    vorticity = (np.roll(uy, -1, 0) - np.roll(uy, 1, 0) - np.roll(ux, -1, 1) + np.roll(ux, 1, 1)) / (2 * h)
    image = ax.imshow(vorticity.T, origin="lower", extent=(0, 1, 0, 1), cmap="RdBu_r", vmin=-60, vmax=60)
    for level, colour in ((1, "0.6"), (2, "black")):
        side = block / 2 ** (level - 1) / N
        for tile in sim.amr_tiles(level):
            ax.add_patch(plt.Rectangle(tile * side, side, side, fill=False, edgecolor=colour, linewidth=0.3))
    cells = N * N + sum(len(sim.amr_tiles(level)) * (2 * block) ** 2 for level in (1, 2))
    print(f"time {time}: {cells:,} cells, {100 * cells / (N << levels) ** 2:.0f} % of a uniform fine grid")
    ax.set(title=f"time {time} N / u", xlabel="x / N", ylabel="y / N")
fig.colorbar(image, ax=axes, label="vorticity N / u", shrink=0.65)
fig.savefig("shear_layer_adaptive.png", dpi=150)
