"""Wake of a sphere at Re = 200 on a refined grid: two nested patches, each with cells half as large, around the sphere.

Prints the length of the recirculation zone behind the sphere and draws the flow in sphere_refined.png.
Published by T. A. Johnson and V. C. Patel, J. Fluid Mech. 378, 19 (1999), Fig. 4: 1.46 diameters.
"""
import matplotlib.pyplot as plt
import numpy as np
import turbolbm as lb

D = 8                               # diameter of the sphere in cells of the coarse grid; 32 on the inner patch
u, Re = 0.08, 200                   # speed of the stream in cells per step, Reynolds number
nx, ny, nz = 14 * D, 10 * D, 10 * D
centre = (4 * D, ny / 2 - 0.5, nz / 2 - 0.5)

sim = lb.Simulation(shape=(nx, ny, nz), lattice="D3Q27", collision=lb.Cumulant(viscosity=u * D / Re), devices="auto")
for face in ("x-", "x+", "y-", "y+", "z-", "z+"):
    sim.boundary(face, lb.EquilibriumBoundary(density=1.0, velocity=(u, 0, 0)))
sim.init("u", f"{u}, 0, 0")
sim.geometry.add(lb.Sphere(centre, D / 2), interpolated=True)
outer = sim.add_refinement((2 * D, 3 * D, 3 * D), (10 * D, 7 * D, 7 * D))
sim.add_refinement((2 * D, 2 * D, 2 * D), (10 * D, 6 * D, 6 * D), parent=outer)     # in cells of the outer patch

sim.run(int(40 * D / u))            # the time in which the stream passes 40 diameters

fig, ax = plt.subplots(figsize=(6, 3.2), layout="constrained")
for patch in sim.patches:
    dx, origin = patch["dx"], patch["origin"]
    velocity = np.asarray(sim.field("u", patch=patch["index"]), dtype=float) / u
    x, y, z = [(origin[i] + dx * np.arange(patch["interior"][i]) - centre[i]) / D for i in range(3)]
    middle = velocity[:, :, len(z) // 2 - 1:len(z) // 2 + 1].mean(axis=2)
    image = ax.pcolormesh(x, y, np.hypot(middle[..., 0], middle[..., 1]).T, cmap="viridis", vmin=0, vmax=1.2, rasterized=True)
    ax.add_patch(plt.Rectangle((x[0], y[0]), x[-1] - x[0], y[-1] - y[0], fill=False, edgecolor="black", linestyle="--"))
ax.streamplot(x, y, middle[..., 0].T, middle[..., 1].T, color="white", linewidth=0.6, arrowsize=0.6, density=1)
ax.add_patch(plt.Circle((0, 0), 0.5, color="0.6", zorder=3))
ax.set(aspect="equal", xlabel="x / D", ylabel="y / D", xlim=(-2.4, 6.4), ylim=(-2.3, 2.3))
fig.colorbar(image, label="speed / speed of the stream", shrink=0.9)
fig.savefig("sphere_refined.png", dpi=200)

axis = middle[:, len(y) // 2 - 1:len(y) // 2 + 1, 0].mean(axis=1)
behind = np.where((x[:-1] > 0.55) & (axis[:-1] < 0) & (axis[1:] >= 0))[0][0]
end = x[behind] - axis[behind] * (x[behind + 1] - x[behind]) / (axis[behind + 1] - axis[behind])
print(f"length of the recirculation zone: {end - 0.5:.2f} diameters, published: 1.46")
