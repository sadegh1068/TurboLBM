"""Dam break: a column of water, as high as it is wide, collapses on a dry floor (free surface, turbulence model).

Prints the time that the water front needs to spread from 1.44 to 6 column widths, and draws the water in dam_break.png.
Measured with two column sizes by J. C. Martin and W. J. Moyce, Phil. Trans. R. Soc. Lond. A 244, 312 (1952).
"""
import matplotlib.pyplot as plt
import numpy as np
import turbolbm as lb

a = 160                             # width and height of the water column, in cells
u = 0.057                           # sqrt(gravity * a), in cells per step
gravity = u**2 / a
time_unit = a / u                   # sqrt(a / gravity), in steps
nx, ny, nz = 7 * a + 2, 5 * a // 4 + 2, 4

surface = lb.FreeSurface(sigma=gravity * a**2 / 445, velocity_clamp=0.35)   # Bond number 445: water, column of 5.7 cm
sim = lb.Simulation(shape=(nx, ny, nz), lattice="D3Q19", collision=lb.TRT(viscosity=u * a / 42000), modules=[surface], devices="auto")
for face in ("x-", "x+", "y-", "y+"):
    sim.boundary(face, lb.Wall())
for face in ("z-", "z+"):
    sim.boundary(face, lb.Periodic())
sim.add(lb.BodyForce((0, -gravity, 0)))
sim.add(lb.Subgrid("smagorinsky", 0.17))
sim.fill(lb.Box((-1, -1, -1), (a + 0.5, a + 0.5, nz + 1)))
sim.init("rho", f"where(x < {a + 0.5}, where(y < {a + 0.5}, 1 + 3*{gravity}*({a + 0.5} - y), 1), 1)")   # hydrostatic pressure

times, fronts, pictures = [], [], []
for n in range(161):
    sim.run(round(n * 0.025 * time_unit) - sim.time)
    water = np.asarray(sim.fields["fill_level"].host()).mean(axis=2)[1:-1, 1:-1]
    times.append(sim.time / time_unit)
    fronts.append((np.where(water[:, :4].max(axis=1) > 0.5)[0].max() + 1) / a)
    if n % 80 == 0:
        pictures.append(water)

spread = np.interp(6, fronts, times) - np.interp(1.44, fronts, times)
print(f"front from 1.44 to 6 column widths: {spread:.2f} sqrt(a/g), measured: 2.87 and 3.10")

fig, axes = plt.subplots(len(pictures), 1, figsize=(6, 3.6), layout="constrained")
for n, (ax, water) in enumerate(zip(axes, pictures)):
    x, y = [(np.arange(size) + 0.5) / a for size in water.shape]
    ax.contourf(x, y, water.T, levels=[0.5, 2], colors=["#257de0"])
    ax.set(xlim=(0, 7), ylim=(0, 1.15), aspect="equal", ylabel="y / a", xticks=range(8) if n == 2 else [], yticks=[0, 1])
    ax.text(6.9, 1.05, f"t = {2 * n} sqrt(a/g)", ha="right", va="top")
axes[-1].set_xlabel("x / a")
fig.savefig("dam_break.png", dpi=200)
