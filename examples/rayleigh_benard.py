"""Rayleigh-Benard convection: a layer of air, heated from below and cooled from above, forms steady rolls (thermal model).

Prints the Nusselt number, the heat flux divided by that of the resting layer, and draws the temperature in rayleigh_benard.png.
Published for Ra = 10000 by R. M. Clever and F. H. Busse, J. Fluid Mech. 65, 625 (1974).
"""
import matplotlib.pyplot as plt
import numpy as np
import turbolbm as lb

Ra, Pr = 10000, 0.71                # Rayleigh number, Prandtl number of air
H = 64                              # height of the layer, in cells
W = round(2 * np.pi / 3.117 * H)    # width of one pair of rolls
u = 0.08                            # sqrt(gravity * beta * temperature difference * H), in cells per step
viscosity = u * H * np.sqrt(Pr / Ra)
alpha = viscosity / Pr              # thermal diffusivity

heat = lb.Thermal(alpha=alpha, beta=1.0, gravity=(0, -u**2 / H, 0), T0=0.0, T_ref=0.0)
sim = lb.Simulation(shape=(W, H + 2), lattice="D2Q9", collision=lb.TRT(viscosity=viscosity), modules=[heat], devices="auto")
sim.boundary("x-", lb.Periodic())
sim.boundary("x+", lb.Periodic())
sim.boundary("y-", lb.Wall(temperature=0.5))
sim.boundary("y+", lb.Wall(temperature=-0.5))
sim.init("T", f"0.5 - (y - 0.5)/{H} + 0.01*cos(2*pi*x/{W})*sin(pi*(y - 0.5)/{H})")   # heat conduction and a small disturbance

sim.run(int(4 * H**2 / alpha))      # 4 thermal diffusion times

T = np.asarray(sim.fields["T"].host())[:, 1:-1, 0]
velocity = np.asarray(sim.fields["u"].host())[:, 1:-1, 0]
nusselt = 1 + (velocity[..., 1] * T).mean(dtype=float) * H / alpha
print(f"Nusselt number: {nusselt:.3f}, published: 2.661")

x, y = (np.arange(2 * W) + 0.5) / H, (np.arange(H) + 0.5) / H
T, velocity = np.tile(T, (2, 1)), np.tile(velocity, (2, 1, 1))      # the flow is periodic: draw it twice
fig, ax = plt.subplots(figsize=(6, 2), layout="constrained")
image = ax.pcolormesh(x, y, T.T, cmap="inferno", vmin=-0.5, vmax=0.5, shading="gouraud", rasterized=True)
stream = np.cumsum(velocity[..., 0], axis=1)      # stream function: the flow follows its contour lines
ax.contour(x, y, stream.T, stream.max() * np.linspace(-0.9, 0.9, 10), colors="white", linewidths=0.8, linestyles="solid")
ax.set(aspect="equal", xlabel="x / H", ylabel="y / H", xlim=(0, 4), ylim=(0, 1), xticks=range(5), yticks=[0, 0.5, 1])
fig.colorbar(image, label="temperature", shrink=0.9, ticks=[-0.5, 0, 0.5])
fig.savefig("rayleigh_benard.png", dpi=200)
