"""Rising bubble: a light bubble rises in a heavier liquid and flattens (two-phase model, density ratio 10).

Prints the height of the bubble at t = 3 and draws its outline and the speed of the flow in rising_bubble.png.
Lengths, times and speeds are in the units of the benchmark.
Benchmark of S. Hysing et al., Int. J. Numer. Methods Fluids 60, 1259 (2009), case 1; three codes give 1.080 to 1.082.
"""
import matplotlib.pyplot as plt
import numpy as np
import turbolbm as lb

N = 256                             # cells per unit length; the box is 1 wide and 2 high
u = 0.005                           # reference speed sqrt(2 r g) = 0.7 of the benchmark, in cells per step
dt = u / 0.7 / N                    # duration of one step
xi = 4.0                            # thickness of the interface, in cells
profile = 0.5 * (1 + np.tanh(2 * np.arange(-40, 41) / xi))
correction = 1.5 * xi * ((profile[2:] - profile[:-2]) ** 2 / 4).sum()     # surface tension of the interface on this grid
gravity = 0.98 * dt**2 * N

liquid_and_gas = lb.PhaseField(rho_heavy=1.0, rho_light=0.1, nu_heavy=0.01 * dt * N**2, nu_light=0.01 * dt * N**2,
                               sigma=0.0245 * dt**2 * N**3 / correction, xi=xi, mobility=u)
sim = lb.Simulation(shape=(N, 2 * N + 2), lattice="D2Q9", modules=[liquid_and_gas], devices="auto")
for face, condition in (("x-", lb.Periodic()), ("x+", lb.Periodic()), ("y-", lb.Wall()), ("y+", lb.Wall())):
    sim.boundary(face, condition)
sim.init("phi", f"0.5*(1 + tanh(2*(sqrt((x - {N / 2 - 0.5})**2 + (y - {N / 2 + 0.5})**2) - {N / 4})/{xi}))")

ramp = np.sin(np.pi * (np.arange(64) + 0.5) / 64) ** 2      # raise gravity slowly, so that no sound waves start
steps = round(8 * 2 * N * np.sqrt(3) / 64)
for level in np.cumsum(ramp) / ramp.sum():
    sim.set_parameter("gravity", (0, -gravity * level, 0))
    sim.run(steps)
start = 0.5 * steps * 63            # effective start, in steps; gravity is half on, so the bubble already moves slowly

x, y = (np.arange(N) + 0.5) / N, (np.arange(2 * N) + 0.5) / N
fig, axes = plt.subplots(1, 4, figsize=(6, 3.2), layout="constrained", sharey=True)
for t, ax in enumerate(axes):
    sim.run(max(0, round(start + t / dt) - sim.time))
    phi = np.asarray(sim.fields["phi"].host(), dtype=float)[:, 1:-1, 0]
    speed = np.linalg.norm(np.asarray(sim.fields["u"].host())[:, 1:-1, 0], axis=-1) / dt / N
    image = ax.pcolormesh(x, y, speed.T, cmap="Blues", vmin=0, vmax=0.55, rasterized=True)
    ax.contour(x, y, phi.T, levels=[0.5], colors="#d95f0e", linewidths=2)
    ax.set(title=f"t = {t}", aspect="equal", xlabel="x", xticks=[0, 1], yticks=[0, 1, 2])
axes[0].set_ylabel("y")
fig.colorbar(image, ax=axes, label="speed", shrink=0.8, ticks=[0, 0.25, 0.5])
fig.savefig("rising_bubble.png", dpi=200)

gas = np.clip(1.5 - 2 * phi, 0, 1)
print(f"height of the bubble at t = 3: {(gas * y).sum() / gas.sum():.3f}, published: 1.080 to 1.082")
