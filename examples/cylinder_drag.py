"""Schaefer-Turek (1996) DFG benchmark 2D-1: steady flow past a cylinder at Re = 20.

Uses the Schaefer-Turek channel geometry with D2Q9, TRT collision and
interpolated bounce-back on the cylinder. Prints the drag coefficient as
the flow develops and saves the drag history and velocity magnitude to
cylinder_drag.png.

Published drag coefficient: 5.57953523384.
Reference: https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark1_re20.html

Requires TurboLBM, NumPy and Matplotlib. Run with:

    python examples/cylinder_drag.py
"""

import matplotlib.pyplot as plt
import numpy as np
import turbolbm as lb

RE = 20
D = 20                         # cylinder diameter, in lattice cells
U = 0.02                       # mean inlet velocity, in lattice units
NU = U * D / RE
PUBLISHED_CD = 5.57953523384
DURATION = 100.0               # flow-through times, measured as t * U / D

# Channel: length 22D, height 4.1D. The two extra rows are wall cells.
H = 41 * D // 10
NX, NY = 22 * D + 1, H + 2
CX, CY = 2.0 * D, 2.0 * D + 0.5
RADIUS = D / 2.0

sim = lb.Simulation(
    shape=(NX, NY),
    lattice="D2Q9",
    collision=lb.TRT(viscosity=NU),
    devices="auto",
)
sim.boundary("y-", lb.Wall())
sim.boundary("y+", lb.Wall())
sim.boundary("x-", lb.RegularisedInlet((1.5 * U, 0.0)))
sim.boundary("x+", lb.RegularisedOutlet(1.0))

body = sim.geometry.add(
    lb.Cylinder((CX, CY, 0.0), RADIUS, axis="z"),
    kind="wall",
    force=True,
    interpolated=True,
)

# Fully developed parabolic inlet profile; initialise the rest of the
# channel with the same profile to avoid an unnecessary start-up transient.
sim.init("u", f"6*{U}*(y - 0.5)*({H + 0.5} - y)/{H * H}, 0")
sim.finalize()

y_inlet = np.arange(1, H + 1, dtype=float) - 0.5
with sim.fields["u"].edit() as velocity:
    velocity[0, :, 0, :] = 0.0
    velocity[0, 1 : H + 1, 0, 0] = (
        6.0 * U * y_inlet * (H - y_inlet) / H**2
    )

print(
    f"Grid {NX} x {NY}, D = {D}, Re = {RE}, "
    f"U = {U:g}, viscosity = {NU:g}",
    flush=True,
)

convective_steps = D / U
sample_steps = max(1, round(convective_steps / 2.0))
end_step = round(DURATION * convective_steps)
times = []
drag_coefficients = []
sample_index = 0

while sim.time < end_step:
    target_step = min(sim.time + sample_steps, end_step)
    sim.run(target_step - sim.time)

    force = sim.forces(body)["force"]
    cd = 2.0 * force[0] / (U * U * D)
    t_star = sim.time / convective_steps
    times.append(t_star)
    drag_coefficients.append(cd)

    # Print every five flow-through times; retain the full history for the plot.
    if (sample_index + 1) % 10 == 0 or sim.time == end_step:
        print(f"t U/D = {t_star:7.2f}   Cd = {cd:9.5f}", flush=True)
    sample_index += 1

# Average the settled part of the run rather than reporting a single sample.
times = np.asarray(times)
drag_coefficients = np.asarray(drag_coefficients)
late = times >= max(0.0, DURATION - 20.0)
mean_cd = drag_coefficients[late].mean()
std_cd = drag_coefficients[late].std()

relative_error_pct = 100.0 * (mean_cd - PUBLISHED_CD) / PUBLISHED_CD

print(
    f"Mean Cd over the final {DURATION - times[late][0]:.1f} D/U: "
    f"{mean_cd:.5f} (published: {PUBLISHED_CD:.5f}, "
    f"difference: {relative_error_pct:+.2f}%, "
    f"standard deviation: {std_cd:.5f})",
    flush=True,
)

# Copy the final velocity field from the GPU and plot its magnitude.
velocity = np.asarray(sim.fields["u"].host(), dtype=float)[:, :, 0, :]
speed = np.hypot(velocity[..., 0], velocity[..., 1])

fig, (ax_flow, ax_drag) = plt.subplots(
    2, 1,
    figsize=(6, 4.5),
    layout="constrained",
    height_ratios=(1, 1.6),
)

x = np.arange(NX)
y = np.arange(NY)
image = ax_flow.pcolormesh(
    x / D,
    y / D,
    speed.T,
    shading="auto",
    cmap="viridis",
)
ax_flow.add_patch(
    plt.Circle((CX / D, CY / D), 0.5, color="0.35", zorder=3)
)
ax_flow.set(
    aspect="equal",
    xlabel="x / D",
    ylabel="y / D",
    title="Velocity magnitude",
)
fig.colorbar(image, ax=ax_flow, label="|u| (lattice units)")

ax_drag.plot(times, drag_coefficients, linewidth=1.2, label="Instantaneous Cd")
ax_drag.axhline(
    mean_cd,
    color="black",
    linestyle="--",
    linewidth=1.0,
    label=f"Final mean = {mean_cd:.4f}",
)
ax_drag.set(
    xlabel="t U / D",
    ylabel="Drag coefficient, Cd",
    title=f"Drag history (Re = {RE})",
)
ax_drag.grid(True, alpha=0.3)
ax_drag.legend()

fig.savefig("cylinder_drag.png", dpi=200)
print("Saved cylinder_drag.png", flush=True)
