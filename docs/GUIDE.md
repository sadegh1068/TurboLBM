# User guide

This page goes from a real flow to a finished run: how to choose the cells, the speed and the viscosity, how to use real units, how to save results, and how to continue a run later.

The example is a cylinder of 1 cm in water that flows at 1 cm/s. The Reynolds number is 100, so vortices leave the cylinder in turn, first on one side and then on the other. The blocks in sections 2 to 4 form one script: copy them one after another into `cylinder.py`. You need [TurboLBM](../README.md#install) and Matplotlib.

- [1. Choose cells, speed and viscosity](#1-choose-cells-speed-and-viscosity)
- [2. Set up the flow in real units](#2-set-up-the-flow-in-real-units)
- [3. Run and measure](#3-run-and-measure)
- [4. Save fields](#4-save-fields)
- [5. Stop and restart](#5-stop-and-restart)
- [6. If the run fails](#6-if-the-run-fails)
- [7. Wall function for turbulent flow](#7-wall-function-for-turbulent-flow)
- [8. Adaptive refinement](#8-adaptive-refinement)

## 1. Choose cells, speed and viscosity

TurboLBM measures lengths in cells and time in steps. These are lattice units: a speed is in cells per step, a viscosity in cells^2 per step, and the density of the fluid is about 1.

A computed flow matches the real one if both have the same shape and the same Reynolds number:

```text
Re = speed * length / viscosity
```

The length is the size that matters for your flow, such as the diameter of a body or the height of a channel. You choose two numbers, and the third follows:

1. **Cells along this length.** Start with 20 to 40.
2. **Speed in cells per step**, the same speed as in the Reynolds number. Start with 0.05 to 0.1. All speeds in the flow have to stay far below the speed of sound of the method, 0.577.
3. **Viscosity** = speed * cells / Re.

For the cylinder with 20 cells and a speed of 0.1, the viscosity is 0.1 * 20 / 100 = 0.02.

Then check Re / cells. With these settings, the example worked up to 10 and failed at 25. [Section 6](#6-if-the-run-fails) shows how to go higher.

More cells and a lower speed make the errors smaller, but the run takes longer. Twice as many cells need 8 times the work in 2D and 16 times in 3D. Half the speed needs twice the steps. If the real flow has no walls around the body, the sides of the box must also be far enough away. This table changes one choice at a time for the cylinder. The box is given in diameters, length x width:

| Cells | Speed | Box | Drag coefficient | Strouhal number | Work |
|---|---|---|---|---|---|
| **20** | **0.1** | **40 x 30** | **1.37** | **0.168** | **1** |
| 10 | 0.1 | 40 x 30 | 1.25 | 0.171 | 1/8 |
| 40 | 0.1 | 40 x 30 | 1.38 | 0.169 | 8 |
| 20 | 0.2 | 40 x 30 | 1.42 | 0.170 | 1/2 |
| 20 | 0.05 | 40 x 30 | 1.36 | 0.168 | 2 |
| 20 | 0.1 | 30 x 20 | 1.40 | 0.171 | 1/2 |
| 20 | 0.1 | 60 x 50 | 1.35 | 0.167 | 2.5 |
| 20 | 0.05 | 60 x 50 | 1.34 | 0.166 | 5 |
| published | | | 1.33 | 0.164 | |

The Strouhal number is the vortex frequency * diameter / speed. The published values are from Park et al. (1998) and Williamson (1989).

- **Cells:** 10 are too few. Moving the cylinder by half a cell then changes its drag by 11 %. With 20 cells this is 1.4 %, and with 40 cells 0.3 %.
- **Speed:** 0.2 is too fast. Going from 0.1 to 0.05 changes the drag by only 1 %.
- **Box:** once the cells and the speed are good enough, the box has the largest effect.

This is different for each flow, so change your own choices in the same way before you trust a number. Higher Reynolds numbers need more cells.

In 3D, the memory of the GPU sets the limit. A plain D3Q19 run needs 93 bytes per cell, or 55 bytes with `storage="f16s"`. If TurboLBM says that a field needs a larger single buffer than the device allows, use `storage="f16s"`, or split the grid into two parts with `blocks=(1, 1, 2)`. Two parts do not work together with `FreeSlip` or `interpolated=True`, which the example uses.

## 2. Set up the flow in real units

`lb.Units` converts between real units and lattice units. It needs three pairs, each with the real value first and the lattice value second:

```python
import matplotlib.pyplot as plt
import numpy as np
import turbolbm as lb

diameter = 0.01         # m
speed = 0.01            # m/s
density = 1000.0        # kg/m^3
viscosity = 1.0e-6      # m^2/s, water

D = 20                  # cells per diameter
u = 0.1                 # speed in cells per step

units = lb.Units(length=(diameter, D), velocity=(speed, u), density=(density, 1.0))
nu = units.viscosity(viscosity)    # viscosity in lattice units

print(f"Reynolds number {speed * diameter / viscosity:.0f}, viscosity {nu:.3f} in lattice units")
print(f"one cell is {1000 * units.m:.2f} mm, one step is {1000 * units.s:.2f} ms")
```

It prints:

```text
Reynolds number 100, viscosity 0.020 in lattice units
one cell is 0.50 mm, one step is 5.00 ms
```

- `units.length`, `velocity`, `viscosity`, `time`, `acceleration`, `density`, `surface_tension` and `force_density` turn a real value into lattice units.
- `units.m`, `units.s` and `units.kg` are the size of a cell in metres, of a step in seconds, and of the unit of mass in kilograms. Multiply by them to get real values back.

Now the box, its sides and the cylinder:

```python
nx, ny = 40 * D, 30 * D
centre = (12 * diameter, 15 * diameter, 0)    # m

sim = lb.Simulation(shape=(nx, ny), lattice="D2Q9", collision=lb.TRT(viscosity=nu), units=units, devices="auto")
sim.boundary("x-", lb.VelocityInlet((u, 0)))
sim.boundary("x+", lb.PressureOutlet())
sim.boundary("y-", lb.FreeSlip())
sim.boundary("y+", lb.FreeSlip())

cylinder = sim.geometry.add(lb.Cylinder(centre, diameter / 2), si=True, force=True, interpolated=True)
sim.init("u", "u, 0.2*u*exp(-((x - 14*D)**2 + (y - Ny/2)**2) / D**2)", u=u, D=D)
```

- Everything is in lattice units, unless you pass `si=True`. Shapes and `sim.init` accept it, `sim.boundary` does not.
- The centre of the first cell is at 0. The centre of the cylinder is 0.12 m, or 240 cells, downstream of the inlet.
- `interpolated=True` uses the true round surface instead of steps along the cells. `force=True` lets you measure the force.
- The second formula in `sim.init` pushes the water sideways behind the cylinder, so that the vortices start earlier.

**Walls.** A side with `lb.Wall()` uses up one row of cells, and the surface of the wall is on the inner edge of that row. A channel that is H cells high therefore needs `H + 2` cells between two walls, and its middle is at `(H + 1) / 2` cells.

**3D.** Use three numbers in `shape`, the lattice `"D3Q19"`, and a third formula in `sim.init` (here, add `, 0`). Sides without a condition are periodic.

## 3. Run and measure

```python
force = sim.diagnostics.add(lb.BodyForce(cylinder, every=50, name="cylinder"))
sim.output.add(lb.Fields("output", ["u", "rho"], every=round(units.time(10))))    # a file every 10 s
sim.checkpoint("checkpoints", every=round(units.time(20)))                        # for a restart

for text in sim.warnings():
    print(text)
sim.run(round(units.time(120)))    # 120 s in the flow

rows = force.values()              # step, force in x, y, z, torque in x, y, z
seconds = rows[:, 0] * units.s
drag, lift = rows[:, 1:3].T * units.kg / units.s**2    # N per metre of cylinder

late = seconds > 60                # without the start of the flow
wave = lift[late] - lift[late].mean()
spectrum = np.abs(np.fft.rfft(wave * np.hanning(wave.size), 16 * wave.size))
frequency = np.fft.rfftfreq(16 * wave.size, seconds[1] - seconds[0])[spectrum.argmax()]    # 1/s

print(f"drag {1000 * drag[late].mean():.3f} mN per metre, coefficient {drag[late].mean() / (0.5 * density * speed**2 * diameter):.2f}")
print(f"one pair of vortices every {1 / frequency:.2f} s, Strouhal number {frequency * diameter / speed:.3f}")
```

It prints:

```text
drag 0.686 mN per metre, coefficient 1.37
one pair of vortices every 5.96 s, Strouhal number 0.168
```

The published values are 1.33 and 0.164. The whole script, with section 4, takes about 10 seconds on an RTX 5050 and about 1.5 minutes on a desktop processor.

- **Before you start the script again,** delete the folders `output` and `checkpoints`, or use other names. TurboLBM refuses to start if the folder already holds checkpoints of another run.
- **For your own case,** change the four real values and `D`. The times (120 s, 60 s, 10 s and 20 s) belong to this flow: the water passes one diameter per second. Plot `lift` against `seconds` to see when your flow has settled. Here the sudden start sends pressure waves through the box, which disturb the forces for about 50 s. Below Re = 47 no vortices form, and the printed frequency means nothing.
- `sim.warnings()` lists what TurboLBM finds doubtful in your set-up, and `sim.describe()` returns the memory per cell and other details. After either call, the set-up can't be changed, so keep them right before `sim.run`.
- **For particles that only follow the flow,** use `lb.Particles(coupling="one_way")`. The default, `"two_way"`, also lets the particles act on the fluid and takes a little longer: with 1,000 such particles on an RTX 5050, one step takes 0.26 ms instead of 0.20 ms on 64 x 64 x 64 cells, and 4.7 ms instead of 4.4 ms on 192 x 192 x 192. The particles take exactly the same paths. Once a particle carries a force, every step spreads the forces over all cells, which takes longer.
- In 3D, the force in N is `rows[:, 1:4] * units.kg * units.m / units.s**2`. For the drag coefficient, divide by the area that the flow meets, here `diameter * nz * units.m` for `nz` layers of cells, instead of `diameter`.

## 4. Save fields

There are two ways.

**Files for ParaView.** `lb.Fields` in section 3 writes a file every 10 s into the folder `output`. Open `fields.vtkhdf.series` in [ParaView](https://www.paraview.org) to see all of them as a film. With `units`, these files are in metres, seconds and kg/m^3. `box=((x0, y0, z0), (x1, y1, z1))` saves only a part, and `stride=2` only every second cell.

**NumPy arrays.** `sim.fields["u"].host()` copies a field from the GPU, always in lattice units:

```python
velocity = sim.fields["u"].host()[:, :, 0] * units.m / units.s                                 # m/s, shape (nx, ny, 2)
pressure = (sim.fields["rho"].host()[:, :, 0] - 1) / 3 * density * (units.m / units.s)**2    # Pa, relative to the outlet
np.savez_compressed("cylinder.npz", velocity=velocity, pressure=pressure, cell=units.m, seconds=seconds, drag=drag, lift=lift)

fig, ax = plt.subplots(figsize=(6, 3.9), layout="constrained")
x, y = [100 * units.m * np.arange(n) for n in (nx, ny)]                                        # cm
image = ax.pcolormesh(x, y, 100 * np.hypot(velocity[..., 0], velocity[..., 1]).T, cmap="viridis", rasterized=True)
ax.add_patch(plt.Circle((100 * centre[0], 100 * centre[1]), 50 * diameter, color="0.6"))
ax.set(aspect="equal", xlabel="x (cm)", ylabel="y (cm)")
fig.colorbar(image, label="speed (cm/s)")
fig.savefig("cylinder.png", dpi=200)
```

![Speed of the water behind the cylinder after 120 s](images/guide_cylinder.png)

For an average over time, add up fields between short runs. Each copy takes time, so take one every few hundred steps, not every step:

```python
mean = np.zeros((nx, ny, 2))
for n in range(40):
    sim.run(150)
    mean += sim.fields["u"].host()[:, :, 0] / 40
print(f"strongest mean backflow behind the cylinder: {100 * mean[..., 0].min() * units.m / units.s:.2f} cm/s")
```

It prints -0.18 cm/s.

## 5. Stop and restart

`sim.checkpoint` in section 3 saves the complete state every 20 s of the flow and keeps the newest two. To stop a run early, there are two ways. Both write a last checkpoint:

- Press Ctrl+C. This also ends the script.
- Put an empty file with the name `STOP` into the folder `output` or `checkpoints`. The script then goes on with the line after `sim.run`.

To continue, write a second script and run it in the same folder. You don't repeat the set-up, because the checkpoint contains it:

```python
import turbolbm as lb

units = lb.Units(length=(0.01, 20), velocity=(0.01, 0.1), density=(1000.0, 1.0))
sim = lb.Simulation.restart("checkpoints")
print(f"continues at {sim.time * units.s:.0f} s")

sim.run(until=round(units.time(200)))
rows = sim.diagnostics["cylinder"].values()    # the whole history, from the first step
```

It prints `continues at 140 s`. The first script ran to 150 s, and the newest checkpoint before that is from 140 s.

- `run(until=...)` counts from the start of the first run, `run(...)` from now.
- The restarted run keeps writing into the same folders. On the same device, its result is the same, bit for bit, as that of a run without a break.

## 6. If the run fails

If the numbers grow without limit, TurboLBM stops with a `NumericalError`. The usual reason is a high Reynolds number on too few cells. Look at Re / cells, which is the same as speed / viscosity in lattice units. In the example above it is 5.

This table shows how far we could raise it for the cylinder, with 20 cells, a speed of 0.1 and a box of 30 x 16 diameters. We tried 10, 25, 50, 100 and 500, for 12000 steps each. The table gives the highest value before the first failure. Some runs failed only near the end, so stay below these limits for long runs:

| Collision model | Boundaries as above | `EquilibriumBoundary` on all four sides |
|---|---|---|
| `TRT(viscosity)` | 10 | less than 10 |
| `Regularised(viscosity, sigma=1.0)` | 25 | 100 |
| `TRT(viscosity)` with `Subgrid("smagorinsky", 0.17)` | 25 | 500 |
| `Regularised(viscosity)` | refused with `FreeSlip` | 500 |
| `Cumulant(viscosity)`, thin 3D layer with D3Q27 | refused with `FreeSlip` | 500 |

So if a run fails, try these:

- **More cells** along the body. Twice as many cells halve the number, and the result becomes more accurate. A [refined patch](../examples/sphere_refined.py) adds them only where you need them.
- **Another collision model.** `Regularised` works with D2Q9 and D3Q19, `Cumulant` with D3Q19 and D3Q27. With `FreeSlip` sides, use `sigma=1.0` for `Regularised`, and D3Q19 for `Cumulant`.
- **Other boundaries.** For a body in a free stream, `lb.EquilibriumBoundary(density=1.0, velocity=(u, 0, 0))` on all sides helps, except with plain `TRT`.
- **A turbulence model** for turbulent flow: `sim.add(lb.Subgrid("smagorinsky", 0.17))`.
- **A speed of 0.1 or less.** With 10 cells, the example failed at a speed of 0.2 and worked at 0.1.

A run that finishes is not yet a correct one. At Re = 500, the runs of this table that finished gave drag coefficients between 1.29 and 1.97. Repeat your run with more cells and see how much the result changes, as in section 1. [VALIDATION.md](VALIDATION.md) shows the cells and settings that we used for our 17 cases with published data.

## 7. Wall function for turbulent flow

In turbulent flow at a high Reynolds number, the layer next to a wall is often thinner than a cell. A plain wall then gives the wrong friction. With `wall_function=True`, the wall slides just enough that its friction, averaged over time, follows the law of the wall:

```python
import turbolbm as lb

sim = lb.Simulation(shape=(64, 42, 64), lattice="D3Q19", collision=lb.Regularised(1e-4))
sim.add(lb.Subgrid("wale", 0.325))
for low, high in ((-9, 0.5), (40.5, 51)):    # a channel, 40 cells high
    sim.geometry.add(lb.Box((-9, low, -9), (73, high, 73)), wall_function=True)
sim.add(lb.BodyForce((3e-7, 0, 0)))
sim.init("u", "0.05 + 0.005*sin(2*pi*z/16)*cos(2*pi*y/20), 0, 0.005*sin(2*pi*x/16)")
sim.run(2000)

wall = sim.wall_function()                   # one row for each cell at the wall
print(wall["u_tau"].mean(), wall["weight"].mean())
```

`wall_function=True` also switches `interpolated=True` on. The wall reads the speed of the flow 5 cells away from it; a number from 1 to 6 instead of `True` sets another distance. In `sim.wall_function()`, `u_tau` is the friction velocity and `weight` tells you where the wall function works: 1 is fully on, 0 is a plain wall. It fades out by itself where the cells are fine enough, where the flow runs backwards at the wall, and where the pressure rises strongly along the flow.

It needs a wall at rest, `Subgrid("wale")`, and `Regularised` with `sigma` of at most 0.9 (the default). TurboLBM refuses it:

- with more than one block;
- with `force=True` on any body, because the measured force would be wrong;
- if the edge of a refined patch is less than 10 cells of that patch away from the wall.

What to expect:

- Along flat, tilted and round walls without separation, the friction came out 4 to 7 % too low.
- Where the flow separates from the wall, it was no better than a plain wall.
- A flow that starts abruptly from rest can fail with it. Start such a flow without it: call `sim.set_parameter("wm_max", 0.0)` and `sim.set_parameter("wm_mix", 0.0)` before the run, and set them to 1.0 and 1.3 once the flow has developed.

## 8. Adaptive refinement

With `sim.amr`, the grid refines itself where the flow needs it. The domain is divided into blocks. Where a sensor finds a thin layer or a vortex, fine tiles cover the blocks, and they go away again when it has passed:

```python
import turbolbm as lb

N, u = 256, 0.04
sim = lb.Simulation(shape=(N, N), lattice="D2Q9", collision=lb.Regularised(viscosity=u * N / 10_000))
sim.init("u", f"{u}*tanh(20*sin(2*pi*(y + 0.5)/{N})), {0.05 * u}*sin(2*pi*(x + 0.5)/{N})")
sim.amr(levels=2, block=8, u_ref=u, refine=0.03)
sim.run(3000)

for level in sim.amr_info()["levels"]:
    print(level["level"], level["tiles"], "of", level["candidates"], "blocks refined")
velocity = sim.amr_composite("u")            # the whole domain on the finest cells, shape (1024, 1024, 1, 2)
```

[`shear_layer_adaptive.py`](../examples/shear_layer_adaptive.py) draws such a flow with its tiles.

**The settings that matter:**

- `levels`: each level halves the cells. The viscosity, the speed and the shape are those of the unrefined grid, as with fixed patches.
- `u_ref` and `refine`: a block is refined where the vorticity, times the cell size and divided by `u_ref`, is above `refine`. So `refine=0.05` asks for about 20 cells across a shear layer. For a turbulent jet or wake, start with 0.2 to 0.4, or most of the domain is refined.
- `buffer`: so many cells around a feature are refined as well. Keep 3 or more.
- `region`: only blocks inside this box are refined.

**When it pays off.** Try a uniform grid that is moderately finer first. If you use `sim.amr`, start from a finer grid with fewer levels: in our 2D shear layer, 512 cells per side with one level came close to the error of a uniform grid with 1024 cells, in half the time. In a 3D vortex ring, adaptive refinement took 2 to 4 times as long as a uniform grid with the same error.

**Check the result.** Look at `sim.warnings()`, and draw the tiles over the vorticity as the example does. If parts of a thin layer stay coarse, the error jumps. In the flow of the example on a coarse grid of 128 cells, it rose from 0.4 to 2.1 % of the speed when `refine` went from 0.2 to 0.3. With a `max_tiles` far too low it was above 20 %, worse than the 8 % without any refinement. So lower `refine`, and act on a warning that there was no tile for some blocks. `sim.amr_info()["cost"]` compares the time of a step with that of a uniform fine grid. Above 1, the uniform grid is faster.

**Read the results.** `sim.amr_field("u", level)` gives the tiles of one level, `sim.amr_composite("u")` the whole domain as one array, and `lb.Fields(..., levels="all")` writes every level for ParaView. `sim.field("u")` and the other calls stay on the unrefined grid, where the cells below the tiles hold the averages of the fine ones. Checkpoints contain the tiles, and a restart goes on bit for bit. On a device with another amount of memory the restart can choose other tiles later on, and it warns about that.

**Turbulence at an inlet** (`lb.SyntheticTurbulence` with `mode="velocity"`) works with `sim.amr`. The inlet has to be a `VelocityInlet`, an `EquilibriumBoundary` or a `MovingWall`; `RegularisedInlet` does not work with any refinement. The unrefined grid makes the eddies there, and the tiles refine them further downstream. So choose `length_scale` large enough for the cells of the unrefined grid.

**Buoyancy** (`lb.Thermal` with `beta` and `gravity`) works with `sim.amr` and with fixed patches. Give both values other than 0 when you set up the run. After that, `sim.set_parameter` can change them, also to 0 and back. Heat is not conserved exactly at the edges of a refined region: in our 2D test with a rising warm blob, the total heat changed over 2000 steps by 0.14 % of the heat of the blob with a fixed patch and by 0.04 % with tiles, against 0.01 % on the unrefined grid. A temperature that does not drive the flow drifts as well, by 0.17 % and 0.22 % in the same test with a prescribed flow.

**What it cannot do yet:**

- Tiles can touch plain walls at rest, but blocks next to other boundaries (inlets, outlets, moving walls, walls with a temperature) stay coarse.
- Curved walls (`interpolated=True`) and bodies with `force=True` stay on the unrefined grid too, with the tiles at least 4 of its cells away. So the wake behind a cylinder is refined, but not its surface.
- For the forces on a body, put a fixed patch around the body and its near wake, without `sim.amr`. Because the tiles stay away from a body that measures its force, `sim.amr` does not make its forces more accurate. In our test, a cylinder at Re = 100 with 20 cells across the diameter, refining only the wake changed the rms lift by about 6 % in the wrong direction. With 40 cells across, `sim.amr` changed the drag by 0.4 % and the rms lift by 0.7 %.
- With regularised collision and `sigma` below 1, part of the shear stress is lost where the cells change size, as at the edge of a fixed patch. We measured it once per setting in a turbulent channel at Re_tau = 180, with 48 cells across the channel, the edge 7 cells from the wall and the finer cells in the middle of the channel. With `sigma=0.9`, about 6 % of the stress at the edge was missing, for tiles and for a fixed patch alike. With `sigma=1.0`, the difference was about 1 %, and both lost 0.14 % of the mass in 10 H/u_tau. The other losses are for fixed patches with the finer cells at the walls and in % of the wall friction, so they can't be compared directly with the 6 %. With 20 fine cells per half height (two runs per setting), `sigma=0.9` lost 1.4 % at Re_tau = 180 and 4.3 to 5.0 % at Re_tau = 2000. With 46 fine cells per half height, two runs at Re_tau = 180 lost 0.15 % and 0.03 %. With 40 and the edge 12 coarse cells from the wall, two runs at Re_tau = 2000 lost 0.32 % and 0.31 %. Each of these four has an uncertainty of about 0.1 %. So put the finer cells at the wall, and the edge well away from it. At Re_tau = 2000, a `sigma` close to 1 does not help: all four runs with 0.9999 blew up, two of them without refinement.
- TurboLBM refuses `sim.amr` together with fixed patches, more than one block of the domain, moving bodies, free slip, `RegularisedInlet`, `RegularisedOutlet`, sponge layers, the wall function, synthetic turbulence as a volume force (use `mode="velocity"`), the free surface, the phase field, particles, image outputs and the live window. It also refuses the storage types that end in `_sr`, `streaming="two_array"`, `wall_mode="implicit"` and `policy="strict"`. The WALE model with a temperature is refused with and without refinement.
