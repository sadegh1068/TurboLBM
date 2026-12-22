# Validation

Sixteen flows with published reference data, from the lid-driven cavity to turbulent channel flow and a dam break, and a test of grid refinement. The scripts, the results (CSV) and the reference values with their origin are in [benchmarks/validation](../benchmarks/validation).

How to read the tables: "Difference" is (TurboLBM - reference) / reference. A row without values is an rms difference along a curve, in per cent of the scale of that curve. Published values have errors of their own; where two sources disagree, the text says so. All results here come from the runs in `benchmarks/validation/results/`, made on an NVIDIA GeForce RTX 5050 and a Quadro RTX 4000.

| | Case | What it tests |
|---|---|---|
| 1 | [Lid-driven cavity, 2D](#1-lid-driven-cavity-2d) | TRT collision, half-way walls, moving wall |
| 2 | [Lid-driven cavity, cubic](#2-lid-driven-cavity-cubic) | the same in 3D (D3Q19) |
| 3 | [Backward-facing step](#3-backward-facing-step) | inflow, outflow, separation |
| 4 | [Cylinder in a channel](#4-cylinder-in-a-channel) | curved walls, drag and lift |
| 5 | [Free cylinder](#5-free-cylinder) | vortex shedding, far-field boundaries |
| 6 | [Oscillating cylinder](#6-oscillating-cylinder) | moving bodies |
| 7 | [Sphere](#7-sphere) | 3D curved walls, wake instability |
| 8 | [Dipole and wall](#8-dipole-and-wall) | thin boundary layers, vorticity production |
| 9 | [Natural convection](#9-natural-convection) | thermal model, side heating |
| 10 | [Rayleigh-Benard convection](#10-rayleigh-benard-convection) | thermal instability, turbulent heat transfer |
| 11 | [Taylor-Green vortex](#11-taylor-green-vortex) | cumulant collision, transition to turbulence |
| 12 | [Turbulent channel](#12-turbulent-channel) | cumulant collision, wall turbulence |
| 13 | [Rising bubble](#13-rising-bubble) | phase-field model, density ratio 10 and 1000 |
| 14 | [Rayleigh-Taylor instability](#14-rayleigh-taylor-instability) | phase-field model, growth of an interface instability |
| 15 | [Capillary wave](#15-capillary-wave) | phase-field model, surface tension |
| 16 | [Dam break](#16-dam-break) | free-surface model |
| 17 | [Grid refinement](#17-grid-refinement) | nested refined patches with a curved wall inside |

## 1. Lid-driven cavity, 2D

![Speed and streamlines, velocity on the centre lines](images/validation/cavity2d.png)

Square cavity, D2Q9 with TRT collision, half-way bounce-back walls, 512 x 512 cells. The run ends when the velocity no longer changes. At Re = 1000 and above, the data of Botella and Peyret (spectral) and of Erturk et al. (601 x 601 grid) are more accurate than the classical ones of Ghia et al., whose velocity extrema at Re = 1000 are 1.5 to 2.2 % smaller. At Re = 3200 only the Ghia data are available; the largest offset from them, 0.05 U, is in the thin layer at the right wall.

<!-- table: Lid-driven cavity 2D -->
<!-- end -->

## 2. Lid-driven cavity, cubic

![Velocity in the mid-plane and on the centre lines](images/validation/cavity3d.png)

Cubic cavity at Re = 1000, D3Q19 with TRT collision, 160^3 cells. The reference is a Chebyshev collocation solution.

<!-- table: Lid-driven cavity 3D -->
<!-- end -->

## 3. Backward-facing step

![Streamlines at three Reynolds numbers, separation and reattachment lengths](images/validation/step.png)

Laminar flow over a step with expansion ratio 2, Re = 100 to 800 based on the mean inlet velocity and twice the inlet height, D2Q9 with TRT collision. X1 is the reattachment on the lower wall; X2 and X3 are the separation and reattachment on the upper wall. The experiment of Armaly et al. becomes three-dimensional above Re = 400, so the 2D computation of Erturk is the reference there. Its channel is also slightly different (expansion ratio 1.94). The images are stretched 1.35 times in height.

<!-- table: Backward-facing step -->
<!-- end -->

## 4. Cylinder in a channel

![Vorticity, lift and drag of the vortex street](images/validation/cylinder_channel.png)

The benchmark of Schäfer and Turek: a cylinder slightly off the centre of a channel, steady at Re = 20 (2D-1) and with a vortex street at Re = 100 (2D-2). D2Q9 with TRT collision and interpolated bounce-back on the cylinder, 20, 40 and 80 cells per diameter. The velocity is lowered in proportion to the cell size, so that the compressibility error falls together with the grid error. The table shows the finest grid.

All values of case 2D-2 lie inside the reference intervals. In case 2D-1 the drag converges at second order, to 0.1 % on the finest grid. The lift does not: it is within 0.4 % at 40 cells and 5 % too low at 80. It is 500 times smaller than the drag, and at half the velocity it was 13 % too low, which points to the rounding of 32-bit numbers.

<!-- table: Cylinder in a channel -->
<!-- end -->

## 5. Free cylinder

![Vortex street at Re = 100, Strouhal number, drag and lift](images/validation/cylinder_free.png)

Cylinder in a uniform stream, 40 cells per diameter, box of 60 x 50 diameters, D2Q9 with TRT collision and interpolated bounce-back. The Strouhal numbers are compared with the experiment of Williamson (parallel shedding), drag and lift with the computation of Park et al. Their rms lift is the published amplitude divided by the square root of 2. The drag is 1.4 to 2.8 % above theirs at every Reynolds number.

<!-- table: Free cylinder -->
<!-- end -->

## 6. Oscillating cylinder

![Vorticity, in-line force and velocity profiles](images/validation/cylinder_oscillating.png)

A cylinder moves back and forth in fluid at rest, Re = 100 and Keulegan-Carpenter number 5, 80 cells per diameter, closed box of 40 x 30 diameters. The wall cells move with the body. The coefficients come from a fit of the Morison equation to the force. The velocity profiles are compared with laser-Doppler measurements; the paper's own computation differs from them by about as much as TurboLBM does, 7.6 % of the peak velocity in u and 5.5 % in v. The drag coefficient is 4.7 % below the published one, although the force curves lie on top of each other.

<!-- table: Oscillating cylinder -->
<!-- end -->

## 7. Sphere

![Drag, wake length and side force](images/validation/sphere_drag.png)

Sphere in a uniform stream, D3Q19 with TRT collision and interpolated bounce-back, box of 14 x 10 x 10 diameters. 24 cells per diameter up to Re = 200 and 32 at Re = 300, where the wake sheds hairpin vortices. The reference values below Re = 300 were read from a plot with an error of 0.02 in the drag coefficient, which is 1 to 2.5 % of its value.

<!-- table: Sphere -->
<!-- end -->

## 8. Dipole and wall

![Vorticity during the collision, energy and enstrophy](images/validation/dipole_wall.png)

A pair of vortices of opposite sign runs into a no-slip wall and tears vorticity off its boundary layer. 2048 x 2048 cells, D2Q9 with TRT collision. The table compares the peaks of the enstrophy and their times with the spectral results of Clercx and Bruneau. At Re = 5000 their two methods differ by up to 9 % after the collision.

The enstrophy appears twice. Omega1 and Omega2 are sums of the squared vorticity, computed by finite differences of the velocity. The energy decay gives the same quantity without differences in space, since dE/dt = -2 Omega / Re between no-slip walls. The two agree to 1 % up to Re = 2500. At Re = 5000 the boundary layer is so thin that the sum over the cells misses 4 % of the first peak, while the value from the energy decay is within 0.2 % of the reference.

<!-- table: Dipole-wall collision -->
<!-- end -->

## 9. Natural convection

![Temperature and streamlines, Nusselt number](images/validation/natural_convection.png)

Air (Pr = 0.71) in a square cavity with a hot and a cold side wall, Ra = 10^3 to 10^8. D2Q9 for the flow and D2Q5 for the temperature, 256 x 256 cells up to Ra = 10^6 and 512 x 512 above. The two sources differ at Ra = 10^6 (Nu = 8.800 and 8.825); the later one, by Le Quéré, is the more accurate.

The peak horizontal velocity at Ra = 10^8 is not a converged result. It depends on the number of time steps per unit of time, not on the grid: 343, 323, 308 and 289 with 1700, 2600, 4300 and 8500 steps (512 cells), 309 and 274 with 5100 and 17000 steps (1024 cells). The published value is 321.9. Smaller time steps make it worse, which points to the rounding of 32-bit numbers in the nearly motionless core. The Nusselt number and the peak vertical velocity change by less than 1 % between these runs. The table shows the run with 8500 steps, the same velocity scale as at the lower Rayleigh numbers.

<!-- table: Natural convection -->
<!-- end -->

## 10. Rayleigh-Benard convection

![Temperature, Nusselt number](images/validation/rayleigh_benard.png)

Fluid heated from below between two no-slip plates, periodic to the sides, two-dimensional. The growth rate of a weak roll is compared with linear theory, and its change of sign gives the critical Rayleigh number. The steady rolls are compared with Clever and Busse, and the turbulent runs with the fixed-temperature simulations of Johnston and Doering (Pr = 1, width 2), whose Nusselt numbers were read from a plot.

The Nusselt number of the rolls falls behind the reference at high Rayleigh numbers, by 2 % at Ra = 50000. It is 4.17 with 64 cells and 4.16 with 128 cells between the plates, so the grid does not explain the difference.

The weak roll starts at 1 % of the temperature difference. With 0.1 % and 128 cells the change per step is smaller than the rounding of 32-bit numbers near the critical point, and the roll neither grows nor decays.

<!-- table: Rayleigh-Benard -->
<!-- end -->

## 11. Taylor-Green vortex

![Kinetic energy, dissipation rate, enstrophy](images/validation/taylor_green3d.png)

A smooth vortex at Re = 1600 breaks down into turbulence and decays. D3Q27 with cumulant collision, no turbulence model, 128^3, 256^3 and 384^3 cells. The dissipation rate is the measured decay of the kinetic energy. The enstrophy needs the smallest scales and therefore converges more slowly than the dissipation.

The reference is the file `spectral_Re1600_512.gdiag`, a 512^3 pseudo-spectral computation that is passed on as data of the International Workshop on High-Order CFD Methods (case C3.5). We found no workshop document that names its authors. Van Rees et al. (2011) describe a computation with the same method and resolution.

<!-- table: Taylor-Green vortex 3D -->
<!-- end -->

## 12. Turbulent channel

![Mean velocity, fluctuations, shear stress](images/validation/channel180.png)

Direct numerical simulation of the flow between two plates at a friction Reynolds number of 178, D3Q27 with cumulant collision, 180 cells between the walls, no turbulence model. The box is 6.28 x 2 x 3.14 half-heights; the reference used a box twice as long and a third wider. The statistics cover 14 h / u_tau after a start-up of 8.

The mean velocity is up to 3 % too high in the outer layer and the peak of the streamwise fluctuation 7 % too high. The other fluctuations and the shear stress lie within 3 %. We did not test whether the shorter box, the grid or the collision operator causes this.

<!-- table: Turbulent channel -->
<!-- end -->

## 13. Rising bubble

![Bubble shapes, rise velocity and circularity](images/validation/rising_bubble.png)

The two test cases of Hysing et al.: density and viscosity ratio 10 (case 1), density ratio 1000 and viscosity ratio 100 (case 2). Phase-field model, D2Q9, 512 cells per channel width. In case 2 the three reference codes no longer agree with each other after t = 1.75, when thin filaments form; the table compares with their mean.

Case 2 is not yet independent of the grid. The rise velocity falls below all three codes from t = 1.5 on, and at t = 3 it is 7 to 11 % lower; it was 0.176, 0.184 and 0.192 with 128, 256 and 512 cells per width. A run with 1024 cells stops in the first steps, because the velocity jumps in single gas cells next to the interface. The cause is open. The shape agrees better: the circularity stays within the spread of the codes.

Gravity is raised smoothly at the start to avoid sound waves. The curves therefore begin shortly after zero, and time zero is the mean of the ramp. It is not adjusted to the references.

<!-- table: Rising bubble -->
<!-- end -->

## 14. Rayleigh-Taylor instability

![Density field, position of the bubble and spike fronts](images/validation/rayleigh_taylor.png)

Heavy fluid above light fluid with density ratio 3, no surface tension, phase-field model, 512 x 2048 cells. Two runs have equal kinematic viscosities (He et al.: Re = 256 and 2048) and one has equal dynamic viscosities (Guermond and Quartapelle: Re = 1000, the same flow as Re = 3000 of Ding et al.). The reference positions were read from plots, with an error of about 1 % of the width.

Only the front positions are validated here. Without surface tension the thin filaments break into droplets a few cells wide, and the grid sets their size. Gravity is raised smoothly at the start as in the rising bubble.

<!-- table: Rayleigh-Taylor -->
<!-- end -->

## 15. Capillary wave

![Wave amplitude at three density ratios, grid refinement](images/validation/capillary_wave.png)

A small wave on the interface between two fluids of equal kinematic viscosity oscillates under surface tension and decays. Phase-field model, density ratios 1, 10 and 1000, 128 to 512 cells per wavelength. The reference is the exact solution of the initial-value problem for infinite depth.

The difference falls with the grid at density ratios 10 and 1000. With equal densities it stops at 1.2 % of the initial amplitude, because the wave is still 0.6 % slower than the exact one on the finest grid. We have not found the cause.

<!-- table: Capillary wave -->
<!-- end -->

## 16. Dam break

![Collapse of the column, front position and column height](images/validation/dam_break.png)

A water column collapses on a dry floor. Free-surface model, D3Q19, 160 cells per column width, thin slab with periodic sides, Smagorinsky viscosity (constant 0.17), surface tension of water. As in the paper, the time axis is shifted so that the curves agree at Z = 1.44. The column height is averaged between 0.05 and 0.15 column widths from the wall, outside the film that the no-slip wall holds back. With a Smagorinsky constant of 0.1 the taller column became unstable.

Two deviations are visible. The water near the back wall drains too slowly at late times, so the column is up to 19 % too high at the last measured points. The surface also develops small steps after about two time units, which are numerical.

<!-- table: Dam break -->
<!-- end -->

## 17. Grid refinement

![Vorticity with the grid of three levels, lift and drag on three grids, cell updates](images/validation/cylinder_refined.png)

The vortex street of case 5 at Re = 100 on three grids: a uniform coarse grid with 10 cells per diameter, the same grid with two nested 2:1 patches (20 and 40 cells per diameter, the cylinder inside the inner one), and a uniform grid with 40 cells per diameter. D2Q9 with regularised collision and interpolated bounce-back, box of 60 x 50 diameters. The free stream is prescribed on all four sides, because velocity inlets and pressure outlets cannot be combined with refinement yet.

The refined grid needs 33 times fewer cell updates than the uniform fine grid. It took 62 s on the RTX 5050 instead of 516 s, a factor of 8, because the small patches run at a quarter of the speed per cell. The uniform coarse grid took 6 s.

The patches remove most of the error of the coarse grid: 2.4 to 0.6 % in the drag, 22 to 4 % in the lift and 3.9 to 0.3 % in the Strouhal number. The rest of the lift error does not come from the size of the inner patch. With an inner patch that ends 10 instead of 5 diameters behind the cylinder and is 6 instead of 4 diameters wide, the lift changes by only 0.7 %.

<!-- table: Grid refinement -->
<!-- end -->

