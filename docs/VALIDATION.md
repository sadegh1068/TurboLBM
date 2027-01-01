# Validation

Seventeen cases compared with published data, from the lid-driven cavity to turbulent channel flow, a dam break and a refined grid. Section 18 tests adaptive refinement against uniform grids, without published data. The scripts, the results (CSV) and the reference values with their origin are in [benchmarks/validation](../benchmarks/validation). Films of the 17 cases: [part 1](https://youtu.be/QN8CTC6sUbI) (cavities, wakes, grid refinement) and [part 2](https://youtu.be/f_yHiQeHwTc) (convection, turbulence, two-phase flows).

How to read the tables: "Difference" is (TurboLBM - reference) / reference. A row without values is an rms difference along a curve, in per cent of the scale of that curve. Published values have errors of their own; where two sources disagree, the text says so. All results here come from the runs in `benchmarks/validation/results/`, made on an NVIDIA GeForce RTX 5050 and a Quadro RTX 4000.

**Check a case yourself.** One command runs a small version of a case, compares it with the published data, draws the comparison and says PASS or FAIL. PASS means that no difference from the reference has moved by more than a small tolerance since the stored run; it does not mean that the small run agrees with the paper as well as the results below.

```powershell
py -3.13 -m pip install matplotlib scipy
py -3.13 benchmarks/validation/validate.py              # list of the cases with their run times
py -3.13 benchmarks/validation/validate.py cavity2d     # table, plot, PASS or FAIL
py -3.13 benchmarks/validation/validate.py all
```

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
| 18 | [Adaptive refinement](#18-adaptive-refinement) | tiles that follow thin shear layers |

## 1. Lid-driven cavity, 2D

<img src="images/validation/cavity2d.webp" width="400" alt="Animation: the flow in the cavity starts from rest at Re = 5000">

*Speed (dark: slow, light: fast) and streamlines at Re = 5000, started from rest. The lid at the top moves.*

![Speed and streamlines, velocity on the centre lines](images/validation/cavity2d.png)

Square cavity, D2Q9 with TRT collision, half-way bounce-back walls, 512 x 512 cells. The run ends when the velocity no longer changes. At Re = 1000 and above, the data of Botella and Peyret (spectral) and of Erturk et al. (601 x 601 grid) are more accurate than the classical ones of Ghia et al., whose velocity extrema at Re = 1000 are 1.5 to 2.2 % smaller. At Re = 3200 only the Ghia data are available; the largest offset from them, 0.05 U, is in the thin layer at the right wall.

<!-- table: Lid-driven cavity 2D -->
| Quantity | TurboLBM | Reference | Difference | Source |
|---|---|---|---|---|
| Re 100: rms of u(y) | | | 0.27 % | Ghia et al. 1982 |
| Re 100: rms of v(x) | | | 0.49 % | Ghia et al. 1982 |
| Re 400: rms of u(y) | | | 0.16 % | Ghia et al. 1982 |
| Re 400: rms of v(x) | | | 0.29 % | Ghia et al. 1982 |
| Re 1000: rms of u(y) | | | 0.38 % | Ghia et al. 1982 |
| Re 1000: rms of v(x) | | | 0.95 % | Ghia et al. 1982 |
| Re 1000: rms of u(y) | | | 0.05 % | Erturk et al. 2005 |
| Re 1000: rms of v(x) | | | 0.04 % | Erturk et al. 2005 |
| Re 1000: u_min_on_x_0.5 | -0.3884 | -0.3886 | -0.05 % | Botella and Peyret 1998 |
| Re 1000: v_max_on_y_0.5 | 0.3768 | 0.3769 | -0.04 % | Botella and Peyret 1998 |
| Re 1000: v_min_on_y_0.5 | -0.5267 | -0.5271 | -0.08 % | Botella and Peyret 1998 |
| Re 3200: rms of u(y) | | | 1.47 % | Ghia et al. 1982 |
| Re 3200: rms of v(x) | | | 2.04 % | Ghia et al. 1982 |
| Re 5000: rms of u(y) | | | 1.09 % | Ghia et al. 1982 |
| Re 5000: rms of v(x) | | | 1.26 % | Ghia et al. 1982 |
| Re 5000: rms of u(y) | | | 0.29 % | Erturk et al. 2005 |
| Re 5000: rms of v(x) | | | 0.27 % | Erturk et al. 2005 |
| Re 7500: rms of u(y) | | | 1.31 % | Ghia et al. 1982 |
| Re 7500: rms of v(x) | | | 1.45 % | Ghia et al. 1982 |
| Re 7500: rms of u(y) | | | 0.45 % | Erturk et al. 2005 |
| Re 7500: rms of v(x) | | | 0.42 % | Erturk et al. 2005 |
<!-- end -->

## 2. Lid-driven cavity, cubic

<img src="images/validation/cavity3d.webp" width="400" alt="Animation: tracer particles in the cubic cavity">

*Tracer particles in the steady flow at Re = 1000. Orange: the moving lid.*

![Velocity in the mid-plane and on the centre lines](images/validation/cavity3d.png)

Cubic cavity at Re = 1000, D3Q19 with TRT collision, 160^3 cells. The reference is a Chebyshev collocation solution.

<!-- table: Lid-driven cavity 3D -->
| Quantity | TurboLBM | Reference | Difference | Source |
|---|---|---|---|---|
| Re 1000: u_min | -0.2786 | -0.2804 | -0.63 % | Albensoeder and Kuhlmann 2005 |
| Re 1000: v_max | 0.2453 | 0.2467 | -0.54 % | Albensoeder and Kuhlmann 2005 |
| Re 1000: v_min | -0.433 | -0.435 | -0.47 % | Albensoeder and Kuhlmann 2005 |
| Re 1000: rms of u on the vertical centre line | | | 0.08 % | Albensoeder and Kuhlmann 2005 |
| Re 1000: rms of v on the horizontal centre line | | | 0.21 % | Albensoeder and Kuhlmann 2005 |
<!-- end -->

## 3. Backward-facing step

<img src="images/validation/step.webp" width="720" alt="Animation: tracer particles behind the step at Re = 100, 400 and 800">

*Speed (dark: slow, light: fast) and tracer particles, flow from left to right. Triangles: X1 (blue), X2 (orange) and X3 (green) of the table below.*

![Streamlines at three Reynolds numbers, separation and reattachment lengths](images/validation/step.png)

Laminar flow over a step with expansion ratio 2, Re = 100 to 800 based on the mean inlet velocity and twice the inlet height, D2Q9 with TRT collision. X1 is the reattachment on the lower wall; X2 and X3 are the separation and reattachment on the upper wall. The experiment of Armaly et al. becomes three-dimensional above Re = 400, so the 2D computation of Erturk is the reference there. Its channel is also slightly different (expansion ratio 1.94). The images are stretched 1.35 times in height.

<!-- table: Backward-facing step -->
| Quantity | TurboLBM | Reference | Difference | Source |
|---|---|---|---|---|
| Re 100: X1/h | 2.893 | 2.922 | -0.98 % | Erturk 2008 |
| Re 200: X1/h | 4.952 | 4.982 | -0.61 % | Erturk 2008 |
| Re 300: X1/h | 6.73 | 6.751 | -0.31 % | Erturk 2008 |
| Re 400: X1/h | 8.23 | 8.237 | -0.09 % | Erturk 2008 |
| Re 400: X2/h | 7.694 | 7.731 | -0.48 % | Erturk 2008 |
| Re 400: X3/h | 9.999 | 10.04 | -0.38 % | Erturk 2008 |
| Re 500: X1/h | 9.427 | 9.42 | +0.08 % | Erturk 2008 |
| Re 500: X2/h | 7.979 | 8.013 | -0.43 % | Erturk 2008 |
| Re 500: X3/h | 13.16 | 13.17 | -0.07 % | Erturk 2008 |
| Re 600: X1/h | 10.37 | 10.35 | +0.21 % | Erturk 2008 |
| Re 600: X2/h | 8.457 | 8.486 | -0.34 % | Erturk 2008 |
| Re 600: X3/h | 15.86 | 15.83 | +0.19 % | Erturk 2008 |
| Re 700: X1/h | 11.17 | 11.13 | +0.33 % | Erturk 2008 |
| Re 700: X2/h | 8.959 | 8.977 | -0.21 % | Erturk 2008 |
| Re 700: X3/h | 18.34 | 18.26 | +0.42 % | Erturk 2008 |
| Re 800: X1/h | 11.89 | 11.83 | +0.46 % | Erturk 2008 |
| Re 800: X2/h | 9.472 | 9.476 | -0.04 % | Erturk 2008 |
| Re 800: X3/h | 20.69 | 20.55 | +0.67 % | Erturk 2008 |
<!-- end -->

## 4. Cylinder in a channel

<img src="images/validation/cylinder_channel.webp" width="720" alt="Animation: vorticity of the vortex street in the channel">

*Vorticity in case 2D-2, flow from left to right. Blue and orange: opposite directions of rotation.*

![Vorticity, lift and drag of the vortex street](images/validation/cylinder_channel.png)

The benchmark of Schäfer and Turek: a cylinder slightly off the centre of a channel, steady at Re = 20 (2D-1) and with a vortex street at Re = 100 (2D-2). D2Q9 with TRT collision and interpolated bounce-back on the cylinder, 20, 40 and 80 cells per diameter. The velocity is lowered in proportion to the cell size, so that the compressibility error falls together with the grid error. The table shows the finest grid.

All values of case 2D-2 lie inside the reference intervals. In case 2D-1 the drag converges at second order, to 0.1 % on the finest grid. The lift does not: it is within 0.4 % at 40 cells and 5 % too low at 80. It is 500 times smaller than the drag, and at half the velocity it was 13 % too low, which points to the rounding of 32-bit numbers.

<!-- table: Cylinder in a channel -->
| Quantity | TurboLBM | Reference | Difference | Source |
|---|---|---|---|---|
| 2D-1: cD | 5.585 | 5.58 | +0.09 % | Schaefer and Turek 1996; Nabh 1998 |
| 2D-1: cL | 0.01008 | 0.01062 | -5.08 % | Schaefer and Turek 1996; Nabh 1998 |
| 2D-1: dP | 2.937 | 2.938 | -0.05 % | Schaefer and Turek 1996; Nabh 1998 |
| 2D-2: cD_max | 3.238 | 3.23 | +0.24 % | Schaefer and Turek 1996 (interval 3.22 to 3.24) |
| 2D-2: cL_max | 0.9909 | 1 | -0.91 % | Schaefer and Turek 1996 (interval 0.99 to 1.01) |
| 2D-2: St | 0.3017 | 0.3 | +0.58 % | Schaefer and Turek 1996 (interval 0.295 to 0.305) |
| 2D-2: dP | 2.479 | 2.48 | -0.03 % | Schaefer and Turek 1996 (interval 2.46 to 2.5) |
<!-- end -->

## 5. Free cylinder

<img src="images/validation/cylinder_free.webp" width="720" alt="Animation: vorticity of the vortex street at Re = 100">

*Vorticity at Re = 100, flow from left to right. Blue and orange: opposite directions of rotation.*

![Vortex street at Re = 100, Strouhal number, drag and lift](images/validation/cylinder_free.png)

Cylinder in a uniform stream, 40 cells per diameter, box of 60 x 50 diameters, D2Q9 with TRT collision and interpolated bounce-back. The Strouhal numbers are compared with the experiment of Williamson (parallel shedding), drag and lift with the computation of Park et al. Their rms lift is the published amplitude divided by the square root of 2. The drag is 1.4 to 2.8 % above theirs at every Reynolds number.

<!-- table: Free cylinder -->
| Quantity | TurboLBM | Reference | Difference | Source |
|---|---|---|---|---|
| Re 20: cD | 2.066 | 2.01 | +2.77 % | Park et al. 1998 |
| Re 40: cD | 1.541 | 1.51 | +2.06 % | Park et al. 1998 |
| Re 60: cD | 1.417 | 1.39 | +1.95 % | Park et al. 1998 |
| Re 60: cL rms | 0.09474 | 0.095 | -0.27 % | Park et al. 1998 |
| Re 60: St | 0.1373 | 0.1356 | +1.25 % | Williamson 1989 (experiment) |
| Re 80: cD | 1.374 | 1.35 | +1.77 % | Park et al. 1998 |
| Re 80: cL rms | 0.1713 | 0.1734 | -1.23 % | Park et al. 1998 |
| Re 80: St | 0.1542 | 0.1521 | +1.39 % | Williamson 1989 (experiment) |
| Re 100: cD | 1.351 | 1.33 | +1.58 % | Park et al. 1998 |
| Re 100: cL rms | 0.2332 | 0.2348 | -0.68 % | Park et al. 1998 |
| Re 100: St | 0.1661 | 0.164 | +1.23 % | Williamson 1989 (experiment) |
| Re 140: cD | 1.339 | 1.32 | +1.44 % | Park et al. 1998 |
| Re 140: cL rms | 0.3444 | 0.341 | +1.00 % | Park et al. 1998 |
| Re 140: St | 0.1821 | 0.1807 | +0.77 % | Williamson 1989 (experiment) |
| Re 180: St | 0.1929 | 0.1906 | +1.19 % | Williamson 1989 (experiment) |
<!-- end -->

## 6. Oscillating cylinder

<img src="images/validation/cylinder_oscillating.webp" width="420" alt="Animation: vorticity around the oscillating cylinder">

*Vorticity around the moving cylinder. Blue and orange: opposite directions of rotation. Dashed lines: three of the four positions at which the velocity profiles are compared.*

![Vorticity, in-line force and velocity profiles](images/validation/cylinder_oscillating.png)

A cylinder moves back and forth in fluid at rest, Re = 100 and Keulegan-Carpenter number 5, 80 cells per diameter, closed box of 40 x 30 diameters. The wall cells move with the body. The coefficients come from a fit of the Morison equation to the force. The velocity profiles are compared with laser-Doppler measurements; the paper's own computation differs from them by about as much as TurboLBM does, 7.6 % of the peak velocity in u and 5.5 % in v. The drag coefficient is 4.7 % below the published one, although the force curves lie on top of each other.

<!-- table: Oscillating cylinder -->
| Quantity | TurboLBM | Reference | Difference | Source |
|---|---|---|---|---|
| drag coefficient cd | 1.992 | 2.09 | -4.67 % | Duetsch et al. 1998 |
| added-mass coefficient ci | 1.467 | 1.45 | +1.17 % | Duetsch et al. 1998 |
| rms of u in 12 profiles | | | 7.77 % | Duetsch et al. 1998 (experiment) |
| rms of u in 12 profiles, computation of the paper | | | 7.64 % | Duetsch et al. 1998 (experiment) |
| rms of v in 12 profiles | | | 5.65 % | Duetsch et al. 1998 (experiment) |
| rms of v in 12 profiles, computation of the paper | | | 5.50 % | Duetsch et al. 1998 (experiment) |
<!-- end -->

## 7. Sphere

<img src="images/validation/sphere_drag.webp" width="720" alt="Animation: vortices behind the sphere at Re = 300, coloured by the streamwise vorticity">

*Vortices behind the sphere at Re = 300, drawn as a surface of constant Q. Blue and orange: opposite rotation about the flow direction.*

![Drag, wake length and side force](images/validation/sphere_drag.png)

Sphere in a uniform stream, D3Q19 with TRT collision and interpolated bounce-back, box of 14 x 10 x 10 diameters. 24 cells per diameter up to Re = 200 and 32 at Re = 300, where the wake sheds hairpin vortices. The reference values below Re = 300 were read from a plot with an error of 0.02 in the drag coefficient, which is 1 to 2.5 % of its value.

Up to Re = 200 the drag is 1.5 to 2.5 % too high. At Re = 300 it is 7 % too high and the Strouhal number 6 % too low, while the mean side force agrees within 2 %. That run stores the populations as 16-bit numbers to fit on the GPU. The storage is not the main cause: a repeat with the other 16-bit format (`f16s_sr`) gave a drag of 0.697 (+6 %) and a Strouhal number of 0.131 (-4 %). We have not separated the effects of the grid and the box.

<!-- table: Sphere -->
| Quantity | TurboLBM | Reference | Difference | Source |
|---|---|---|---|---|
| Re 50: cD | 1.611 | 1.582 | +1.81 % | Johnson and Patel 1999 |
| Re 50: bubble_length_over_D | 0.4076 | 0.412 | -1.06 % | Johnson and Patel 1999 |
| Re 100: cD | 1.117 | 1.101 | +1.48 % | Johnson and Patel 1999 |
| Re 100: bubble_length_over_D | 0.8829 | 0.886 | -0.35 % | Johnson and Patel 1999 |
| Re 150: cD | 0.9213 | 0.907 | +1.57 % | Johnson and Patel 1999 |
| Re 150: bubble_length_over_D | 1.222 | 1.215 | +0.54 % | Johnson and Patel 1999 |
| Re 200: cD | 0.8124 | 0.793 | +2.45 % | Johnson and Patel 1999 |
| Re 200: bubble_length_over_D | 1.477 | 1.46 | +1.14 % | Johnson and Patel 1999 |
| Re 300: cD | 0.7033 | 0.656 | +7.21 % | Johnson and Patel 1999 |
| Re 300: St | 0.1292 | 0.137 | -5.68 % | Johnson and Patel 1999 |
| Re 300: mean_lift | 0.0681 | 0.069 | -1.31 % | Johnson and Patel 1999 |
<!-- end -->

## 8. Dipole and wall

<img src="images/validation/dipole_wall.webp" width="400" alt="Animation: vorticity of the dipole at the wall, Re = 5000">

*Vorticity at Re = 5000, the wall is on the right. Blue and orange: opposite directions of rotation.*

![Vorticity during the collision, energy and enstrophy](images/validation/dipole_wall.png)

A pair of vortices of opposite sign runs into a no-slip wall and tears vorticity off its boundary layer. 2048 x 2048 cells, D2Q9 with TRT collision. The table compares the peaks of the enstrophy and their times with the spectral results of Clercx and Bruneau. At Re = 5000 their two methods differ by up to 9 % after the collision.

The enstrophy appears twice. Omega1 and Omega2 are sums of the squared vorticity, computed by finite differences of the velocity. The energy decay gives the same quantity without differences in space, since dE/dt = -2 Omega / Re between no-slip walls. The two agree to 1 % up to Re = 2500. At Re = 5000 the boundary layer is so thin that the sum over the cells misses 4 % of the first peak, while the value from the energy decay is within 0.2 % of the reference.

<!-- table: Dipole-wall collision -->
| Quantity | TurboLBM | Reference | Difference | Source |
|---|---|---|---|---|
| Re 625: Omega1 | 934.6 | 933.6 | +0.10 % | Clercx and Bruneau 2006 |
| Re 625: t1 | 0.37 | 0.3711 | -0.30 % | Clercx and Bruneau 2006 |
| Re 625: Omega2 | 306.3 | 305.2 | +0.35 % | Clercx and Bruneau 2006 |
| Re 625: t2 | 0.645 | 0.6479 | -0.45 % | Clercx and Bruneau 2006 |
| Re 625: Omega1 from the energy decay, -Re/2 dE/dt | 933.3 | 933.6 | -0.03 % | Clercx and Bruneau 2006 |
| Re 625: E(0.5) | 1.013 | 1.013 | -0.01 % | Clercx and Bruneau 2006 |
| Re 625: E where it differs most | 0.7668 | 0.7673 | -0.07 % | Clercx and Bruneau 2006 |
| Re 1250: Omega1 | 1892 | 1899 | -0.37 % | Clercx and Bruneau 2006 |
| Re 1250: t1 | 0.34 | 0.3414 | -0.41 % | Clercx and Bruneau 2006 |
| Re 1250: Omega2 | 727.1 | 725.3 | +0.25 % | Clercx and Bruneau 2006 |
| Re 1250: t2 | 0.615 | 0.6162 | -0.19 % | Clercx and Bruneau 2006 |
| Re 1250: Omega1 from the energy decay, -Re/2 dE/dt | 1893 | 1899 | -0.30 % | Clercx and Bruneau 2006 |
| Re 1250: E(0.5) | 1.313 | 1.313 | +0.00 % | Clercx and Bruneau 2006 |
| Re 1250: E where it differs most | 1.721 | 1.721 | +0.03 % | Clercx and Bruneau 2006 |
| Re 2500: Omega1 | 3267 | 3313 | -1.40 % | Clercx and Bruneau 2006 |
| Re 2500: t1 | 0.33 | 0.3279 | +0.64 % | Clercx and Bruneau 2006 |
| Re 2500: Omega2 | 1410 | 1418 | -0.53 % | Clercx and Bruneau 2006 |
| Re 2500: t2 | 0.61 | 0.6089 | +0.18 % | Clercx and Bruneau 2006 |
| Re 2500: Omega1 from the energy decay, -Re/2 dE/dt | 3293 | 3313 | -0.59 % | Clercx and Bruneau 2006 |
| Re 2500: E(0.5) | 1.542 | 1.542 | -0.00 % | Clercx and Bruneau 2006 |
| Re 2500: E where it differs most | 1.851 | 1.851 | +0.03 % | Clercx and Bruneau 2006 |
| Re 5000: Omega1 | 5294 | 5536 | -4.38 % | Clercx and Bruneau 2006 |
| Re 5000: t1 | 0.325 | 0.3234 | +0.50 % | Clercx and Bruneau 2006 |
| Re 5000: Omega2 | 3621 | 3733 | -3.01 % | Clercx and Bruneau 2006 |
| Re 5000: t2 | 0.605 | 0.6035 | +0.25 % | Clercx and Bruneau 2006 |
| Re 5000: Omega1 from the energy decay, -Re/2 dE/dt | 5547 | 5536 | +0.21 % | Clercx and Bruneau 2006 |
| Re 5000: E(0.5) | 1.692 | 1.692 | -0.04 % | Clercx and Bruneau 2006 |
| Re 5000: E where it differs most | 1.494 | 1.498 | -0.28 % | Clercx and Bruneau 2006 |
<!-- end -->

## 9. Natural convection

<img src="images/validation/natural_convection.webp" width="400" alt="Animation: temperature in the heated cavity at Ra = 10^8">

*Temperature at Ra = 10^8. Yellow: hot, dark blue: cold. The film runs faster after the first 27 free-fall times.*

![Temperature and streamlines, Nusselt number](images/validation/natural_convection.png)

Air (Pr = 0.71) in a square cavity with a hot and a cold side wall, Ra = 10^3 to 10^8. D2Q9 for the flow and D2Q5 for the temperature, 256 x 256 cells up to Ra = 10^6 and 512 x 512 above. The two sources differ at Ra = 10^6 (Nu = 8.800 and 8.825); the later one, by Le Quéré, is the more accurate.

The peak horizontal velocity at Ra = 10^8 is not a converged result. It depends on the number of time steps per unit of time, not on the grid: 343, 323, 308 and 289 with 1700, 2600, 4300 and 8500 steps (512 cells), 309 and 274 with 5100 and 17000 steps (1024 cells). The published value is 321.9. Smaller time steps make it worse, which points to the rounding of 32-bit numbers in the nearly motionless core. The Nusselt number and the peak vertical velocity change by less than 1 % between these runs. The table shows the run with 8500 steps, the same velocity scale as at the lower Rayleigh numbers.

<!-- table: Natural convection -->
| Quantity | TurboLBM | Reference | Difference | Source |
|---|---|---|---|---|
| Ra 1e+03: Nu_mean | 1.117 | 1.118 | -0.09 % | de Vahl Davis 1983 |
| Ra 1e+03: u_max | 3.651 | 3.649 | +0.04 % | de Vahl Davis 1983 |
| Ra 1e+03: v_max | 3.698 | 3.697 | +0.04 % | de Vahl Davis 1983 |
| Ra 1e+04: Nu_mean | 2.244 | 2.243 | +0.07 % | de Vahl Davis 1983 |
| Ra 1e+04: u_max | 16.18 | 16.18 | +0.01 % | de Vahl Davis 1983 |
| Ra 1e+04: v_max | 19.63 | 19.62 | +0.06 % | de Vahl Davis 1983 |
| Ra 1e+05: Nu_mean | 4.523 | 4.519 | +0.09 % | de Vahl Davis 1983 |
| Ra 1e+05: u_max | 34.71 | 34.73 | -0.06 % | de Vahl Davis 1983 |
| Ra 1e+05: v_max | 68.65 | 68.59 | +0.09 % | de Vahl Davis 1983 |
| Ra 1e+06: Nu_mean | 8.839 | 8.825 | +0.15 % | Le Quere 1991 |
| Ra 1e+06: u_max | 64.72 | 64.83 | -0.17 % | Le Quere 1991 |
| Ra 1e+06: v_max | 220.7 | 220.6 | +0.04 % | Le Quere 1991 |
| Ra 1e+07: Nu_mean | 16.58 | 16.52 | +0.33 % | Le Quere 1991 |
| Ra 1e+07: u_max | 146.4 | 148.6 | -1.47 % | Le Quere 1991 |
| Ra 1e+07: v_max | 699.7 | 699.2 | +0.08 % | Le Quere 1991 |
| Ra 1e+08: Nu_mean | 30.47 | 30.23 | +0.83 % | Le Quere 1991 |
| Ra 1e+08: u_max | 289.4 | 321.9 | -10.10 % | Le Quere 1991 |
| Ra 1e+08: v_max | 2225 | 2222 | +0.14 % | Le Quere 1991 |
<!-- end -->

## 10. Rayleigh-Benard convection

<img src="images/validation/rayleigh_benard.webp" width="600" alt="Animation: temperature of turbulent convection at Ra = 10^8">

*Temperature of the turbulent flow at Ra = 10^8. Yellow: hot, dark blue: cold.*

![Temperature, Nusselt number](images/validation/rayleigh_benard.png)

Fluid heated from below between two no-slip plates, periodic to the sides, two-dimensional. The growth rate of a weak roll is compared with linear theory, and its change of sign gives the critical Rayleigh number. The steady rolls are compared with Clever and Busse, and the turbulent runs with the fixed-temperature simulations of Johnston and Doering (Pr = 1, width 2), whose Nusselt numbers were read from a plot.

The Nusselt number of the rolls falls behind the reference at high Rayleigh numbers, by 2 % at Ra = 50000. It is 4.17 with 64 cells and 4.16 with 128 cells between the plates, so the grid does not explain the difference.

The weak roll starts at 1 % of the temperature difference. With 0.1 % and 128 cells the change per step is smaller than the rounding of 32-bit numbers near the critical point, and the roll neither grows nor decays.

<!-- table: Rayleigh-Benard -->
| Quantity | TurboLBM | Reference | Difference | Source |
|---|---|---|---|---|
| critical Rayleigh number | 1708 | 1708 | -0.01 % | linear theory (Chandrasekhar 1961) |
| Ra 1500: growth rate | -1.432 | -1.433 | -0.02 % | linear theory, eigenvalue solver in rayleigh_benard.py |
| Ra 1600: growth rate | -0.7275 | -0.732 | -0.62 % | linear theory, eigenvalue solver in rayleigh_benard.py |
| Ra 1800: growth rate | 0.6084 | 0.6091 | -0.12 % | linear theory, eigenvalue solver in rayleigh_benard.py |
| Ra 1900: growth rate | 1.251 | 1.253 | -0.12 % | linear theory, eigenvalue solver in rayleigh_benard.py |
| Ra 2000: growth rate | 1.876 | 1.88 | -0.22 % | linear theory, eigenvalue solver in rayleigh_benard.py |
| Ra 2000: Nu | 1.211 | 1.212 | -0.08 % | Clever and Busse 1974 |
| Ra 2500: Nu | 1.473 | 1.475 | -0.16 % | Clever and Busse 1974 |
| Ra 3000: Nu | 1.661 | 1.663 | -0.12 % | Clever and Busse 1974 |
| Ra 5000: Nu | 2.111 | 2.116 | -0.22 % | Clever and Busse 1974 |
| Ra 10000: Nu | 2.654 | 2.661 | -0.27 % | Clever and Busse 1974 |
| Ra 20000: Nu | 3.237 | 3.258 | -0.64 % | Clever and Busse 1974 |
| Ra 30000: Nu | 3.622 | 3.662 | -1.09 % | Clever and Busse 1974 |
| Ra 50000: Nu | 4.161 | 4.245 | -1.99 % | Clever and Busse 1974 |
| Ra 1e+07: Nu (turbulent) | 14.23 | 14.03 | +1.41 % | Johnston and Doering 2009 (digitised, interpolated) |
| Ra 1e+08: Nu (turbulent) | 25.12 | 25.38 | -1.03 % | Johnston and Doering 2009 (digitised, interpolated) |
<!-- end -->

## 11. Taylor-Green vortex

<img src="images/validation/taylor_green3d.webp" width="400" alt="Animation: vortices of the Taylor-Green flow">

*Vortices drawn as a surface of constant Q, 256^3 cells. Brighter: stronger vorticity.*

![Kinetic energy, dissipation rate, enstrophy](images/validation/taylor_green3d.png)

A smooth vortex at Re = 1600 breaks down into turbulence and decays. D3Q27 with cumulant collision, no turbulence model, 128^3, 256^3 and 384^3 cells. The run with 384^3 cells stores the populations as 16-bit numbers (`f16s_sr`), the others use 32 bits. The dissipation rate is the measured decay of the kinetic energy. The enstrophy needs the smallest scales and therefore converges more slowly than the dissipation.

The reference is the file `spectral_Re1600_512.gdiag`, a 512^3 pseudo-spectral computation that is passed on as data of the International Workshop on High-Order CFD Methods (case C3.5). We found no workshop document that names its authors. Van Rees et al. (2011) describe a computation with the same method and resolution.

<!-- table: Taylor-Green vortex 3D -->
| Quantity | TurboLBM | Reference | Difference | Source |
|---|---|---|---|---|
| 128^3: peak dissipation | 0.012 | 0.01286 | -6.67 % | pseudo-spectral 512^3 (HiOCFD workshop C3.5) |
| 128^3: time of the peak | 8.8 | 8.97 | -1.89 % | pseudo-spectral 512^3 (HiOCFD workshop C3.5) |
| 128^3: peak enstrophy | 5.985 | 10.29 | -41.81 % | pseudo-spectral 512^3 (HiOCFD workshop C3.5) |
| 128^3: rms of the dissipation rate | | | 4.75 % | pseudo-spectral 512^3 (HiOCFD workshop C3.5) |
| 256^3: peak dissipation | 0.0131 | 0.01286 | +1.90 % | pseudo-spectral 512^3 (HiOCFD workshop C3.5) |
| 256^3: time of the peak | 8.901 | 8.97 | -0.77 % | pseudo-spectral 512^3 (HiOCFD workshop C3.5) |
| 256^3: peak enstrophy | 8.797 | 10.29 | -14.48 % | pseudo-spectral 512^3 (HiOCFD workshop C3.5) |
| 256^3: rms of the dissipation rate | | | 1.80 % | pseudo-spectral 512^3 (HiOCFD workshop C3.5) |
| 384^3: peak dissipation | 0.01286 | 0.01286 | -0.02 % | pseudo-spectral 512^3 (HiOCFD workshop C3.5) |
| 384^3: time of the peak | 8.9 | 8.97 | -0.78 % | pseudo-spectral 512^3 (HiOCFD workshop C3.5) |
| 384^3: peak enstrophy | 9.663 | 10.29 | -6.06 % | pseudo-spectral 512^3 (HiOCFD workshop C3.5) |
| 384^3: rms of the dissipation rate | | | 0.69 % | pseudo-spectral 512^3 (HiOCFD workshop C3.5) |
<!-- end -->

## 12. Turbulent channel

<img src="images/validation/channel180.webp" width="720" alt="Animation: streamwise velocity in the channel, side view and near-wall plane">

*Streamwise velocity (dark: slow, light: fast), flow from left to right. Left: side view. Right: plane parallel to the wall at y+ = 15. The film comes from a separate, shorter run with 120 cells between the walls.*

![Mean velocity, fluctuations, shear stress](images/validation/channel180.png)

Direct numerical simulation of the flow between two plates at a friction Reynolds number of 178, D3Q27 with cumulant collision, 180 cells between the walls, no turbulence model. The populations are stored as 16-bit numbers (`f16s_sr`). The box is 6.28 x 2 x 3.14 half-heights; the reference used a box twice as long and a third wider. The statistics cover 14 h / u_tau after a start-up of 8.

The mean velocity is 3 % too high at the centre line and up to 5 % too high between y+ = 15 and 40, and the peak of the streamwise fluctuation is 7 % too high. The other fluctuations and the shear stress lie within 3 %. We did not test whether the shorter box, the grid, the collision operator or the 16-bit storage causes this.

<!-- table: Turbulent channel -->
| Quantity | TurboLBM | Reference | Difference | Source |
|---|---|---|---|---|
| centre-line velocity U+ | 18.83 | 18.3 | +2.89 % | Moser et al. 1999 |
| peak u_rms+ | 2.835 | 2.658 | +6.66 % | Moser et al. 1999 |
| peak v_rms+ | 0.8479 | 0.8362 | +1.40 % | Moser et al. 1999 |
| peak w_rms+ | 1.067 | 1.087 | -1.84 % | Moser et al. 1999 |
| peak -uv+ | 0.7454 | 0.7231 | +3.09 % | Moser et al. 1999 |
| rms of U+(y+) | | | 3.13 % | Moser et al. 1999 |
<!-- end -->

## 13. Rising bubble

<img src="images/validation/rising_bubble.webp" width="440" alt="Animation: the bubble at density ratio 10 (left) and 1000 (right)">

*Left: case 1. Right: case 2. Orange line: surface of the bubble. Background: speed (dark: slow, light: fast).*

![Bubble shapes, rise velocity and circularity](images/validation/rising_bubble.png)

The two test cases of Hysing et al.: density and viscosity ratio 10 (case 1), density ratio 1000 and viscosity ratio 100 (case 2). Phase-field model, D2Q9, 512 cells per channel width. In case 2 the three reference codes no longer agree with each other after t = 1.75, when thin filaments form; the table compares with their mean.

Case 2 is not yet independent of the grid. The rise velocity is below all three codes throughout, by 1 to 2 % at the first peak and by 7 to 11 % at t = 3; it was 0.176, 0.184 and 0.192 with 128, 256 and 512 cells per width. A run with 1024 cells stops in the first steps, because the velocity jumps in single gas cells next to the interface. The cause is open; in a short test on 768 cells the same happened with an interface 4 cells wide and not with 6. The shape agrees better: the circularity is within 0.01 of the range of the codes.

Gravity is raised smoothly at the start to avoid sound waves. The curves therefore begin shortly after zero, and time zero is the mean of the ramp. It is not adjusted to the references.

<!-- table: Rising bubble -->
| Quantity | TurboLBM | Reference | Difference | Source |
|---|---|---|---|---|
| case 1: v_max | 0.2421 | 0.2418 | +0.09 % | Hysing et al. 2009 (codes: 0.2417 to 0.2421) |
| case 1: y_c_at_3 | 1.082 | 1.081 | +0.10 % | Hysing et al. 2009 (codes: 1.0799 to 1.0817) |
| case 1: min_circularity | 0.9013 | 0.9012 | +0.01 % | Hysing et al. 2009 (codes: 0.9011 to 0.9013) |
| case 2: v_max | 0.2481 | 0.2513 | -1.29 % | Hysing et al. 2009 (codes: 0.2502 to 0.2524) |
| case 2: y_c_at_3 | 1.115 | 1.133 | -1.67 % | Hysing et al. 2009 (codes: 1.1249 to 1.138) |
| case 2: min_circularity | 0.47 | 0.522 | -9.97 % | Hysing et al. 2009 (codes: 0.4647 to 0.5869) |
<!-- end -->

## 14. Rayleigh-Taylor instability

<img src="images/validation/rayleigh_taylor.webp" width="360" alt="Animation: heavy fluid sinks into light fluid at three Reynolds numbers">

*Light: heavy fluid. Black: light fluid. From left to right: Re = 256, 2048 and 1000.*

![Density field, position of the bubble and spike fronts](images/validation/rayleigh_taylor.png)

Heavy fluid above light fluid with density ratio 3, no surface tension, phase-field model, 512 x 2048 cells. Two runs have equal kinematic viscosities (He et al.: Re = 256 and 2048) and one has equal dynamic viscosities (Guermond and Quartapelle: Re = 1000, the same flow as Re = 3000 of Ding et al.). The reference positions were read from plots, with an error of about 1 % of the width.

Only the front positions are validated here. Without surface tension the thin filaments break into droplets a few cells wide, and the grid sets their size. Gravity is raised smoothly at the start as in the rising bubble.

<!-- table: Rayleigh-Taylor -->
| Quantity | TurboLBM | Reference | Difference | Source |
|---|---|---|---|---|
| he256: rms of the bubble front (in W) | | | 0.33 % | He et al. 1999 |
| he256: rms of the spike front (in W) | | | 1.68 % | He et al. 1999 |
| he2048: rms of the bubble front (in W) | | | 1.28 % | He et al. 1999 |
| he2048: rms of the spike front (in W) | | | 1.97 % | He et al. 1999 |
| gq1000: rms of the bubble front (in W) | | | 2.58 % | Guermond and Quartapelle 2000 |
| gq1000: rms of the spike front (in W) | | | 2.05 % | Guermond and Quartapelle 2000 |
| gq1000: rms of the bubble front (in W) | | | 1.58 % | Ding et al. 2007 |
| gq1000: rms of the spike front (in W) | | | 2.41 % | Ding et al. 2007 |
<!-- end -->

## 15. Capillary wave

<img src="images/validation/capillary_wave.webp" width="360" alt="Animation: capillary wave at density ratios 1, 10 and 1000, height enlarged 11 times">

*Speed in both fluids (dark: slow, light: fast) at density ratios 1, 10 and 1000. Orange line: the interface, with its height drawn 11 times larger.*

![Wave amplitude at three density ratios, grid refinement](images/validation/capillary_wave.png)

A small wave on the interface between two fluids of equal kinematic viscosity oscillates under surface tension and decays. Phase-field model, density ratios 1, 10 and 1000, 128 to 512 cells per wavelength. The reference is the exact solution of the initial-value problem for infinite depth.

The difference falls with the grid at density ratios 10 and 1000. With equal densities it stops at 1.2 % of the initial amplitude, because the wave is still 0.6 % slower than the exact one on the finest grid. We have not found the cause.

<!-- table: Capillary wave -->
| Quantity | TurboLBM | Reference | Difference | Source |
|---|---|---|---|---|
| density ratio 1, 128 cells: rms of the amplitude | | | 2.74 % | Prosperetti 1981 (exact) |
| density ratio 1, 256 cells: rms of the amplitude | | | 1.36 % | Prosperetti 1981 (exact) |
| density ratio 1, 512 cells: rms of the amplitude | | | 1.16 % | Prosperetti 1981 (exact) |
| density ratio 10, 128 cells: rms of the amplitude | | | 5.31 % | Prosperetti 1981 (exact) |
| density ratio 10, 256 cells: rms of the amplitude | | | 2.10 % | Prosperetti 1981 (exact) |
| density ratio 10, 512 cells: rms of the amplitude | | | 0.97 % | Prosperetti 1981 (exact) |
| density ratio 1000, 128 cells: rms of the amplitude | | | 9.06 % | Prosperetti 1981 (exact) |
| density ratio 1000, 256 cells: rms of the amplitude | | | 4.06 % | Prosperetti 1981 (exact) |
| density ratio 1000, 512 cells: rms of the amplitude | | | 1.87 % | Prosperetti 1981 (exact) |
<!-- end -->

## 16. Dam break

<img src="images/validation/dam_break.webp" width="720" alt="Animation: collapse of two water columns">

*Speed in the water (dark: slow, light: fast). Left: column as high as wide. Right: twice as high; its front leaves the picture before the end.*

![Collapse of the column, front position and column height](images/validation/dam_break.png)

A water column collapses on a dry floor. Free-surface model, D3Q19, 160 cells per column width, thin slab with periodic sides, Smagorinsky viscosity (constant 0.17), surface tension of water. As in the paper, the time axis is shifted so that the curves agree at Z = 1.44. The column height is averaged between 0.05 and 0.15 column widths from the wall, outside the film that the no-slip wall holds back. With a Smagorinsky constant of 0.1 the taller column became unstable.

Two deviations are visible. The water near the back wall drains too slowly at late times, so the column is up to 19 % too high at the last measured points. The surface also develops small steps after about one time unit, which are numerical.

The late column height is sensitive to rounding. In four more runs with the viscosity changed by 0.01 to 0.02 %, the largest difference was 17 to 18 % for the low column and 14 to 20 % for the tall one. The other rows moved by less than 1 percentage point.

<!-- table: Dam break -->
| Quantity | TurboLBM | Reference | Difference | Source |
|---|---|---|---|---|
| n^2 = 1: relative rms of the arrival time T(Z), a = 2.25 in | | | 5.12 % | Martin and Moyce 1952 (experiment) |
| n^2 = 1: relative rms of the arrival time T(Z), a = 4.5 in | | | 5.64 % | Martin and Moyce 1952 (experiment) |
| n^2 = 1: rms of the column height H(t), in initial heights | | | 2.96 % | Martin and Moyce 1952 (experiment) |
| n^2 = 1: column height H where it differs most | 0.2622 | 0.22 | +19.19 % | Martin and Moyce 1952 (experiment) |
| n^2 = 2: relative rms of the arrival time T(Z), a = 1.125 in | | | 4.64 % | Martin and Moyce 1952 (experiment) |
| n^2 = 2: relative rms of the arrival time T(Z), a = 2.25 in | | | 1.93 % | Martin and Moyce 1952 (experiment) |
| n^2 = 2: rms of the column height H(t), in initial heights | | | 1.75 % | Martin and Moyce 1952 (experiment) |
| n^2 = 2: column height H where it differs most | 0.2508 | 0.22 | +13.99 % | Martin and Moyce 1952 (experiment) |
<!-- end -->

### Moving drops with surface tension

The free-surface model gives small, slow drops a wrong speed. Without a force, a drop must keep its speed. With surface tension it usually slows down and can stop in free flight; sometimes it gets faster. With `sigma=0` the speed is exact.

Compute one of these numbers before the run (rho: density of the liquid, R: drop radius, u: speed, sigma: surface tension, g: gravity, all in consistent units):

| Drop | Number | Smallest usable value | Error of the speed after a distance of 4 R |
|---|---|---|---|
| starts with speed u | We = rho u^2 R / sigma | 5, or half of R in cells if that is larger | up to 10 % |
| falls from rest | Bo = rho g R^2 / sigma | the same | up to 3 % |

For a drop with a starting speed, the error grows with the distance. A drop that falls from rest is up to 7 % too slow at first, and the error shrinks as it gets faster. A drop that moves obliquely to the grid also drifts sideways, by up to 4 % of its speed. Well below the smallest value the speed is useless: at We = 0.2 the drops stopped.

**A finer grid does not help.** It usually makes the error larger.

**Viscosity:** for a drop with a starting speed, keep Re = u R / nu below about 50. In our tests at We = 5 to 14, drops above Re = 100 lost their round shape, and from about 450 the runs stopped with an error.

**Example: a water drop of 2 mm diameter** (R = 1 mm, sigma = 0.072 N/m). If it falls from rest, Bo = 0.14, so the free-surface model can't be used. If it starts with 1 m/s, We = 14, which is enough with up to 28 cells per radius. But Re = 1000 is far too high. Use the phase-field model in both cases.

**What to use instead:** `PhaseField` (in 3D only with D3Q19), which also computes the gas around the drop. We tested a drop that moves together with the gas, density ratio 1000, `xi=4`. The water drop at 1 m/s (R = 24 cells) kept its speed within 0.4 % over 4 R. At We = 0.05 to 0.3 the error was up to about 10 %, and the drop stayed round. For this, keep `sigma` at or below 0.02 in lattice units and `mobility` between 0.02 and 0.05. A larger `sigma` gave errors up to 32 % or stopped the run.

Tested with the free surface: single drops in flight, R = 6 to 40 cells, 0.005 to 0.1 cells per step, D3Q19 and D3Q27. Impact, spreading and rebound were not tested.

## 17. Grid refinement

<img src="images/validation/cylinder_refined.webp" width="720" alt="Animation: vortex street on nested refined patches with the grid drawn on top">

*Vorticity at Re = 100. White boxes: refined patches. Left: every 10th grid line. Right: all cells near the cylinder.*

![Vorticity with the grid of three levels, lift and drag on three grids, cell updates](images/validation/cylinder_refined.png)

The vortex street of case 5 at Re = 100 on three grids: a uniform coarse grid with 10 cells per diameter, the same grid with two nested 2:1 patches (20 and 40 cells per diameter, the cylinder inside the inner one), and a uniform grid with 40 cells per diameter. D2Q9 with regularised collision and interpolated bounce-back, box of 60 x 50 diameters. The free stream is prescribed on all four sides with `EquilibriumBoundary`, because `FreeSlip`, which case 5 has on two sides, does not work with refinement yet. `VelocityInlet` and `PressureOutlet` do. Case 5 has 40 cells per diameter too, but TRT collision and other boundaries; its drag (1.351) and lift (0.233) are therefore not the values of the uniform fine grid here.

The refined grid needs 33 times fewer cell updates than the uniform fine grid. It took 35 to 55 s in three runs on the RTX 5050 instead of 514 s, a factor of 9 to 15, because the small patches run slower per cell. The uniform coarse grid took 5 s.

The patches remove most of the error of the coarse grid: 4.2 to 0.1 % in the drag, 11 to 0.6 % in the lift and 5.4 to less than 0.1 % in the Strouhal number.

<!-- table: Grid refinement -->
| Quantity | TurboLBM | Reference | Difference | Source |
|---|---|---|---|---|
| refined grid: cD | 1.348 | 1.33 | +1.34 % | Park et al. 1998 |
| refined against uniform fine: cD | 1.348 | 1.349 | -0.09 % | uniform fine grid |
| uniform coarse against uniform fine: cD | 1.406 | 1.349 | +4.19 % | uniform fine grid |
| refined grid: cL rms | 0.2302 | 0.2348 | -1.96 % | Park et al. 1998 |
| refined against uniform fine: cL rms | 0.2302 | 0.2315 | -0.56 % | uniform fine grid |
| uniform coarse against uniform fine: cL rms | 0.2056 | 0.2315 | -11.19 % | uniform fine grid |
| refined grid: St | 0.1659 | 0.164 | +1.15 % | Williamson 1989 (experiment) |
| refined against uniform fine: St | 0.1659 | 0.166 | -0.04 % | uniform fine grid |
| uniform coarse against uniform fine: St | 0.1571 | 0.166 | -5.38 % | uniform fine grid |
<!-- end -->

## 18. Adaptive refinement

![Vorticity on three grids, the error of the coarse and the adaptive grid, the error of four grids over time](images/validation/shear_layer_adaptive.png)

*Vorticity and velocity error at time 1.2 N/U. The thin lines are the tiles, grey for level 1 and black for the finer levels.*

Two thin shear layers in a periodic box roll up into two vortices (Minion and Brown 1997), here at Re = U N / nu = 10,000. D2Q9 with regularised collision, U = 0.04. The coarse grid has N = 256 cells per side. The adaptive grid starts from it and adds up to three levels of tiles with `sim.amr(levels=3, block=16, u_ref=0.04, refine=0.02)`. The reference is a uniform grid with the finest cells, 2048 per side, so this test shows what the tiles lose against the same solver without them. It is not a comparison with published data, and `validate.py` does not run it.

The error is the rms difference of the velocity from the fine run, averaged onto the cells of the coarse grid. Each run was timed once, and the times hold for this card.

| At time 1.2 N/U | Cells | rms velocity error, % of U | Time on the RTX 5050 |
|---|---|---|---|
| uniform coarse, 256 per side | 65,536 | 3.20 | 0.27 s |
| uniform, 512 per side | 262,144 | 0.54 | 0.84 s |
| uniform, 1024 per side | 1,048,576 | 0.074 | 16 s |
| adaptive | 1,871,872 | 0.041 | 44 s |
| uniform fine, 2048 per side | 4,194,304 | reference | 128 s |

The adaptive run comes within 0.041 % of the fine grid in a third of its time. The uniform grid with 1024 cells per side is a strong rival here: it has 1.8 times the error of the adaptive run and takes about a third of its time. At the end the wound-up layers fill much of the box, and the adaptive grid holds 45 % as many cells as the fine grid. If an error of about half a per cent is enough, the uniform grid with 512 cells per side gets there in 0.84 s, and you need no tiles. So compare with a moderately finer uniform grid first.

The gain is larger while the thin layers fill less of the box. Up to time 0.2 the adaptive grid had 25 % as many cells as the fine grid, and it took 4.5 s against 21 s.

The grid with 512 cells per side computes 2.4 times as many cells per second as the two larger uniform grids, probably because its data fit into the cache of the card. From 1024 to 2048 cells per side the speed is constant, at 2,020 million cell updates per second. The script is [`shear_layer_adaptive.py`](../benchmarks/validation/shear_layer_adaptive.py).
