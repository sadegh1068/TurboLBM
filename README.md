# TurboLBM

[![Linux build and tests](https://github.com/sadegh1068/TurboLBM/actions/workflows/linux.yml/badge.svg?branch=main)](https://github.com/sadegh1068/TurboLBM/actions/workflows/linux.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

TurboLBM simulates fluid flow on the GPU with the lattice Boltzmann method. You describe a case in a Python script or a short text file; the solver assembles OpenCL kernels for exactly that case and runs them. The core is written in C++20.

It imports 3D models from STL and OBJ files, refines the grid where you need detail, and treats curved and moving walls. It computes turbulent flow (large-eddy simulation), free surfaces, two-phase flow, heat transfer and particles. The full list is under [Features](#features).

It is meant for students and researchers in fluid mechanics who have one GPU and want to set up a flow in Python rather than in C++. It runs on one computer.

<img src="docs/images/flows.webp" width="960" alt="Six validation cases computed with TurboLBM: vortex street on a refined grid, wake of a sphere, Taylor-Green vortex, Rayleigh-Benard convection, vortex dipole at a wall, rising bubble">

Six of the 17 [validation cases](docs/VALIDATION.md), all computed with TurboLBM. The white boxes are refined patches of the grid, blue and orange are opposite directions of rotation, and the orange outline is the surface of a bubble. The sphere wake and the Taylor-Green vortex were drawn with Blender.

All 17 cases next to the published data, on YouTube: [part 1](https://youtu.be/QN8CTC6sUbI) (cavities, wakes, grid refinement) and [part 2](https://youtu.be/f_yHiQeHwTc) (convection, turbulence, two-phase flows).

## Before you start

- TurboLBM is for low-speed flow, where the Mach number is small. It can't compute shocks or supersonic flow.
- It is developed and tested on Windows with NVIDIA GPUs (GeForce RTX 5050 and Quadro RTX 4000). AMD GPUs have not been tested yet. TurboLBM checks each driver at the start and refuses one that compiles wrong code, such as that of an Intel UHD 770. `devices="auto"` then takes the next device, which can be the CPU.
- Linux support is experimental. GitHub builds and tests every change on Linux, but only on a CPU. It was also tested on Ubuntu 24.04 with five NVIDIA GPUs: P4, T4, V100, L4 and RTX PRO 6000. The graphics component is not available on Linux.
- The project is young, and the Python API may still change.
- Some known problems give a wrong result without a message. Read the [list of known problems](https://github.com/sadegh1068/TurboLBM/releases) before you rely on a result.

## Features

- **Lattices:** D2Q9, D3Q15, D3Q19, D3Q27.
- **Collision models:** SRT (BGK), TRT, MRT (D2Q9, D3Q15, D3Q19), regularised and hybrid recursive regularised, cumulant (D3Q27, D3Q19).
- **Turbulence:** large-eddy simulation (LES) with the Smagorinsky and WALE subgrid models, synthetic turbulence inflow.
- **Boundaries:** walls, moving walls, interpolated bounce-back for curved walls, a [wall function](docs/GUIDE.md#7-wall-function-for-turbulent-flow) for turbulent flow along walls, velocity inlet, pressure outlet, outflow, equilibrium, characteristic and regularised open boundaries, free slip, periodic, sponge layers.
- **Geometry:** import of 3D models as triangle meshes (STL, OBJ); spheres, boxes, cylinders, cones, tori and half-spaces; boolean combinations; smooth curved walls for bodies at rest; bodies that move or rotate as you prescribe; force and torque on bodies.
- **Multiphysics:** free surface with surface tension ([limit for small, slow drops](docs/VALIDATION.md#moving-drops-with-surface-tension)), two-phase phase-field model, thermal flow (D2Q5, D3Q7), tracer and two-way coupled particles.
- **Grid refinement:** nested refined patches that you place where you need detail, or [adaptive refinement](docs/GUIDE.md#8-adaptive-refinement) that follows the flow by itself. Neither works yet with the free surface, the two-phase model, particles, moving bodies, free slip, regularised inlets and outlets, sponge layers, several blocks or image output.
- **Storage:** 32-bit populations, or 16-bit compressed storage (FP16), which lowers the memory of a D3Q19 run from 93 to 55 bytes per cell.
- **Output:** fields (HDF5, for ParaView), checkpoints and restart. In Python also single planes, vertical lines and turbulence statistics from the GPU.
- **Graphics (optional, Windows only):** in-situ images (raster and ray-traced free surface), slices, Q-criterion surfaces, and a live window.

### Not included yet

- Runs on a cluster (MPI).
- Adaptive refinement at curved walls, moving walls, inlets and outlets. The grid stays coarse there. Around a curved wall, use a fixed patch instead.
- Bodies that the flow moves or bends, and collisions between bodies.
- Non-Newtonian fluids, porous media, and heat conduction inside solids.

If you want to work on one of these, open an [issue](https://github.com/sadegh1068/TurboLBM/issues) first, so that we can agree on the approach.

## Install

The package is on [PyPI](https://pypi.org/project/turbolbm/) for Python 3.13 on 64-bit Windows and Linux. With another Python version, pip says "No matching distribution found". The commands further down are written for Windows; on Linux, use `python` instead of `py -3.13`.

### Windows

You need 64-bit Windows and a current driver for your GPU (it must support OpenCL 1.2 or newer). Without a GPU, install the [Intel OpenCL CPU runtime](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-cpu-runtime-for-opencl-applications-with-sycl-support.html).

**For Python 3.13:**

```powershell
py -3.13 -m pip install turbolbm
```

**Without Python:** download [turbolbm-0.2.0-windows-x64.zip](https://github.com/sadegh1068/TurboLBM/releases/download/v0.2.0/turbolbm-0.2.0-windows-x64.zip) and unpack it. It contains the program `turbolbm-run`, which reads a case from a text file.

### Linux (experimental)

You need a 64-bit Linux with glibc 2.28 or newer, Python 3.13 and the OpenCL driver of your GPU. The package was tested on Ubuntu 24.04. There, with an NVIDIA GPU, install Python and the driver with:

```bash
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt update
sudo apt install python3.13-venv
sudo ubuntu-drivers install    # then restart the PC
```

In WSL, TurboLBM runs on the processor, even if the OpenCL runtime lists your graphics card.

Install TurboLBM in a Python environment:

```bash
python3.13 -m venv ~/turbolbm-venv
source ~/turbolbm-venv/bin/activate
python -m pip install turbolbm
```

Without a GPU, install [PoCL](docs/BUILD.md#linux-experimental), which runs OpenCL on the CPU. The package does not contain `turbolbm-run`, the program for case files; for that, build TurboLBM from source.

### Update

To get a newer version later, use the same command with `--upgrade`: `py -3.13 -m pip install --upgrade turbolbm`.

## Quick start

### In Python

Save this as `cavity.py`. It computes the flow in a square box whose lid moves to the right:

```python
import turbolbm as lb

n = 128                        # cells along each side
u_lid = 0.1                    # speed of the lid, in lattice units
viscosity = u_lid * n / 100    # gives a Reynolds number of 100

sim = lb.Simulation(shape=(n, n, 1), lattice="D2Q9", collision=lb.TRT(viscosity=viscosity), devices="auto")
sim.boundary("x-", lb.Wall())
sim.boundary("x+", lb.Wall())
sim.boundary("y-", lb.Wall())
sim.boundary("y+", lb.MovingWall((u_lid, 0.0, 0.0)))
sim.run(20000)

u = sim.fields["u"].host()     # numpy array of shape (n, n, 1, 2)
print(u[n // 2, :, 0, 0].min() / u_lid)    # strongest backflow on the vertical centre line
```

Run it:

```powershell
py -3.13 cavity.py
```

It prints about -0.215. Ghia et al. (1982) published -0.211.

The example [`lid_driven_cavity.py`](examples/lid_driven_cavity.py) compares both centre lines with Ghia et al. at Re = 100. It needs Matplotlib and saves `lid_driven_cavity.png` and `lid_driven_cavity.csv` in the working directory.

`devices="auto"` uses the first GPU, or the CPU if there is none. `"gpu"`, `"cpu"` or `"<platform>:<device>"` choose one. If you built TurboLBM yourself, first [tell Python where the package is](docs/BUILD.md#use-your-build).

For your own flow, read the [user guide](docs/GUIDE.md): how to choose the cells, the speed and the viscosity, work in real units, save fields and restart a run.

### With a case file

The program `turbolbm-run` needs no Python. This is the same case as `cavity.toml`, which is also in the zip file. It writes the density and velocity every 5000 steps:

```toml
[simulation]
shape = [128, 128]
lattice = "D2Q9"
devices = "auto"
steps = 20000

[simulation.collision]
kind = "TRT"
viscosity = 0.128

[[boundary]]
face = "x-"
condition = "Wall"

[[boundary]]
face = "x+"
condition = "Wall"

[[boundary]]
face = "y-"
condition = "Wall"

[[boundary]]
face = "y+"
condition = "MovingWall"
velocity = [0.1, 0.0]

[[output]]
path = "output"
fields = ["rho", "u"]
every = 5000
```

In the unpacked zip folder:

```powershell
.\turbolbm-run.exe cavity.toml
```

[ParaView](https://www.paraview.org) opens the `.vtkhdf` files in `output`. `turbolbm-run --help` lists the options, including restart from a checkpoint. [This file](tests/data/case/all_keys.toml) shows every key that a case file can have.

## Examples

Each script draws a picture and prints its result, next to a published value where there is one. On an RTX 5050, the cavity took 3 seconds, the cylinder 6 and the adaptive grid 14. The first four took 2 to 8 seconds on an RTX PRO 6000; smaller GPUs need longer. The package does not contain them: open a script, choose "Download raw file" and run it like `cavity.py`. They need Matplotlib: `py -3.13 -m pip install matplotlib`.

| [Dam break](examples/dam_break.py) | [Rising bubble](examples/rising_bubble.py) |
|---|---|
| <img src="docs/images/examples/dam_break.png" width="440" alt="Water column at three times while it collapses and spreads over the floor"> | <img src="docs/images/examples/rising_bubble.png" width="440" alt="Outline of a rising bubble at four times"> |
| free surface, turbulence model | two-phase model |
| **[Rayleigh-Benard convection](examples/rayleigh_benard.py)** | **[Sphere on a refined grid](examples/sphere_refined.py)** |
| <img src="docs/images/examples/rayleigh_benard.png" width="440" alt="Temperature and flow lines of convection rolls between a hot floor and a cold ceiling"> | <img src="docs/images/examples/sphere_refined.png" width="440" alt="Speed behind a sphere, dashed edges of two refined patches, and streamlines in the inner one"> |
| thermal model | 3D, curved wall, two refined patches |
| **[Cylinder in a channel](examples/cylinder_drag.py)** | **[Lid-driven cavity](examples/lid_driven_cavity.py)** |
| <img src="docs/images/examples/cylinder_drag.png" width="440" alt="Speed of the flow past a cylinder in a channel, and the drag coefficient settling at 5.61"> | <img src="docs/images/examples/lid_driven_cavity.png" width="440" alt="Both centre-line velocity profiles compared with Ghia et al. at Re = 100"> |
| curved wall, drag over time | moving lid, centre-line velocities |
| **[Shear layers on an adaptive grid](examples/shear_layer_adaptive.py)** | |
| <img src="docs/images/examples/shear_layer_adaptive.png" width="440" alt="Two shear layers roll up into vortices at three times, with the fine tiles that follow them drawn on top"> | |
| refinement that follows the flow | |

On Windows, [`live_window_demo.py`](examples/live_window_demo.py) shows the 3D flow past a sphere in a live window.

## Speed

Million lattice cell updates per second (MLUPS), with TRT collision in a periodic box:

| GPU | Lattice | Cells | 32-bit (`f32`) | 16-bit (`f16s`) |
|---|---|---|---|---|
| GeForce RTX 5050 | D3Q19 | 256^3 | 1881 | 3667 |
| GeForce RTX 5050 | D3Q27 | 256^3 | 1325 | 2604 |
| Quadro RTX 4000 | D3Q19 | 256^3 | 2394 | 4562 |
| Quadro RTX 4000 | D3Q27 | 256^3 | 1620 | 3387 |
| Quadro RTX 4000 | D2Q9 | 4096^2 | 5102 | 9547 |
| RTX PRO 6000 Server Edition | D3Q19 | 256^3 | 9535 | 18767 |
| RTX PRO 6000 Server Edition | D3Q27 | 256^3 | 6701 | 13265 |
| RTX PRO 6000 Server Edition | D2Q9 | 4096^2 | 20096 | 39216 |

These `f32` runs use 84 to 91 % of the memory bandwidth of the card, which is the limit for this method. The 16-bit storage halves the memory for the populations and is about twice as fast. Boundaries, other collision models and free surfaces change these numbers. [docs/BENCHMARKS.md](docs/BENCHMARKS.md) has four more GPUs, more grids, the third storage format and the commands to repeat the runs.

## Accuracy

TurboLBM is compared with published data in 17 cases, from the lid-driven cavity to turbulent channel flow and a dam break. In 14 of them the median difference on the finest grid is below 2 %. The largest single difference is 19 %, for the height of the water column in the dam break, which is compared with an experiment.

<details>
<summary>Table of all 17 cases</summary>

<!-- table: all cases -->
| Case | Comparisons | Median difference | Largest difference | Quantity with the largest difference | Its reference |
|---|---|---|---|---|---|
| Lid-driven cavity 2D | 21 | 0.4 % | 2.0 % | vertical velocity at Re = 3200, rms | Ghia et al. 1982 |
| Lid-driven cavity 3D | 5 | 0.5 % | -0.6 % | lowest velocity on the centre line | Albensoeder and Kuhlmann 2005 |
| Backward-facing step | 18 | 0.3 % | -1.0 % | reattachment length at Re = 100 | Erturk 2008 |
| Cylinder in a channel | 7 | 0.2 % | -5.1 % | lift at Re = 20 | Schaefer and Turek 1996; Nabh 1998 |
| Free cylinder | 15 | 1.2 % | +2.8 % | drag at Re = 20 | Park et al. 1998 |
| Oscillating cylinder | 4 | 5.2 % | 7.8 % | velocity profiles, rms | Duetsch et al. 1998 (experiment) |
| Sphere | 11 | 1.5 % | +7.2 % | drag at Re = 300 | Johnson and Patel 1999 |
| Dipole-wall collision | 28 | 0.3 % | -4.4 % | first enstrophy peak at Re = 5000 | Clercx and Bruneau 2006 |
| Natural convection | 18 | 0.1 % | -10.1 % | peak horizontal velocity at Ra = 10^8 | Le Quere 1991 |
| Rayleigh-Benard | 16 | 0.2 % | -2.0 % | Nusselt number at Ra = 50000 | Clever and Busse 1974 |
| Taylor-Green vortex 3D | 4 | 0.7 % | -6.1 % | peak enstrophy | pseudo-spectral 512^3 (HiOCFD workshop C3.5) |
| Turbulent channel | 6 | 3.0 % | +6.7 % | peak streamwise fluctuation | Moser et al. 1999 |
| Rising bubble | 6 | 0.7 % | -10.0 % | lowest circularity at density ratio 1000 | Hysing et al. 2009 (codes: 0.4647 to 0.5869) |
| Rayleigh-Taylor | 8 | 1.8 % | 2.6 % | bubble front at Re = 1000, rms | Guermond and Quartapelle 2000 |
| Dam break | 8 | 4.9 % | +19.2 % | height of the column at late times | Martin and Moyce 1952 (experiment) |
| Capillary wave | 3 | 1.2 % | 1.9 % | amplitude at density ratio 1000, rms | Prosperetti 1981 (exact) |
| Grid refinement | 6 | 0.9 % | -2.0 % | lift fluctuation | Park et al. 1998 |
<!-- end -->

Finest grid of every case. A difference without a sign is an rms difference along a curve. The dam-break value is sensitive to rounding: repeated runs gave 17 to 18 % for this column and 14 to 20 % for the taller one.

</details>

[docs/VALIDATION.md](docs/VALIDATION.md) has an animation, the figures, all differences and the sources for each case, and discusses the largest differences. It also compares adaptive refinement with uniform grids. To check a case on your own machine, install TurboLBM, Matplotlib and SciPy, and download this repository ("Code", "Download ZIP"). Then run this in its folder:

```powershell
py -3.13 benchmarks/validation/validate.py cavity2d
```

It draws the comparison and says PASS or FAIL. Without a GPU, add `--device cpu`.

## Build from source

You need this if you want to change the solver, or to run case files on Linux. [docs/BUILD.md](docs/BUILD.md) has the steps for [Windows](docs/BUILD.md#windows) and [Linux](docs/BUILD.md#linux-experimental).

## Questions and contributions

Ask questions in the [Discussions](https://github.com/sadegh1068/TurboLBM/discussions) and report bugs as an [issue](https://github.com/sadegh1068/TurboLBM/issues). Contributions are welcome: [CONTRIBUTING.md](CONTRIBUTING.md) explains the source folders, the tests and how to send a change, and some issues are marked as [good first issues](https://github.com/sadegh1068/TurboLBM/labels/good%20first%20issue). Results from other GPUs, or from Linux with a GPU, help a lot: a [GPU report](https://github.com/sadegh1068/TurboLBM/issues/new?template=gpu_report.yml) takes about five minutes and no code.

## Citing TurboLBM

If you use TurboLBM in your work, please cite it. "Cite this repository" on the [GitHub page](https://github.com/sadegh1068/TurboLBM) gives the reference in APA and BibTeX format, from [CITATION.cff](CITATION.cff).

## How it was built

TurboLBM was written from scratch from a written specification and published papers, with much of the code produced by AI coding assistants under human review and an extensive test suite.

<details>
<summary>Papers behind the models</summary>

| Part | Source |
|---|---|
| Method in general, TRT, MRT, thermal model | [Krüger et al. 2017](https://doi.org/10.1007/978-3-319-44649-3) (book) |
| Regularised collision (RR, HRR) | [Latt and Chopard 2006](https://doi.org/10.1016/j.matcom.2006.05.017), [Coreixas et al. 2017](https://doi.org/10.1103/PhysRevE.96.033306), [Jacob et al. 2018](https://doi.org/10.1080/14685248.2018.1540879) |
| Cumulant collision | [Geier et al. 2015](https://doi.org/10.1016/j.camwa.2015.05.001) |
| Smagorinsky and WALE models | [Hou et al. 1994](https://arxiv.org/abs/comp-gas/9401004), [Nicoud and Ducros 1999](https://doi.org/10.1023/A:1009995426001) |
| Curved walls, force on moving bodies | [Bouzidi et al. 2001](https://doi.org/10.1063/1.1399290), [Wen et al. 2014](https://doi.org/10.1016/j.jcp.2014.02.018) |
| Open boundaries, sponge layers | [Latt et al. 2008](https://doi.org/10.1103/PhysRevE.77.056703), [Wissocq et al. 2017](https://doi.org/10.1016/j.jcp.2016.11.037), [Xu and Sagaut 2013](https://doi.org/10.1016/j.jcp.2013.02.051) |
| Free surface | [Körner et al. 2005](https://doi.org/10.1007/s10955-005-8879-8), [Lehmann and Gekle 2022](https://doi.org/10.3390/computation10020021) |
| Two-phase model | [Geier et al. 2015](https://doi.org/10.1103/PhysRevE.91.063309), [Fakhari et al. 2017](https://doi.org/10.1103/PhysRevE.96.053301), [Mitchell et al. 2018](https://doi.org/10.1016/j.ijmultiphaseflow.2018.05.004) |
| In-place streaming, 16-bit storage | [Lehmann 2022](https://doi.org/10.3390/computation10060092), [Lehmann et al. 2022](https://doi.org/10.1103/PhysRevE.106.015308) |

</details>

## License

MIT, see [LICENSE](LICENSE).
