# TurboLBM

[![Linux build and tests](https://github.com/sadegh1068/TurboLBM/actions/workflows/linux.yml/badge.svg?branch=main)](https://github.com/sadegh1068/TurboLBM/actions/workflows/linux.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

TurboLBM simulates fluid flow on the GPU with the lattice Boltzmann method. You describe a case in a Python script or a short text file; the solver assembles OpenCL kernels for exactly that case and runs them. The core is written in C++20.

<img src="docs/images/flows.webp" width="960" alt="Six validation cases computed with TurboLBM: vortex street on a refined grid, wake of a sphere, Taylor-Green vortex, Rayleigh-Benard convection, vortex dipole at a wall, rising bubble">

Six of the 17 [validation cases](docs/VALIDATION.md), all computed with TurboLBM. The white boxes are refined patches of the grid, blue and orange are opposite directions of rotation, and the orange outline is the surface of a bubble. The sphere wake and the Taylor-Green vortex were drawn with Blender.

All 17 cases next to the published data, on YouTube: [part 1](https://youtu.be/QN8CTC6sUbI) (cavities, wakes, grid refinement) and [part 2](https://youtu.be/f_yHiQeHwTc) (convection, turbulence, two-phase flows).

## Before you start

- TurboLBM is for low-speed flow, where the Mach number is small. It can't compute shocks or supersonic flow.
- It is developed and tested on Windows with NVIDIA GPUs (GeForce RTX 5050 and Quadro RTX 4000). GPUs of other vendors have not been tested yet.
- Linux support is experimental. GitHub builds and tests every change on Linux, but only on a CPU. It was also tested on Ubuntu 24.04 with an NVIDIA L4 GPU. The graphics component is not available on Linux.
- The project is young, and the Python API may still change.

## Features

- **Lattices:** D2Q9, D3Q15, D3Q19, D3Q27.
- **Collision models:** SRT (BGK), TRT, MRT (D2Q9, D3Q15, D3Q19), regularised and hybrid recursive regularised, cumulant (D3Q27, D3Q19).
- **Turbulence:** Smagorinsky and WALE subgrid models, synthetic turbulence inflow.
- **Boundaries:** walls, moving walls, interpolated bounce-back for curved walls, velocity inlet, pressure outlet, outflow, equilibrium, characteristic and regularised open boundaries, free slip, periodic, sponge layers.
- **Geometry:** spheres, boxes, cylinders, cones, tori, half-spaces and triangle meshes (STL, OBJ), with boolean combinations; moving bodies and force on bodies.
- **Multiphysics:** free surface with surface tension ([limit for small, slow drops](docs/VALIDATION.md#moving-drops-with-surface-tension)), two-phase phase-field model, thermal flow (D2Q5, D3Q7), tracer and two-way coupled particles.
- **Grid refinement:** nested refined patches.
- **Storage:** 32-bit populations, or 16-bit compressed storage to halve memory.
- **Output:** fields (HDF5, for ParaView), checkpoints and restart. In Python also single planes, vertical lines and turbulence statistics from the GPU.
- **Graphics (optional):** in-situ images (raster and ray-traced free surface), slices, Q-criterion surfaces, and a live window on Windows.

## Install on Windows

You need 64-bit Windows and a current driver for your GPU (it must support OpenCL 1.2 or newer). Without a GPU, install the Intel OpenCL CPU runtime.

**For Python 3.13:**

```powershell
py -3.13 -m pip install https://github.com/sadegh1068/TurboLBM/releases/download/v0.1.0/turbolbm-0.1.0-cp313-cp313-win_amd64.whl
```

**Without Python:** download [turbolbm-0.1.0-windows-x64.zip](https://github.com/sadegh1068/TurboLBM/releases/download/v0.1.0/turbolbm-0.1.0-windows-x64.zip) and unpack it. It contains the program `turbolbm-run`, which reads a case from a text file.

Then go to the [quick start](#quick-start). The [release page](https://github.com/sadegh1068/TurboLBM/releases) lists the known problems.

## Build from source

You need this on Linux, or if you want to change the solver.

### Windows

Install these first:

- Visual Studio 2022 with the "Desktop development with C++" workload, which includes CMake and Ninja
- Git and [Python 3.13](https://www.python.org/downloads/)
- [vcpkg](https://github.com/microsoft/vcpkg), if your Visual Studio does not include it
- a current driver for your GPU (it must support OpenCL 1.2 or newer), or the Intel OpenCL CPU runtime if you have no GPU

Then, in PowerShell:

```powershell
git clone https://github.com/sadegh1068/TurboLBM
cd TurboLBM
py -3.13 -m pip install nanobind numpy
. .\tools\env.ps1
cmake --preset release
cmake --build --preset release
cmake --build --preset release -t quick
```

`env.ps1` finds Visual Studio, vcpkg and Python for this PowerShell window. The first `cmake` command also downloads and builds the libraries that TurboLBM needs. The last command runs a quick check of 14 short tests on your GPU, or on the CPU if there is none. If they pass, TurboLBM works on your machine.

- If PowerShell refuses to run `env.ps1`, allow scripts in this window: `Set-ExecutionPolicy -Scope Process RemoteSigned`.
- If `env.ps1` does not find vcpkg, set `VCPKG_ROOT` to its folder. To use another Python 3.13, set `TURBOLBM_PYTHON_EXE`.

### Linux (experimental)

Install these first:

- GCC 13 or newer, CMake 3.25 or newer and Ninja
- Python 3.13 with its headers and `venv` (on Debian 13: `python3.13-dev` and `python3.13-venv`)
- git, curl, zip, unzip, tar and pkg-config
- the OpenCL driver of your GPU; without a GPU, see the note on PoCL below

On Ubuntu 24.04 with an NVIDIA GPU, these commands install all of it. Ubuntu 24.04 has no Python 3.13, so it comes from the [deadsnakes](https://launchpad.net/~deadsnakes/+archive/ubuntu/ppa) archive:

```bash
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt update
sudo apt install g++ cmake ninja-build git curl zip unzip tar pkg-config python3.13-dev python3.13-venv clinfo
sudo ubuntu-drivers install
```

Restart the PC after installing the driver. `clinfo -l` must then list your GPU.

Then build TurboLBM:

```bash
# vcpkg, once
git clone https://github.com/microsoft/vcpkg ~/vcpkg
~/vcpkg/bootstrap-vcpkg.sh

# a Python environment, once
python3.13 -m venv ~/turbolbm-venv
~/turbolbm-venv/bin/python -m pip install nanobind numpy

# TurboLBM
git clone https://github.com/sadegh1068/TurboLBM
cd TurboLBM
source ~/turbolbm-venv/bin/activate
export VCPKG_ROOT=~/vcpkg TURBOLBM_PYTHON_EXE=$(command -v python)
cmake --preset linux-release
cmake --build --preset linux-release
cmake --build --preset linux-release -t quick
```

The last command is the same quick check as on Windows. After it, `./build/linux-release/tests/l1/turbolbm_l1_devices` lists the OpenCL devices that TurboLBM finds. If `g++` is older than 13, name a newer one: `cmake --preset linux-release -DCMAKE_CXX_COMPILER=g++-13`.

<details>
<summary>Linux without a GPU: install PoCL 7 or newer</summary>

[PoCL](https://portablecl.org) runs OpenCL on the CPU. TurboLBM refuses versions older than 7, because they give wrong results or hang. Ubuntu 24.04 and Debian 13 ship older versions; there, install PoCL from conda-forge:

```bash
conda create -p ~/pocl --override-channels -c conda-forge pocl
sudo mkdir -p /etc/OpenCL/vendors
ls ~/pocl/lib/libpocl.so | sudo tee /etc/OpenCL/vendors/pocl.icd
```

</details>

If you don't have Python 3.13, build without the Python package: add `-DTURBOLBM_PYTHON=OFF` to the first `cmake` command (Windows and Linux). To change the solver itself, use the presets in [CONTRIBUTING.md](CONTRIBUTING.md), which also build all tests.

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

If you built TurboLBM yourself, first tell Python where the package is. In the `TurboLBM` folder, on Windows:

```powershell
$env:PYTHONPATH = "build\release\python"
```

or on Linux, where the last command is `python cavity.py`:

```bash
export PYTHONPATH=build/linux-release/python
```

It prints about -0.215. Ghia et al. (1982) published -0.211.

`devices="auto"` uses the first GPU, or the CPU if there is none. `"gpu"`, `"cpu"` or `"<platform>:<device>"` choose one. On Windows, `examples/live_window_demo.py` shows the 3D flow past a sphere in a live window.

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

In your own build, the program is `build\release\apps\turbolbm-run\turbolbm-run.exe` on Windows and `build/linux-release/apps/turbolbm-run/turbolbm-run` on Linux.

[ParaView](https://www.paraview.org) opens the `.vtkhdf` files in `output`. `turbolbm-run --help` lists the options, including restart from a checkpoint.

## Speed

Million lattice cell updates per second (MLUPS), with TRT collision in a periodic box:

| GPU | Lattice | Cells | 32-bit (`f32`) | 16-bit (`f16s`) |
|---|---|---|---|---|
| GeForce RTX 5050 | D3Q19 | 256^3 | 1881 | 3667 |
| GeForce RTX 5050 | D3Q27 | 256^3 | 1325 | 2604 |
| Quadro RTX 4000 | D3Q19 | 256^3 | 2394 | 4562 |
| Quadro RTX 4000 | D3Q27 | 256^3 | 1620 | 3387 |
| Quadro RTX 4000 | D2Q9 | 4096^2 | 5102 | 9547 |

These `f32` runs use 84 to 89 % of the memory bandwidth of the card, which is the limit for this method. The 16-bit storage halves the memory for the populations and is about twice as fast. Boundaries, other collision models and free surfaces change these numbers. [docs/BENCHMARKS.md](docs/BENCHMARKS.md) has more grids, the third storage format and the commands to repeat the runs.

## Accuracy

TurboLBM is compared with published data in 17 cases, from the lid-driven cavity to turbulent channel flow and a dam break. In 14 of them the median difference is below 2 %. The largest single difference is 19 %, for the height of the water column in the dam break, which is compared with an experiment.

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
| Grid refinement | 6 | 0.8 % | -7.2 % | lift fluctuation | Park et al. 1998 |
<!-- end -->

Finest grid of every case. A difference without a sign is an rms difference along a curve. The dam-break value is sensitive to rounding: repeated runs gave 14 to 20 %.

</details>

[docs/VALIDATION.md](docs/VALIDATION.md) has an animation, the figures, all differences and the sources for each case, and discusses the largest differences. To check a case on your own machine (this needs matplotlib, SciPy and Python 3.13, so `py -3.13` on Windows):

```bash
python benchmarks/validation/validate.py cavity2d
```

It draws the comparison and says PASS or FAIL. Without a GPU, add `--device cpu`.

## Questions and contributions

Ask questions in the [Discussions](https://github.com/sadegh1068/TurboLBM/discussions) and report bugs as an [issue](https://github.com/sadegh1068/TurboLBM/issues). Contributions are welcome: [CONTRIBUTING.md](CONTRIBUTING.md) explains the source folders, the tests and how to send a change, and some issues are marked as [good first issues](https://github.com/sadegh1068/TurboLBM/labels/good%20first%20issue). Results from other GPUs, or from Linux with a GPU, help a lot.

## How it was built

TurboLBM was written from scratch from a written specification and published papers, with much of the code produced by AI coding assistants under human review and an extensive test suite.

## License

MIT, see [LICENSE](LICENSE).
