# TurboLBM

TurboLBM is a lattice Boltzmann solver for GPUs. The core is C++20, the compute kernels are OpenCL C assembled at run time from physics modules, and a Python package drives simulations from scripts.

Status: early and under active development. It is developed and tested on Windows with NVIDIA GPUs. Linux support is experimental: the solver builds without the graphics component and passes the host tests, but it has not been run on a GPU there yet. The Python API may still change.

## Features

- **Lattices:** D2Q9, D3Q15, D3Q19, D3Q27.
- **Collision models:** SRT (BGK), TRT, MRT (D2Q9, D3Q15, D3Q19), regularised and hybrid recursive regularised, cumulant (D3Q27, D3Q19).
- **Turbulence:** Smagorinsky and WALE subgrid models, synthetic turbulence inflow.
- **Boundaries:** walls, moving walls, interpolated bounce-back for curved walls, velocity inlet, pressure outlet, outflow, equilibrium, characteristic and regularised open boundaries, free slip, periodic, sponge layers.
- **Geometry:** spheres, boxes, cylinders, cones, tori, half-spaces and triangle meshes (STL, OBJ), with boolean combinations; moving bodies and force on bodies.
- **Multiphysics:** free surface with surface tension, two-phase phase-field model, thermal flow (D2Q5, D3Q7), tracer and two-way coupled particles.
- **Grid refinement:** nested refined patches.
- **Storage:** 32-bit populations, or 16-bit compressed storage to halve memory.
- **Output:** fields, probes, plane samples, running statistics, checkpoints and restart (HDF5).
- **Graphics (optional):** in-situ images (raster and ray-traced free surface), slices, Q-criterion surfaces, and a live window on Windows.

## Requirements

- Windows 10 or 11, x64: Visual Studio 2022 with the "Desktop development with C++" workload (MSVC, CMake and Ninja come with it). LLVM `clang-cl` is optional (second compiler, used by the `clang` preset).
- Linux, x64 (experimental): GCC 13 or newer, or Clang with the GCC 13 (or newer) standard library, since the code uses `std::format`. Also CMake 3.25 or newer, Ninja, git, curl, zip, unzip, tar and pkg-config.
- [vcpkg](https://github.com/microsoft/vcpkg), with the `VCPKG_ROOT` environment variable pointing to it. Dependencies (OpenCL, HDF5, toml++, xxHash, doctest) are installed automatically from `vcpkg.json` on the first configure.
- Python 3.13 with `pip install nanobind numpy pytest` (for the Python package and its tests).
- A GPU with an OpenCL 1.2 or newer driver (kernels are compiled as OpenCL C 1.2). Tested on NVIDIA GeForce RTX 5050 and Quadro RTX 4000. The Intel OpenCL CPU runtime also works and is used by some tests.

## Build

### Windows

In PowerShell, from the repository root:

```powershell
. .\tools\env.ps1
cmake --preset dev
cmake --build --preset dev
```

`tools\env.ps1` finds Visual Studio, sets `VCPKG_ROOT` if it is not set, and picks Python 3.13 for the build (override with `TURBOLBM_PYTHON_EXE`). Other presets: `release` (optimised), `clang` (clang-cl, warnings as errors), `nographics` (solver without the graphics component).

### Linux (experimental)

Install vcpkg once:

```bash
git clone https://github.com/microsoft/vcpkg ~/vcpkg
~/vcpkg/bootstrap-vcpkg.sh
```

Then, from the repository root:

```bash
export VCPKG_ROOT=~/vcpkg
export TURBOLBM_PYTHON_EXE=$(command -v python3.13)
cmake --preset linux-gcc
cmake --build --preset linux-gcc
ctest --test-dir build/linux-gcc -L "^l0$" --output-on-failure
```

For Clang, use the `linux-clang` preset instead. Both presets build without the graphics component.

- If `g++` is older than 13, name a newer one when configuring: `cmake --preset linux-gcc -DCMAKE_CXX_COMPILER=g++-13`.
- Some host tests open an OpenCL device. Without a GPU driver, install a CPU one such as [PoCL](https://portablecl.org).
- Without Python 3.13, skip the Python package: add `-DTURBOLBM_PYTHON=OFF` to the configure command.
- In the commands below, replace `build\dev` with `build/linux-gcc`, and set the Python path with `export PYTHONPATH=build/linux-gcc/python`.

## Quick start (Python)

Add the built package to the Python path:

```powershell
$env:PYTHONPATH = "build\dev\python"
```

A lid-driven cavity in 2D:

```python
import turbolbm as lb

n = 128
sim = lb.Simulation(shape=(n, n, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.02), devices="auto")
sim.boundary("x-", lb.Wall())
sim.boundary("x+", lb.Wall())
sim.boundary("y-", lb.Wall())
sim.boundary("y+", lb.MovingWall((0.1, 0.0, 0.0)))

sim.run(20000)
u = sim.fields["u"].host()      # numpy array, shape (n, n, 1, 2)
print(u[n // 2, :, 0, 0])       # x velocity along the vertical centre line
```

`devices="auto"` uses the first GPU; `"gpu"`, `"cpu"` or `"<platform>:<device>"` select one explicitly. `examples/live_window_demo.py` runs 3D flow past a sphere in a live window.

## Command-line runner

Cases can also be described in a TOML file and run with `turbolbm-run`:

```toml
[simulation]
shape = [34, 34]
lattice = "D2Q9"
devices = "auto"
steps = 200

[simulation.collision]
kind = "TRT"
viscosity = 0.032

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
```

```powershell
build\dev\apps\turbolbm-run\turbolbm-run.exe cavity.toml --steps 1000
```

`turbolbm-run --help` lists the options, including restart from a checkpoint.

## Benchmarks

Measured on an NVIDIA Quadro RTX 4000 (8 GB, driver 621.14) unless noted otherwise. The scripts are in `benchmarks/`, the data in `benchmarks/results/` and the figures in `docs/images/`.

**Speed.** TRT collision on a periodic box, median of 5 timed runs, in MLUPS (million lattice cell updates per second):

| Lattice, grid | f32 | f16s | f16c |
|---|---|---|---|
| D2Q9, 4096^2 | 5102 | 9547 | 6404 |
| D3Q19, 256^3 | 2394 | 4562 | 1913 |
| D3Q27, 256^3 | 1620 | 3387 | 1294 |

`f16s` stores populations in 16 bits and runs 1.5 to 2.1 times faster than `f32`. `f16c` is a compressed 16-bit format converted in software and is not faster on this GPU. The `f32` cases move 84 to 88 % of the card's peak memory bandwidth; the GPU ran at reduced clocks (thermal limit) during the measurement.

![Throughput](docs/images/speed.png)

The 3D cases on an NVIDIA GeForce RTX 5050 (desktop, 8 GB, driver 617.14), same benchmark, 256^3 cells:

| Lattice | Storage | MLUPS | Memory traffic | Share of peak bandwidth |
|---|---|---|---|---|
| D3Q19 | f32 | 1881 | 286 GB/s | 89 % |
| D3Q19 | f16s | 3667 | 279 GB/s | 87 % |
| D3Q27 | f32 | 1325 | 286 GB/s | 89 % |
| D3Q27 | f16s | 2604 | 281 GB/s | 88 % |

Memory traffic counts one read and one write of every population per cell and step. The share is relative to the card's peak of 320 GB/s (128-bit bus, 20 Gbit/s per pin). Other collision models, boundaries and free-surface flow change these numbers.

```powershell
python benchmarks\speed.py --device gpu --lattices D3Q19,D3Q27 --sizes3d 256 --storages f32,f16s --no-extra --out benchmarks\results\speed_rtx5050.csv
```

**Accuracy.**

- 2D lid-driven cavity against Ghia et al. (1982): largest deviation 0.0085 of the lid velocity at Re = 100 (256^2) and 0.0168 at Re = 1000 (512^2).
- Second-order convergence against exact solutions: 2D Taylor-Green vortex (observed order 2.04), 3D ABC (Beltrami) flow (2.04) and a body-force-driven square duct (2.13).

![Lid-driven cavity against Ghia et al.](docs/images/cavity_ghia.png)

![Spatial convergence](docs/images/convergence.png)

![Lid-driven cavity: speed with streamlines and vorticity](docs/images/cavity_fields.png)

The cavity fields at Re = 100 and 1000 show the primary vortex and the two corner eddies; the vorticity is clipped at 16 lid velocities per cavity width.

**Validation.** 16 standard cases are compared with published data: cavities, a backward-facing step, cylinders and a sphere, vortices at a wall, natural and Rayleigh-Benard convection, the Taylor-Green vortex, turbulent channel flow, bubbles, waves, a Rayleigh-Taylor instability and a dam break. A 17th case compares nested refined patches with a uniform fine grid. [docs/VALIDATION.md](docs/VALIDATION.md) has the figures, the deviations, the sources and the commands; the scripts and reference data are in `benchmarks/validation/`.

![Details of 16 validation cases](docs/images/validation/overview.png)

**Fields.** Flow past a sphere at Re = 300 (diameter 32 cells, TRT collision, box of 12 x 7.5 x 7.5 diameters), Q-criterion surface coloured by velocity magnitude at one instant of the periodic wake. The wake sheds with a Strouhal number of 0.136 and a mean drag coefficient of 0.709; the lateral force has a steady one-sided part and an oscillation of 0.04 peak to peak (`docs/images/sphere_force.png`).

![Flow past a sphere](docs/images/sphere_q.png)

Other field figures (Taylor-Green vorticity, duct cross-section, ABC isosurface) are in `docs/images/`.

To rerun them (the plots need `pip install matplotlib`; the field figures also need `pip install pyvista`):

```powershell
python benchmarks\speed.py --device gpu
python benchmarks\accuracy_2d.py --device gpu --dump-fields benchmarks\fields
python benchmarks\accuracy_3d.py --device gpu --dump-fields benchmarks\fields
python benchmarks\sphere.py --device gpu
python benchmarks\plot.py
python benchmarks\plot_fields.py
```

## Tests

```powershell
ctest --test-dir build\dev -L "^l0$" --output-on-failure
```

| Label | Content | Device |
|---|---|---|
| `l0` | host-side unit tests | none |
| `l1` | device unit tests and bit-identity checks | OpenCL |
| `l2` | properties, multi-block runs | OpenCL |
| `l3` | physical validation against reference solutions | OpenCL |
| `py` | Python front end | OpenCL |

Device tests run on the OpenCL CPU runtime unless you choose a device: set `TURBOLBM_TEST_DEVICE` to part of the device name (for example `RTX`) for the C++ tests, and `TURBOLBM_DEVICE=gpu` for the Python tests.

## Repository layout

| Path | Content |
|---|---|
| `src/base` | errors, 16-bit codecs, exact sums |
| `src/backend` | OpenCL devices, program cache |
| `src/domain` | block partitioning |
| `src/model` | module manifests, kernel assembler and code generators |
| `src/render` | optional in-situ graphics |
| `src/sim` | scheduler, driver, units, geometry, refinement, I/O, public API |
| `modules` | physics modules: a `module.toml` manifest and OpenCL fragments each |
| `python` | nanobind extension and the `turbolbm` Python package |
| `apps/turbolbm-run` | command-line runner |
| `tests` | test tiers `l0` to `l3` and `py` |
| `bench` | benchmark harness |
| `benchmarks` | speed and accuracy benchmark scripts and their results |
| `docs/images` | figures used in this README |

Each `src` layer depends only on the `src` layers listed above it.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for how to build, test and submit changes.

## How it was built

TurboLBM was written from scratch from a written specification and published papers, with much of the code produced by AI coding assistants under human review and an extensive test suite.

## License

MIT, see [LICENSE](LICENSE).
