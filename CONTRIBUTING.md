# Contributing to TurboLBM

Thanks for helping. Bug reports, test cases, documentation fixes, ports to other platforms and new physics modules are all welcome.

## Reporting a bug

Use the [bug report](https://github.com/sadegh1068/TurboLBM/issues/new?template=bug_report.yml) form. It asks for:

- what you ran (a short Python script or case file that reproduces the problem),
- what you expected and what happened (error text, or a plot of the wrong result),
- the version of TurboLBM, your GPU and its driver version, and your operating system.

## Changes in Python, examples or documentation

You don't have to build TurboLBM for these. [Install the package](README.md#install) for Python 3.13 and clone your fork. With Matplotlib and SciPy installed too, the examples and validation scripts then run as they are.

If you changed the Python package itself (`python/turbolbm`), copy your files over the installed ones and run the Python API tests, which take a few minutes. In the folder of the repository, on Windows:

```powershell
py -3.13 -m pip install pytest h5py
copy python\turbolbm\*.py (py -3.13 -c "from importlib.util import find_spec; print(*find_spec('turbolbm').submodule_search_locations)")
py -3.13 -m pytest tests/py/api -q -m "not full"
```

On Linux, in the environment where you installed TurboLBM:

```bash
python -m pip install pytest h5py
cp python/turbolbm/*.py "$(python -c "from importlib.util import find_spec; print(*find_spec('turbolbm').submodule_search_locations)")"
python -m pytest tests/py/api -q -m "not full"
```

Use Python 3.13, because the package needs it and other versions can hide an error.

### Adding an example

The scripts in [examples](examples) show the style:

- One script of about one page. It needs only TurboLBM, NumPy and Matplotlib, uses `devices="auto"` and finishes within a few minutes on a GPU.
- The text at the top says which flow it is, what the script prints and draws, and where the published value comes from (authors, journal, year).
- The parameters come first, each with its meaning and unit, for example `D = 8    # diameter of the sphere, in cells`.
- It prints its result, next to a published value if there is one.
- It draws one picture with the name of the script, 1200 pixels wide, for example 6 inches with `dpi=200`. Put a copy into `docs/images/examples` and add the example to the table in the README.
- If it needs an input file such as a 3D model, let the script create it, or use one that may be shared freely and name its author and licence.

Write the printed output, the run time and your GPU or CPU into the pull request.

## Changes in the solver

Install the requirements in [docs/BUILD.md](docs/BUILD.md) and, for the Python tests, the packages `pytest matplotlib h5py vtk`. Then use the presets below instead of `release` or `linux-release`: they also build all tests, with debug information. Before you send a change, run the host tests and the quick check. On Linux:

```bash
cmake --preset linux-gcc; cmake --build --preset linux-gcc
ctest --test-dir build/linux-gcc -L "^(l0|quick)$" -j 4 --output-on-failure
```

On Windows, build with both compilers (the `clang` preset needs `clang-cl` from [LLVM](https://llvm.org)):

```powershell
. .\tools\env.ps1
cmake --preset dev;   cmake --build --preset dev
cmake --preset clang; cmake --build --preset clang
ctest --test-dir build\dev   -L "^(l0|quick)$" -j 4 --output-on-failure
ctest --test-dir build\clang -L "^(l0|quick)$" -j 4 --output-on-failure
```

The preset `nographics` is `dev` without the graphics component. On Linux, `linux-clang` builds with Clang, which needs the standard library of GCC 13 or newer.

If you changed the solver, also run the tests of that part:

| You changed | Add to `ctest --test-dir <build folder> -j 4 --output-on-failure` |
|---|---|
| collision, lattices, streaming, storage | `-R "l1_collision"` |
| boundary conditions, STL geometry | `-R "l1_boundary\|open_boundary_l1"` |
| forces, probes, statistics | `-R "l1_observe"` |
| checkpoint and restart | `-R "checkpoint\|m37b"` |
| the Python package | `-L "^py$"` |

You don't need to run the full suite: the maintainer runs it on a GPU before merging. It is `-L "^(l1|l2|py)$"`, plus `l3` for the longer physical validation cases.

The test labels:

| Label | Content | Device |
|---|---|---|
| `l0` | host-side unit tests | mostly none; a few use OpenCL |
| `quick` | short part of `l1`: devices, fields, checkpoints, multi-block runs, and a Taylor-Green vortex against the exact solution | OpenCL |
| `l1` | device unit tests and bit-identity checks | OpenCL |
| `l2` | properties, multi-block runs | OpenCL |
| `l3` | physical validation against reference solutions | OpenCL |
| `py` | Python front end | OpenCL |

Device tests run on the first usable GPU, or on the OpenCL CPU runtime if there is none. To choose another device, set `TURBOLBM_TEST_DEVICE` to part of its name (for example `RTX`) or to `cpu` for the C++ tests, and `TURBOLBM_DEVICE` to `gpu` or `cpu` for the Python tests.

The tests are slow on the first run, because every test program compiles its own kernels. Some tests outside the quick check need a CPU OpenCL driver even if you have a GPU. Without one they are skipped.

## What GitHub checks

GitHub builds every pull request on Ubuntu 24.04 with GCC 14 and Python 3.13. It runs the host tests, the quick check and the Python API tests on a CPU, which takes about 12 minutes. For your first pull request, the check starts after the maintainer has approved it. It does not cover Windows, Clang, graphics or GPUs.

## Where things are

| Path | Content |
|---|---|
| `src/base` | errors, 16-bit codecs, exact sums |
| `src/backend` | OpenCL devices, program cache |
| `src/domain` | block partitioning |
| `src/model` | module manifests, kernel assembler and code generators |
| `src/render` | optional in-situ graphics |
| `src/sim` | scheduler, driver, units, geometry, refinement, I/O, public API |
| `modules` | physics modules: a `module.toml` manifest and OpenCL fragments each |
| `include/turbolbm` | public C++ headers |
| `python` | nanobind extension and the `turbolbm` Python package |
| `apps/turbolbm-run` | command-line runner |
| `tests` | test tiers `l0` to `l3` and `py` |
| `bench` | benchmark harness |
| `benchmarks` | speed and accuracy benchmark scripts and their results |
| `examples` | short scripts for new users |
| `tools` | set-up script for Windows, package builder, plot scripts of the tests |
| `docs` | user guide, build instructions, validation and benchmark pages with their figures |

## Taking an issue

Issues marked [good first issue](https://github.com/sadegh1068/TurboLBM/labels/good%20first%20issue) name the files and say when the work is done. Write a comment on the issue before you start. It is then yours for two weeks, or longer if you ask, and nobody else will work on it.

You don't need a GPU for most of them. TurboLBM also runs on the CPU, with the Intel OpenCL runtime on Windows or PoCL on Linux.

## Making a change

1. Open an issue first for anything larger than a small fix, so the approach can be agreed before you write it.
2. Fork the repository and work on a branch.
3. Add or update tests with every change. A bug fix comes with a test that fails without the fix.
4. Keep the pull request to one topic. Describe what changed and how you tested it (which presets, which tiers, which device).
5. If you changed collision, boundary, coupling or multiphysics code and have a GPU, run a benchmark that uses it, for example `py -3.13 benchmarks/validation/validate.py cavity2d`. First [set `PYTHONPATH` to your build](docs/BUILD.md#use-your-build), otherwise it tests the installed package. It compares the flow with published data and says FAIL if the result has moved. Without arguments it lists the cases.

## Code rules

- **C++20** in namespace `turbolbm`; headers `.hpp`, sources `.cpp`; includes relative to `src/` (`#include "base/f16.hpp"`).
- **Layers:** `src/base` < `src/backend` < `src/domain` < `src/model` < `src/render` < `src/sim`. A layer may include only layers to its left.
- **Errors:** only `turbolbm::Error` (with an `ErrorKind`) crosses layer boundaries.
- **ASCII only:** no byte above 0x7F in any source, kernel or test file. MSVC reads sources in the system code page.
- **Line endings:** LF everywhere, CRLF only for `*.ps1` (enforced by `.gitattributes`).
- **No warnings:** both the `dev` (MSVC) and `clang` (clang-cl, warnings as errors) presets must build cleanly.
- **Dependencies:** OpenCL, HDF5, toml++, xxHash, doctest, nanobind and the standard library. Propose any new dependency in an issue first.
- **Comments:** keep them to a minimum. Prefer clear names and small functions; add a comment only where the code cannot say why (for example a driver workaround).
- **Paths:** never call `std::filesystem::path::string()` on arbitrary paths; use the `path` object or `u8string()`, so non-ASCII paths work.

## Kernel code

Kernels are OpenCL C fragments in `modules/`, assembled at run time with generated streaming and storage code.

- Each module is a folder with a `module.toml` manifest and `.clh` fragments. Fragments may only touch fields and parameters that the manifest declares; the assembler refuses undeclared accesses.
- Cell coordinates are `uint4` (fourth component 0). Do not pass 3-component vectors (`uint3`, `float3`) to generated helper functions, and mark generated helpers that take coordinates `__attribute__((always_inline))`. The Intel OpenCL CPU runtime fails on the alternatives.
- Several tests pin the assembled program text by hash, so that refactors cannot change kernels by accident. If your change alters kernel text on purpose, update those pinned values in the same pull request and say why in its description.

## Clean code origin

Contribute only code you wrote yourself or code whose license is compatible with MIT; name the source and its license in the pull request. Do not copy code from solvers whose license does not allow it.

## License

By contributing you agree that your contribution is licensed under the MIT license of this repository.
