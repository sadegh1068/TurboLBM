# Contributing to TurboLBM

Thanks for helping. Bug reports, test cases, documentation fixes, ports to other platforms and new physics modules are all welcome.

## Reporting a bug

Open an issue with:

- what you ran (a short Python script or case file that reproduces the problem),
- what you expected and what happened (error text, or a plot of the wrong result),
- your OpenCL device and driver version (for example from `clinfo`), Windows version, and the commit you built.

## Getting set up

Follow the build steps in [README.md](README.md). Before you send a change, build it with both compilers and run the host tests:

```powershell
. .\tools\env.ps1
cmake --preset dev;   cmake --build --preset dev
cmake --preset clang; cmake --build --preset clang
ctest --test-dir build\dev   -L "^l0$" --output-on-failure
ctest --test-dir build\clang -L "^l0$" --output-on-failure
```

If you have a GPU, also run the device tiers on it:

```powershell
$env:TURBOLBM_TEST_DEVICE = "RTX"     # part of your device name
$env:TURBOLBM_DEVICE = "gpu"
ctest --test-dir build\dev -L "^(l1|l2|py)$" --output-on-failure
```

`l3` holds the longer physical validation cases; run it when you change collision, boundary or coupling code.

## Making a change

1. Open an issue first for anything larger than a small fix, so the approach can be agreed before you write it.
2. Fork the repository and work on a branch.
3. Add or update tests with every change. A bug fix comes with a test that fails without the fix.
4. Keep the pull request to one topic. Describe what changed and how you tested it (which presets, which tiers, which device).
5. If you changed collision, boundary, coupling or multiphysics code and have a GPU, run a benchmark that uses it, for example `python benchmarks/validation/validate.py cavity2d`. It compares the flow with published data and says FAIL if the result has moved. Without arguments it lists the cases.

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
