# Build TurboLBM from source

You need this if you want to change the solver, or to run case files with `turbolbm-run` on Linux. Otherwise install the released package on [Windows](../README.md#install-on-windows) or [Linux](../README.md#linux-experimental).

## Windows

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

## Linux (experimental)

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

[PoCL](https://portablecl.org) runs OpenCL on the CPU. TurboLBM refuses versions older than 7, because they give wrong results or hang. Ubuntu 24.04 and Debian 13 ship older versions; there, install PoCL from conda-forge. You need [conda](https://conda-forge.org/download/) for that:

```bash
conda create -p ~/pocl --override-channels -c conda-forge pocl
sudo mkdir -p /etc/OpenCL/vendors
ls ~/pocl/lib/libpocl.so | sudo tee /etc/OpenCL/vendors/pocl.icd
```

</details>

## Without Python, or with all tests

If you don't have Python 3.13, build without the Python package: add `-DTURBOLBM_PYTHON=OFF` to the first `cmake` command (Windows and Linux). To change the solver itself, use the presets in [CONTRIBUTING.md](../CONTRIBUTING.md), which also build all tests.

## Use your build

The [quick start](../README.md#quick-start) works with your own build too. First tell Python where the package is. In the `TurboLBM` folder, on Windows:

```powershell
$env:PYTHONPATH = "build\release\python"
```

or on Linux:

```bash
export PYTHONPATH=build/linux-release/python
```

The program for case files is `build\release\apps\turbolbm-run\turbolbm-run.exe` on Windows and `build/linux-release/apps/turbolbm-run/turbolbm-run` on Linux.
