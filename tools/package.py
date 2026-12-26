"""Build the release files in dist/. Windows: a zip with turbolbm-run and a wheel for Python 3.13. Linux: only the wheel.

On Windows, run it in PowerShell after `. .\\tools\\env.ps1`:  py -3.13 tools\\package.py
On Linux, run it in the container quay.io/pypa/manylinux_2_28_x86_64, so that the wheel works on other distributions; .github/workflows/package-linux.yml has the commands.
The preset "package" links the libraries and the Microsoft runtime into the files, so they need no DLL that Windows does not have. The script stops if a file needs another DLL or contains the path of the user folder or the name of the PC.
"""
import argparse
import base64
import hashlib
import importlib.metadata
import os
import re
import socket
import subprocess
import sys
import sysconfig
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "package"
DIST = ROOT / "dist"
WINDOWS = sys.platform == "win32"
PRESET, TRIPLET, PLATFORM = ("package", "x64-windows-static", "win_amd64") if WINDOWS else ("package-linux", "x64-linux", "linux_x86_64")
MANYLINUX = "manylinux_2_28_x86_64"
LIBRARIES = {"opencl": "OpenCL ICD loader and headers", "hdf5": "HDF5", "libaec": "libaec (szip)", "zlib": "zlib", "xxhash": "xxHash", "tomlplusplus": "toml++"}
URL = "https://github.com/sadegh1068/TurboLBM"

README_TXT = """TurboLBM {version} for Windows (64-bit)

turbolbm-run computes a flow from a text file. It needs Windows 10 or 11 and a
GPU driver with OpenCL 1.2 or newer. Without a GPU, install the Intel OpenCL
CPU runtime. Keep the folder "modules" next to turbolbm-run.exe.

Open this folder in PowerShell and run the example, a box with a moving lid:

    .\\turbolbm-run.exe cavity.toml

It writes .vtkhdf files to the folder "output". ParaView opens them.
".\\turbolbm-run.exe --help" lists the options.

Documentation and questions: {url}
"""

METADATA = """Metadata-Version: 2.4
Name: turbolbm
Version: {version}
Summary: Fluid simulation on the GPU with Python: lattice Boltzmann solver with STL import, grid refinement, turbulence and two-phase flow
License-Expression: MIT
License-File: LICENSE
License-File: THIRD_PARTY_LICENSES.txt
Project-URL: Source, {url}
Project-URL: Issues, {url}/issues
Project-URL: User guide, {url}/blob/main/docs/GUIDE.md
Project-URL: Validation, {url}/blob/main/docs/VALIDATION.md
Keywords: lattice Boltzmann,LBM,CFD,fluid dynamics,GPU,OpenCL,STL,grid refinement,LES,turbulence,free surface,multiphase flow
Classifier: Development Status :: 3 - Alpha
Classifier: Intended Audience :: Science/Research
Classifier: Operating System :: {system}
Classifier: Programming Language :: C++
Classifier: Programming Language :: Python :: 3.13
Classifier: Topic :: Scientific/Engineering :: Physics
Requires-Python: >=3.13
Requires-Dist: numpy
Description-Content-Type: text/markdown

TurboLBM simulates fluid flow on the GPU with the lattice Boltzmann method. You describe a case in a Python script; the solver assembles OpenCL kernels for exactly that case and runs them.

## Features

{features}

## Requirements

A GPU driver with OpenCL 1.2 or newer, or an OpenCL runtime for the CPU. Examples, validation and documentation: {url}
"""

WHEEL = f"Wheel-Version: 1.0\nGenerator: turbolbm tools/package.py\nRoot-Is-Purelib: false\nTag: cp313-cp313-{PLATFORM}\n"


def run(*cmd):
    print(">", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True)


def output(*cmd):
    return subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True, capture_output=True, text=True, encoding="utf-8").stdout


def version():
    return re.search(r"project\(turbolbm VERSION ([\d.]+)", (ROOT / "CMakeLists.txt").read_text("utf-8"))[1]


def features():
    section = re.search(r"^## Features\n+(.*?)\n+## ", (ROOT / "README.md").read_text("utf-8"), re.M | re.S)[1]
    return re.sub(r"\]\((?!https?://)", f"]({URL}/blob/main/", section)


def third_party_licenses(with_nanobind):
    parts = [(name, (BUILD / "vcpkg_installed" / TRIPLET / "share" / port / "copyright").read_text("utf-8")) for port, name in LIBRARIES.items()]
    if with_nanobind:
        import nanobind
        dist = importlib.metadata.distribution("nanobind")
        parts.append(("nanobind", next(f for f in dist.files if f.name == "LICENSE").read_text("utf-8")))
        header = (Path(nanobind.__file__).parent / "ext/robin_map/include/tsl/robin_map.h").read_text("utf-8")
        parts.append(("robin-map (part of nanobind)", "\n".join(line.lstrip(" *") for line in header[header.index("/**") + 3:header.index("*/")].splitlines())))
    text = "TurboLBM contains the following libraries.\n"
    for name, body in parts:
        text += f"\n{'=' * 78}\n{name}\n{'=' * 78}\n\n{body.strip()}\n"
    return text


def modules():
    return {name: (ROOT / name).read_bytes() for name in output("git", "ls-files", "modules").splitlines()}


def check_binary(path, allowed=()):
    """Stop if the file needs a DLL that is not part of Windows, or contains the path of the user folder or the name of the PC."""
    system = Path(os.environ["SystemRoot"]) / "System32"
    for dll in re.findall(r"^\s+(\S+\.dll)\s*$", output("dumpbin", "/nologo", "/dependents", path), re.M | re.I):
        if dll.lower() in allowed:
            continue
        if re.match(r"(msvcp|vcruntime|concrt|vcomp|opencl)", dll, re.I) or not (dll.lower().startswith("api-ms-win") or (system / dll).is_file()):
            sys.exit(f"{path.name} needs {dll}")
    data = path.read_bytes().lower().replace(b"\\", b"/")
    for private in (Path.home().as_posix(), socket.gethostname()):
        for encoding in ("utf-8", "utf-16-le"):
            if private.lower().encode(encoding) in data:
                sys.exit(f"{path.name} contains '{private}'")


def write_zip(path, files):
    path.unlink(missing_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, data in files.items():
            z.writestr(name, data)
    print(f"{path.relative_to(ROOT)}  {path.stat().st_size / 1e6:.1f} MB  sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=os.cpu_count(), help="parallel compile jobs")
    args = ap.parse_args()
    if sys.version_info[:2] != (3, 13):
        sys.exit("run this script with Python 3.13")
    v = version()
    run("cmake", "--preset", PRESET, f"-DPython_EXECUTABLE={Path(sys.executable).as_posix()}")
    run("cmake", "--build", "--preset", PRESET, "-j", args.jobs, "-t", "_turbolbm", *(["turbolbm-run"] if WINDOWS else []))
    DIST.mkdir(exist_ok=True)
    module = BUILD / "python" / "turbolbm" / f"_turbolbm{sysconfig.get_config_var('EXT_SUFFIX')}"
    if not WINDOWS:
        write_linux_wheel(v, module)
        return

    exe = BUILD / "apps" / "turbolbm-run" / "turbolbm-run.exe"
    check_binary(exe)
    check_binary(module, allowed={"python313.dll"})
    if output(exe, "--version").strip() != f"turbolbm-run {v}":
        sys.exit("turbolbm-run reports another version")

    license_text = (ROOT / "LICENSE").read_bytes()
    case = re.search(r"```toml\n(.*?)```", (ROOT / "README.md").read_text("utf-8"), re.S)[1]
    top = f"turbolbm-{v}-windows-x64"
    files = {"turbolbm-run.exe": exe.read_bytes(), "cavity.toml": case.encode(), "README.txt": README_TXT.format(version=v, url=URL).replace("\n", "\r\n").encode(),
             "LICENSE.txt": license_text, "THIRD_PARTY_LICENSES.txt": third_party_licenses(False).encode(), **modules()}
    write_zip(DIST / f"{top}.zip", {f"{top}/{name}": data for name, data in files.items()})
    write_wheel(DIST, v, module)


def write_linux_wheel(v, module):
    """Write the wheel to build/package and let auditwheel check that it needs only system libraries of manylinux_2_28. Stop if it had to add a library."""
    raw = write_wheel(BUILD, v, module)
    run("auditwheel", "repair", "--plat", MANYLINUX, "-w", DIST, raw)
    path = next(DIST.glob(f"turbolbm-{v}-cp313-cp313-*{MANYLINUX}*.whl"))
    with zipfile.ZipFile(path) as z:
        if added := [name for name in z.namelist() if ".libs/" in name]:
            sys.exit(f"auditwheel added {', '.join(added)}: link it into the module instead")
    print(f"{path.relative_to(ROOT)}  {path.stat().st_size / 1e6:.1f} MB  sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")


def write_wheel(folder, v, module):
    license_text = (ROOT / "LICENSE").read_bytes()
    info = f"turbolbm-{v}.dist-info"
    files = {f"turbolbm/{p.name}": p.read_bytes() for p in (ROOT / "python" / "turbolbm" / "__init__.py", ROOT / "python" / "turbolbm" / "_api.py", ROOT / "python" / "turbolbm" / "py.typed", module)}
    files |= {f"turbolbm/{name}": data for name, data in modules().items()}
    files |= {f"{info}/licenses/LICENSE": license_text, f"{info}/licenses/THIRD_PARTY_LICENSES.txt": third_party_licenses(True).encode(),
              f"{info}/METADATA": METADATA.format(version=v, url=URL, features=features(), system="Microsoft :: Windows" if WINDOWS else "POSIX :: Linux").encode(), f"{info}/WHEEL": WHEEL.encode()}
    record = "".join(f"{name},sha256={base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()},{len(data)}\n" for name, data in files.items())
    files[f"{info}/RECORD"] = (record + f"{info}/RECORD,,\n").encode()
    path = folder / f"turbolbm-{v}-cp313-cp313-{PLATFORM}.whl"
    write_zip(path, files)
    return path


if __name__ == "__main__":
    main()
