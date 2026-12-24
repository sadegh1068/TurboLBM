import importlib
import os
import re
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]

def _recorded_dll_dirs(pkg_dir):
    found = []
    paths = pkg_dir / "_paths.py"
    if paths.is_file():
        import importlib.util
        spec = importlib.util.spec_from_file_location("_turbolbm_paths_for_tests", paths)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        found += [Path(d) for d in getattr(mod, "dll_dirs", [])]
    root = os.environ.get("VCPKG_ROOT")
    if not found and root:
        found.append(Path(root) / "installed" / "x64-windows" / "bin")
    return found

def _find_python_dir():
    cands = []
    env = os.environ.get("TURBOLBM_BUILD_DIR")
    if env:
        cands.append(Path(env) / "python")
    cands += [_ROOT / "build" / "dev" / "python", _ROOT / "build" / "clang" / "python"]
    for c in cands:
        if (c / "turbolbm").is_dir():
            return c
    return None

def _wire():
    for p in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        if p and (Path(p) / "turbolbm").is_dir():
            pkg_dirs = [Path(p) / "turbolbm"]
            break
    else:
        d = _find_python_dir()
        if d is None:
            return
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
        pkg_dirs = [d / "turbolbm"]
    if hasattr(os, "add_dll_directory"):
        for d in pkg_dirs + _recorded_dll_dirs(pkg_dirs[0]):
            if d.is_dir():
                os.add_dll_directory(str(d))

_wire()

def pytest_configure(config):
    config.addinivalue_line("markers", "full: long physics or stress case, selected by `-m full` (ctest label phys-full)")

@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    """Skip a test that asks for a kind of device that this machine does not have, unless TURBOLBM_DEVICE asks for it."""
    try:
        return (yield)
    except ValueError as e:
        missing = re.search(r"ARCH-49: no (cpu|gpu) device among", str(e))
        if not missing or os.environ.get("TURBOLBM_DEVICE") == missing[1]:
            raise
        pytest.skip(f"no OpenCL driver for a {missing[1].upper()} on this machine")

@pytest.fixture(scope="session")
def device():
    return os.environ.get("TURBOLBM_DEVICE", "auto")

@pytest.fixture(scope="session")
def lb():
    return importlib.import_module("turbolbm")
