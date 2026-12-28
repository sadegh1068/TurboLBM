import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))

@pytest.fixture(scope="session")
def ext(lb):
    from turbolbm import _turbolbm as e
    if not hasattr(e, "graphics"):
        pytest.fail("interface missing: turbolbm._turbolbm.graphics")
    return e

@pytest.fixture(scope="session")
def gfx(lb, ext):
    if not ext.graphics:
        pytest.skip("build without graphics (TURBOLBM_GRAPHICS=OFF)")
    for n in ("Images", "Camera", "Window", "Motion"):
        if not hasattr(lb, n):
            pytest.fail(f"interface missing: lb.{n}")
    return lb

@pytest.fixture(scope="session")
def nog(lb, ext):
    if ext.graphics:
        pytest.skip("build with graphics")
    for n in ("Images", "Camera"):
        if not hasattr(lb, n):
            pytest.fail(f"interface missing: lb.{n}")
    return lb

@pytest.fixture(scope="session")
def raster():
    if not (ROOT / "src" / "render" / "raster" / "composite.hpp").is_file():
        pytest.fail("interface missing: (src/render/raster/composite.hpp)")

@pytest.fixture(scope="module")
def work(tmp_path_factory):
    return tmp_path_factory.mktemp("m67"), {}
