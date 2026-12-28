import sys

import pytest

@pytest.fixture(scope="module")
def gfx(lb):
    from turbolbm import _turbolbm as e
    if not getattr(e, "graphics", False):
        pytest.skip("build without graphics (TURBOLBM_GRAPHICS=OFF)")
    if sys.platform != "win32":
        pytest.skip("the live window exists on Windows only")
    return lb
