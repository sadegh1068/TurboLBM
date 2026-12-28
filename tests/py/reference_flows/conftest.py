import os

import pytest

@pytest.fixture(scope="session")
def gate_device():
    return os.environ.get("TURBOLBM_DEVICE", "gpu")
