import json
from pathlib import Path

import pytest

from refined_hydro_cases import CASES

PINNED = {k: v for k, v in json.loads((Path(__file__).resolve().parents[2] / "data" / "scalar_ref" / "refined_hydro_digests.json").read_text()).items() if not k.startswith("_")}

@pytest.mark.parametrize("key", sorted(PINNED))
def test_refined_hydro_matches_pre_change_build(lb, key):
    dev, case = key.split("_", 1)
    try:
        got = CASES[case](lb, dev)
    except lb.ConfigurationError as e:
        if "device" in str(e).lower():
            pytest.skip(f"device {dev}: {e}")
        raise
    assert got == PINNED[key]
