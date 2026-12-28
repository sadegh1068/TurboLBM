import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

PINNED = json.loads((Path(__file__).resolve().parents[2] / "data" / "ibb_ref" / "single_level_digests.json").read_text())

def run(lb, dev, lattice):
    if lattice == "D2Q9":
        sim = lb.Simulation(shape=(48, 32, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.04), storage="f32", devices=dev)
        sim.boundary("y-", lb.Wall())
        sim.boundary("y+", lb.Wall())
        body = sim.geometry.add(lb.Cylinder((16.3, 15.7, 0.0), 5.2, axis="z"), kind="wall", force=True, interpolated=True)
        sim.add(lb.BodyForce((2e-5, 0.0, 0.0)))
    else:
        sim = lb.Simulation(shape=(32, 24, 24), lattice="D3Q19", collision=lb.SRT(viscosity=0.05), storage="f32", devices=dev)
        sim.boundary("y-", lb.Wall())
        sim.boundary("y+", lb.Wall())
        body = sim.geometry.add(lb.Sphere((12.3, 11.6, 12.2), 4.7), kind="wall", force=True, interpolated=True)
        sim.init("u", "0.03, 0.002, 0.001")
    sim.run(300)
    out = {name: hashlib.sha256(np.ascontiguousarray(np.asarray(sim.fields[name].host())).tobytes()).hexdigest() for name in ("rho", "u")}
    f = sim.forces(body)
    out["force"] = [float(x).hex() for x in f["force"]]
    out["links"] = int(f["links"])
    return out

@pytest.mark.parametrize("key", sorted(PINNED))
def test_single_level_ibb_matches_pre_change_build(lb, key):
    dev, lattice = key.split("_")
    try:
        got = run(lb, dev, lattice)
    except lb.ConfigurationError as e:
        if "device" in str(e).lower():
            pytest.skip(f"device {dev}: {e}")
        raise
    assert got == PINNED[key]
