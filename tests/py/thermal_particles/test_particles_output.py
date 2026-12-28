import inspect

import h5py
import numpy as np
import pytest

from m4_helpers import out_dir

def make(lb, device, **kw):
    sim = lb.Simulation(shape=(16, 12, 1), lattice="D2Q9", collision=lb.SRT(viscosity=0.1), devices=device, health=False, modules=[lb.Particles(coupling="one_way", capacity=256)])
    sim.init("u", "0.03, 0.01*sin(2*pi*x/Nx)")
    return sim

def cloud(n):
    q = np.arange(n)
    return np.stack([2.0 + 0.25 * (q % 40), 2.0 + 0.5 * (q // 40 % 16), np.zeros(n)], axis=1)

def test_flush_default_and_range(lb, device, tmp_path):
    p = inspect.signature(lb.ParticlesOutput).parameters
    assert p["flush"].default == 1000
    for f in (100, 1000):
        sim = make(lb, device)
        sim.output.add(lb.ParticlesOutput(str(tmp_path / f"ok{f}"), particles="particles", attributes=("id",), every=1, flush=f))
        sim.finalize()
    for f in (0, 99, 1001, 5000):
        with pytest.raises((lb.ConfigurationError, ValueError), match="IO-26|flush"):
            sim = make(lb, device)
            sim.output.add(lb.ParticlesOutput(str(tmp_path / f"bad{f}"), particles="particles", attributes=("id",), every=1, flush=f))
            sim.finalize()

def test_a_sample_holds_the_positions_and_ids_of_the_handle(lb, device):
    d = out_dir("particles_output")
    sim = make(lb, device)
    sim.output.add(lb.ParticlesOutput(str(d), particles="particles", attributes=("id",), every=5, flush=100))
    h = sim.particles("particles")
    h.add(cloud(60))
    sim.run(50)
    files = sorted(d.glob("*_0000000050.vtkhdf"))
    assert len(files) == 1, f"no sample file of step 50 in {d}"
    with h5py.File(files[0], "r") as f:
        pts = np.asarray(f["VTKHDF/Points"])
        ids = np.asarray(f["VTKHDF/PointData/id"])
    assert np.array_equal(pts.astype(np.float32), np.asarray(h.positions(), dtype=np.float32))
    assert np.array_equal(ids.astype(np.int64), np.asarray(h.ids(), dtype=np.int64))
    first = sorted(d.glob("*_0000000005.vtkhdf"))
    assert len(first) == 1
    with h5py.File(first[0], "r") as f:
        assert not np.array_equal(np.asarray(f["VTKHDF/Points"]).astype(np.float32), pts.astype(np.float32))
    assert len(list(d.glob("*.vtkhdf"))) >= 10
