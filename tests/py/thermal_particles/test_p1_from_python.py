import os

import numpy as np
import pytest

from m4_helpers import ROOT, build_dir, counter

STEPS = int(os.environ.get("TURBOLBM_P1_STEPS", "500"))

def p1_sample():
    z = np.load(ROOT / "tests" / "oracles" / "m49_samples.npz")
    i, s = z["p1_i"], z["p1_s"]
    assert i.shape == (1024, 3) and s.shape == (1024, 3), f"{i.shape} {s.shape} in m49_samples.npz"
    return i.astype(np.float64) + s.astype(np.float64)

def reference():
    for d in (build_dir() / "tests" / "l1" / "test-output" / "m4_10", build_dir() / "test-output" / "m4_10"):
        f, s = d / "p1_cpp_reference.csv", d / "p1_cpp_state.csv"
        if f.is_file() and s.is_file():
            break
    assert f.is_file() and s.is_file(), f"the C++ reference {f} is missing: run ctest -R turbolbm_thermal_particles_api_l1 (writes it to build/dev/tests/l1/test-output/m4_10) or turbolbm_thermal_particles_api_l1.exe --test-case='*P1 reference*' from build/dev first"
    rows = np.genfromtxt(f, delimiter=",", names=True, dtype=None, encoding=None)
    state = dict(zip(*[x.strip().split(",") for x in s.read_text().strip().splitlines()]))
    return rows, state

def ref_positions(rows):
    f32 = lambda h: float(np.frombuffer(np.uint32(int(h, 16)).tobytes(), dtype=np.float32)[0])
    return np.array([[int(r["ix"]) + f32(r["ox"]), int(r["iy"]) + f32(r["oy"]), int(r["iz"]) + f32(r["oz"])] for r in rows])

def same_positions(a, b):
    return np.array_equal(a, b) or np.array_equal(a.astype(np.float32), b.astype(np.float32))

def run_p1(lb, device, kernel="phi2", integrator="euler", blocks=(1, 1, 1), force_scale=1.0):
    sim = lb.Simulation(shape=(32, 32, 34), lattice="D3Q19", collision=lb.SRT(viscosity=0.1), storage="f32", devices=device, health=False, blocks=blocks,
                        modules=[lb.Particles(kernel=kernel, integrator=integrator, coupling="two_way", capacity=2048)])
    sim.add(lb.BodyForce((1e-5, 0.0, 0.0)))
    sim.boundary("z-", lb.Wall())
    sim.boundary("z+", lb.Wall())
    pos = p1_sample()
    h = sim.particles("particles")
    h.add(pos[:512], kind="force", force=np.tile([0.0, 0.0, -1e-5 * force_scale], (512, 1)))
    h.add(pos[512:], kind="tracer")
    sim.run(STEPS)
    return sim, h

@pytest.mark.parametrize("blocks", [(1, 1, 1), (2, 1, 1)], ids=["1 block", "2 blocks"])
def test_p1_small_row_bit_identical_to_the_cpp_run(lb, device, blocks):
    rows, state = reference()
    assert len(rows) == 1024 and int(state["steps"]) == STEPS
    sim, h = run_p1(lb, device, blocks=blocks)
    assert np.array_equal(np.asarray(h.ids(), dtype=np.int64), np.array([int(r["id"]) for r in rows]))
    pos = np.asarray(h.positions(), dtype=np.float64)
    assert same_positions(pos, ref_positions(rows)), f"{np.count_nonzero(np.any(pos != ref_positions(rows), axis=1))} particles differ from the C++ run"
    assert np.array_equal(np.asarray(h.active(), dtype=np.int64), np.array([int(r["active"]) for r in rows]))
    c = h.counters()
    assert int(counter(c, "next_id")) == int(state["next_id"])
    assert [int(v) for v in counter(c, "lost_count")] == [int(state["lost_walls"]), int(state["lost_faces"]), int(state["lost_outlets"])]
    assert [float(v) for v in counter(c, "lost_force")] == [float(state["lfx"]), float(state["lfy"]), float(state["lfz"])]

def test_p1_control_a_threefold_force_differs_from_the_cpp_run(lb, device):
    rows, _ = reference()
    sim, h = run_p1(lb, device, force_scale=3.0)
    assert not same_positions(np.asarray(h.positions(), dtype=np.float64), ref_positions(rows))
