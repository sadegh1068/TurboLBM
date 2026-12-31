"""A short run with sim.amr on every device that the API tests use."""
import numpy as np
import pytest

lb = pytest.importorskip("turbolbm")

def shear(n, amr, device):
    """Two thin shear layers in a periodic box, n cells per side, at the time that 64 cells reach in 160 steps."""
    u = 0.05
    sim = lb.Simulation(shape=(n, n), lattice="D2Q9", collision=lb.Regularised(viscosity=0.005 * n / 64), devices=device)
    y = f"((y + 0.5)/{n})"
    sim.init("u", f"{u}*where({y} < 0.5, tanh(80*({y} - 0.25)), tanh(80*(0.75 - {y}))), {0.05 * u}*sin(2*pi*(x + 0.5)/{n})")
    if amr:
        sim.amr(levels=1, block=8, u_ref=u, refine=0.05, buffer=1, fill=False)
    sim.run(160 * n // 64)
    return sim

def test_tiles_follow_the_layers(device):
    sim, fine, coarse = shear(64, True, device), shear(128, False, device), shear(64, False, device)
    rows = set(sim.amr_tiles(1)[:, 1].tolist())
    assert {1, 2, 5, 6} <= rows and len(sim.amr_tiles(1)) < 64        # the layers lie at 16 and 48 cells; a part of the blocks stays coarse
    exact = np.squeeze(np.asarray(fine.field("u"), dtype=float)).reshape(64, 2, 64, 2, 2).mean(axis=(1, 3))
    error = [np.sqrt(np.mean((np.squeeze(np.asarray(s.field("u"), dtype=float)) - exact) ** 2)) for s in (sim, coarse)]
    print("error with and without tiles", error)
    assert error[0] < 0.25 * error[1]
    assert abs(float(np.mean(sim.field("rho"))) - 1.0) < 1e-5
