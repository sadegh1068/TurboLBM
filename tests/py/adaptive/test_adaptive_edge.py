# Regularised with sigma below 1 at the edge of a refined region: a laminar wave gains no momentum there, with tiles as with a static patch.
import numpy as np
import pytest

def wave_gain(lb, device, sigma, tiles, steps=1000):
    """A laminar shear wave u = U sin(k (y - 7.5)) decays through a refined slab whose lower edge lies where the shear stress is largest. Its momentum is zero and stays zero, unless the two sides of an edge
    carry different stresses. Returns the momentum gained, in % of the viscous stress at the edge."""
    n, nu, amp, k = 32, 5e-4, 0.02, 2 * np.pi / 32
    sim = lb.Simulation(shape=(8, n, 8), lattice="D3Q19", collision=lb.Regularised(viscosity=nu, sigma=sigma), devices=device)
    sim.init("u", f"{amp}*sin({k}*(y - 7.5)), 0, 0")
    if tiles:
        sim.amr(levels=1, block=4, every=100000, u_ref=amp, refine=1e-7, coarsen=1e-8, buffer=1, region=((0, 8, 0), (8, 16, 8)), fill=False)
    else:
        sim.add_refinement((0, 8, 0), (8, 16, 8))

    def state():
        root = np.array(sim.field("u"), dtype=float).reshape(8, n, 8, 3)[..., 0]
        if tiles:
            ids, a = sim.amr_field("u", 1)
            assert sorted(map(tuple, np.array(ids))) == [(x, y, z) for x in (0, 1) for y in (2, 3) for z in (0, 1)]   # the slab and nothing else
            fine = np.zeros((16, 2 * n, 16))
            for (x, y, z), v in zip(np.array(ids), np.array(a, dtype=float)):
                fine[8 * x:8 * x + 8, 8 * y:8 * y + 8, 8 * z:8 * z + 8] = v[..., 0]
            fine = fine[:, 16:32]
        else:
            fine = np.array(sim.field("u", patch=1), dtype=float).reshape(16, 16, 16, 3)[..., 0]
        return root.sum() - root[:, 8:16].sum() + fine.sum() / 8

    sim.run(400)
    before = state()
    sim.run(steps)
    after = state()
    stress = nu * k * amp * np.exp(-nu * k * k * (400 + steps / 2))
    return 100 * (after - before) / steps / (64 * stress)

@pytest.mark.filterwarnings("ignore:.*buffer.*")
@pytest.mark.parametrize("tiles", [False, True])
def test_wave_gains_no_momentum_at_the_edge(lb, device, tiles):
    """With sigma = 1 in the cells beside the edge the wave of sigma 0.9 gains between -3.2 and 0 % of the viscous stress (17 % without the rule); sigma = 1 everywhere: below 0.5 %."""
    gain = {}
    for sigma in (1.0, 0.9, 0.8):
        gain[sigma] = wave_gain(lb, device, sigma, tiles)
    print(gain)
    assert abs(gain[1.0]) < 0.5
    assert -3.2 <= gain[0.9] <= 0.0
    assert -5.0 <= gain[0.8] <= 0.0
