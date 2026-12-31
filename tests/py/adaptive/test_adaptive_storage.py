# sim.amr: a level gives the same bits stored as one grid and tile by tile.
import numpy as np
import pytest

CASES = {
    "trt": (lambda lb: lb.TRT(viscosity=0.01), None, "f32"),
    "f16s": (lambda lb: lb.TRT(viscosity=0.01), None, "f16s"),
    "sigma 0.9": (lambda lb: lb.Regularised(viscosity=0.01, sigma=0.9), None, "f32"),
    "sigma 0.9 with wale": (lambda lb: lb.Regularised(viscosity=0.01, sigma=0.9), ("wale", 0.5), "f32"),
}

def run(lb, device, what, wall):
    collision, subgrid, bits = CASES[what]
    sim = lb.Simulation(shape=(32, 32), lattice="D2Q9", collision=collision(lb), storage=bits, devices=device)
    if subgrid:
        sim.add(lb.Subgrid(*subgrid))
    if wall:
        sim.geometry.add(lb.Cylinder((21.3, 15.6, 0.0), 3.3, axis="z"), kind="wall")
    g = "exp(-0.5*(((x-12.8)/4.0)**2 + ((y-14.4)/4.0)**2))"
    sim.init("u", f"0.02 - 0.03*((y-14.4)/4.0)*{g}, 0.01 + 0.03*((x-12.8)/4.0)*{g}")
    sim.amr(levels=2, block=4, every=6, u_ref=0.05, refine=0.03, buffer=2, fill=False)
    state = {}
    for k, n in enumerate((5, 7, 1, 12)):   # across regrids, with reads between
        sim.run(n)
        for name in ("rho", "u"):
            state[k, name] = np.array(sim.field(name))
        for level in (1, 2):
            tiles, a = sim.amr_field("u", level)
            state[k, level, "tiles"], state[k, level, "u"] = np.array(tiles), np.array(a)
    info = sim.amr_info()
    assert info["regrids"] >= 1 and info["added"] > 0 and 0 < len(state[3, 1, "tiles"]) < 64, "test case"
    return state, [q["whole"] for q in info["levels"]]

@pytest.mark.parametrize("wall", [False, True])
@pytest.mark.parametrize("what", CASES)
def test_the_storage_does_not_change_the_result(lb, device, monkeypatch, what, wall):
    states = []
    for tiles in ("whole", "slots"):
        monkeypatch.setenv("TURBOLBM_AMR_TILES", tiles)
        state, stored = run(lb, device, what, wall)
        assert stored == [tiles == "whole"] * 2
        states.append(state)
    a, b = states
    assert all(np.isfinite(v).all() for v in a.values())
    assert [k for k in a if a[k].tobytes() != b[k].tobytes()] == []
