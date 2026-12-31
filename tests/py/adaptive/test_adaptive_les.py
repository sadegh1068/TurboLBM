# set_parameter("les_cs") with refinement: the Smagorinsky constant is in the text of the transfer kernels, so it has to reach the couplers of the levels too, not the drivers alone.
import numpy as np
import pytest

U = 0.08
NU = 0.002

def make(lb, device, refinement, cs):
    """A doubly periodic shear layer with Smagorinsky: `refinement` is a static patch or adaptive tiles."""
    sim = lb.Simulation(shape=(32, 32), lattice="D2Q9", collision=lb.Regularised(viscosity=NU, sigma=1.0), storage="f32", devices=device)
    sim.add(lb.Subgrid("smagorinsky", cs))
    sim.init("u", f"{U}*tanh((0.25 - abs((y + 0.5)/32 - 0.5))*30), 0.04*{U}*sin(6.2831853*(x + 0.5)/32)")
    if refinement == "patch":
        sim.add_refinement((8, 4), (24, 20))
    else:
        sim.amr(levels=2, block=4, buffer=2, u_ref=U, refine=0.1, every=10, max_tiles=10**6, fill=False)
    return sim

def state(sim, refinement):
    if refinement == "patch":
        return [np.asarray(sim.field(n, p)).tobytes() for p in (0, 1) for n in ("u", "rho")]
    out = [np.asarray(sim.field(n)).tobytes() for n in ("u", "rho")]
    for level in (1, 2):
        tiles, u = sim.amr_field("u", level)
        assert len(tiles) > 0, "test case: a level without a tile"
        out += [np.asarray(tiles).tobytes(), np.asarray(u).tobytes()]
    return out

@pytest.mark.parametrize("refinement", ["patch", "tiles"])
def test_les_cs_set_ahead_of_the_run_is_the_declared_one(lb, device, refinement):
    declared, other = make(lb, device, refinement, 0.17), make(lb, device, refinement, 0.10)
    set_later = make(lb, device, refinement, 0.10)
    set_later.set_parameter("les_cs", 0.17)
    for s in (declared, other, set_later):
        s.run(30)
    assert state(declared, refinement) != state(other, refinement), "test case: the constant has no effect"
    assert state(declared, refinement) == state(set_later, refinement)

@pytest.mark.parametrize("refinement", ["patch", "tiles"])
def test_les_cs_set_during_the_run(lb, device, refinement):
    # one history of the constant (0.10 for 20 steps, then 0.17) from two declarations
    sim = make(lb, device, refinement, 0.10)
    sim.run(20)
    sim.set_parameter("les_cs", 0.17)
    sim.run(20)
    other = make(lb, device, refinement, 0.17)
    other.set_parameter("les_cs", 0.10)
    other.run(20)
    other.set_parameter("les_cs", 0.17)
    other.run(20)
    assert state(sim, refinement) == state(other, refinement)
