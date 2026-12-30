"""The set-up warning of refined runs with TRT (or the MRT preset trt) at low viscosity: once per run, for both limits, and silent for other collisions and without patches.
Viscosity 0.004 and u 0.08 with magic 3/16: 1/2 + magic/(3 nu) = 16.1 (limit 7), u sqrt(magic)/(3 nu) = 2.89 (limit 0.8)."""
import numpy as np
import pytest

COLLISIONS = {
    "trt": lambda lb, nu: lb.TRT(viscosity=nu),
    "trt_projected": lambda lb, nu: lb.TRT(viscosity=nu, projected=True),
    "mrt_trt": lambda lb, nu: lb.MRT(preset="trt", viscosity=nu),
}
OTHERS = {
    "srt": lambda lb, nu: lb.SRT(viscosity=nu),
    "rr": lambda lb, nu: lb.Regularised(viscosity=nu, sigma=1),
    "hrr": lambda lb, nu: lb.Regularised(viscosity=nu),
    "mrt_unity": lambda lb, nu: lb.MRT(preset="unity", viscosity=nu),
}


def make(lb, device, collision, u=0.08, patches="one"):
    sim = lb.Simulation(shape=(32, 32), lattice="D2Q9", collision=collision, devices=device)
    if u:
        sim.init("u", f"{u}, 0")
    if patches == "one":
        sim.add_refinement((8, 8), (24, 24))
    elif patches == "two":
        sim.add_refinement((4, 4), (12, 28))
        sim.add_refinement((20, 4), (28, 28))
    elif patches == "three levels":
        sim.add_refinement((8, 8), (24, 24), parent=sim.add_refinement((6, 6), (26, 26)))
    return sim


def odd(sim):
    return [w for w in sim.warnings() if "with refined patches and TRT" in w]


@pytest.mark.parametrize("name", COLLISIONS)
def test_warns_once_at_low_viscosity(lb, device, name):
    w = odd(make(lb, device, COLLISIONS[name](lb, 0.004)))
    assert len(w) == 1, w
    assert "= 16.125 (limit 7)" in w[0] and "= 2.88675 (limit 0.8)" in w[0] and "nu >= 0.181 U" in w[0] and "sigma = 1" in w[0], w


@pytest.mark.parametrize("name", COLLISIONS)
def test_each_condition_alone_and_the_limits(lb, device, name):
    c = COLLISIONS[name]
    assert len(odd(make(lb, device, c(lb, 0.0095), u=0))) == 1       # tau- 7.08, at rest
    assert odd(make(lb, device, c(lb, 0.0097), u=0)) == []           # tau- 6.94
    assert len(odd(make(lb, device, c(lb, 0.0265), u=0.15))) == 1    # K 0.817, tau- 2.86
    assert odd(make(lb, device, c(lb, 0.0275), u=0.15)) == []        # K 0.787


@pytest.mark.parametrize("name", COLLISIONS)
def test_silent_without_refinement(lb, device, name):
    assert odd(make(lb, device, COLLISIONS[name](lb, 0.004), patches=None)) == []


@pytest.mark.parametrize("name", OTHERS)
def test_other_collisions_are_silent(lb, device, name):
    assert odd(make(lb, device, OTHERS[name](lb, 0.004))) == []


@pytest.mark.parametrize("patches", ["two", "three levels"])
def test_one_warning_for_the_run_with_the_root_viscosity(lb, device, patches):
    w = odd(make(lb, device, lb.TRT(viscosity=0.004), patches=patches))
    assert len(w) == 1 and "with nu = 0.004," in w[0], w


def test_velocity_of_an_equilibrium_face_counts(lb, device):
    def run(u):
        sim = make(lb, device, lb.TRT(viscosity=0.02), u=0)
        sim.boundary("x-", lb.EquilibriumBoundary(1.0, (u, 0.0, 0.0)))
        sim.boundary("x+", lb.EquilibriumBoundary(1.0, (u, 0.0, 0.0)))
        return odd(sim)

    assert len(run(0.15)) == 1   # K 1.08
    assert run(0.05) == []


def test_magic_of_the_declaration_and_of_set_parameter(lb, device):
    assert odd(make(lb, device, lb.TRT(viscosity=0.011, magic=3 / 16), u=0.05)) == []    # tau- 6.2, K 0.66
    assert len(odd(make(lb, device, lb.TRT(viscosity=0.011, magic=1 / 4), u=0.05))) == 1   # tau- 8.1
    sim = make(lb, device, lb.TRT(viscosity=0.011), u=0.05)
    sim.set_parameter("trt_lambda", 0.25)   # before the setup
    w = odd(sim)
    assert len(w) == 1 and "Lambda = 0.25," in w[0], w


@pytest.mark.parametrize("name", COLLISIONS)
def test_restarted_run_warns_again(lb, device, name, tmp_path):
    sim = make(lb, device, COLLISIONS[name](lb, 0.02), u=0.15)   # K 1.08, tau- 3.6
    sim.checkpoint(tmp_path / "ck", every=10**9)
    sim.run(1)
    assert len(odd(sim)) == 1
    sim.write_checkpoint()
    del sim
    assert len(odd(lb.Simulation.restart(str(tmp_path / "ck")))) == 1


def test_velocity_inside_a_patch_counts(lb, device):
    """A jet narrower than a cell of the unrefined grid: only the patch sees its velocity."""
    sim = make(lb, device, lb.TRT(viscosity=0.02), u=0)
    sim.init("u", "0.15*exp(-25*(y - 15.75)*(y - 15.75)), 0")
    w = odd(sim)
    root, patch = (float(np.abs(np.asarray(sim.field("u", patch=p))).max()) for p in (0, 1))
    limit = 0.8 * 3 * 0.02 / 0.1875**0.5
    assert root < limit < patch, (root, limit, patch)
    assert len(w) == 1 and "u_max = 0.15 " in w[0], w
