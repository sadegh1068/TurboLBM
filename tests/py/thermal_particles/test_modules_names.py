import numpy as np
import pytest

SMALL = dict(shape=(12, 10, 1), lattice="D2Q9")

def message_of(lb, device, modules):
    with pytest.raises(lb.ConfigurationError) as e:
        sim = lb.Simulation(devices=device, health=False, modules=modules, **SMALL)
        sim.finalize()
    return str(e.value)

def test_particles_name_is_a_default_particles(lb, device):
    a = lb.Simulation(devices=device, health=False, modules=["particles"], **SMALL)
    b = lb.Simulation(devices=device, health=False, modules=[lb.Particles()], **SMALL)
    for s in (a, b):
        s.init("u", "0.03, 0.01")
        s.particles("particles").add(np.array([[3.5, 4.0, 0.0], [6.25, 5.5, 0.0]]))
        s.run(5)
    assert np.array_equal(a.particles("particles").positions(), b.particles("particles").positions())
    assert list(a.particles("particles").ids()) == [0, 1]
    assert "particles.two_way" in a.describe() and "particles.two_way" in b.describe()
    c = lb.Simulation(devices=device, health=False, modules=[lb.Particles(name="dust")], **SMALL)
    with pytest.raises(ValueError, match="IO-29"):
        c.particles("particles")

def test_thermal_name_is_thermal_and_needs_alpha_or_tau_with_the_same_message(lb, device):
    by_name = message_of(lb, device, ["thermal"])
    by_object = message_of(lb, device, [lb.Thermal()])
    assert by_name == by_object, f"{by_name!r} against {by_object!r}"
    assert "alpha" in by_name and "tau" in by_name
    lb.Simulation(devices=device, health=False, modules=[lb.Thermal(tau=0.8)], **SMALL).finalize()

@pytest.mark.parametrize("bad", ["heating", "Thermal", ""], ids=repr)
def test_unknown_name_is_refused_naming_the_valid_names(lb, device, bad):
    with pytest.raises((lb.ConfigurationError, ValueError, TypeError)) as e:
        lb.Simulation(devices=device, health=False, modules=[bad], **SMALL)
    text = str(e.value)
    assert "particles" in text and "thermal" in text, text

def thermal(lb, device):
    sim = lb.Simulation(devices=device, health=False, modules=[lb.Thermal(tau=0.8, beta=0.2, gravity=(0.0, -0.01, 0.0))], **SMALL)
    sim.boundary("y-", lb.Wall(temperature=1.5))
    sim.boundary("y+", lb.Wall())
    sim.init("T", "1+0.2*sin(2*pi*x/Nx)*sin(pi*y/Ny)")
    return sim

def test_tau_and_alpha_after_finalisation_are_run_parameters(lb, device):
    cs2 = 1.0 / 3.0
    tau1 = 0.65

    def run(name, value):
        sim = thermal(lb, device)
        sim.run(10)
        if name is not None:
            sim.set_parameter(name, value)
        sim.run(10)
        return sim.fields["T"].host()

    oracle = run("tau_T", tau1)
    assert not np.array_equal(oracle, run(None, 0))
    assert np.array_equal(run("tau", tau1), oracle)
    assert np.array_equal(run("alpha", (tau1 - 0.5) * cs2), oracle)
