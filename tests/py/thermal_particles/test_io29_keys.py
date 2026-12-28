import inspect

import numpy as np
import pytest

from m4_helpers import counter, thermal_sim

SMALL = dict(shape=(12, 10, 1), lattice="D2Q9")

def finalise(lb, device, modules, setup=None, **kw):
    sim = lb.Simulation(devices=device, health=False, modules=modules, **SMALL, **kw)
    if setup:
        setup(sim)
    sim.finalize()
    return sim

def test_signatures_follow_the_key_table(lb):
    t = inspect.signature(lb.Thermal).parameters
    assert list(t) == ["alpha", "tau", "beta", "gravity", "T0", "T_ref", "storage"]
    assert (t["alpha"].default, t["tau"].default, t["beta"].default, tuple(t["gravity"].default), t["T0"].default, t["T_ref"].default, t["storage"].default) == (None, None, 0.0, (0, 0, 0), 1.0, None, None)
    p = inspect.signature(lb.Particles).parameters
    assert list(p) == ["name", "kernel", "integrator", "coupling", "capacity"]
    assert [p[k].default for k in p] == ["particles", "phi2", "euler", "two_way", 0]
    assert list(inspect.signature(lb.Wall).parameters) == ["temperature"] and inspect.signature(lb.Wall).parameters["temperature"].default is None
    assert list(inspect.signature(lb.MovingWall).parameters) == ["velocity", "temperature"]
    assert list(inspect.signature(lb.VelocityInlet).parameters) == ["velocity", "temperature"]
    assert list(inspect.signature(lb.EquilibriumBoundary).parameters) == ["density", "velocity", "temperature"]
    from turbolbm import _api
    g = inspect.signature(_api._Geometry.add).parameters
    assert {"temperature", "velocity", "motion"} <= set(g)

@pytest.mark.parametrize("kw", [dict(alpha=0.075), dict(tau=0.8), dict(tau=0.8, beta=0.2), dict(tau=0.8, gravity=(0.0, -0.01, 0.0)), dict(tau=0.8, T0=1.2), dict(tau=0.8, T0=1.2, T_ref=1.1),
                                dict(tau=0.8, storage="f32")], ids=str)
def test_thermal_keys_accepted(lb, device, kw):
    sim = finalise(lb, device, [lb.Thermal(**kw)])
    sim.run(2)
    assert sim.fields["T"].host().shape == (12, 10, 1)

@pytest.mark.parametrize("kernel", ["phi2", "phi3", "phi4", "phi4c"])
@pytest.mark.parametrize("integrator", ["euler", "adams_bashforth"])
@pytest.mark.parametrize("coupling", ["one_way", "two_way"])
def test_particles_keys_accepted(lb, device, kernel, integrator, coupling):
    sim = finalise(lb, device, [lb.Particles(kernel=kernel, integrator=integrator, coupling=coupling, capacity=128)])
    h = sim.particles("particles")
    h.add(np.array([[3.5, 4.0, 0.0], [6.25, 5.5, 0.0]]))
    sim.run(2)
    assert list(h.ids()) == [0, 1]

def test_particles_name_and_capacity_zero(lb, device):
    sim = finalise(lb, device, [lb.Particles(name="dust", capacity=0)])
    sim.particles("dust").add(np.array([[3.5, 4.0, 0.0]]))
    assert list(sim.particles("dust").ids()) == [0]

def test_temperature_keys_accepted(lb, device):
    def decl(sim):
        sim.boundary("y-", lb.Wall(temperature=1.4))
        sim.boundary("y+", lb.MovingWall((0.01, 0.0, 0.0), temperature=1.1))
        sim.boundary("x-", lb.VelocityInlet((0.02, 0.0, 0.0), temperature=1.2))
        sim.boundary("x+", lb.EquilibriumBoundary(1.0, (0.02, 0.0, 0.0), 1.2))
        sim.geometry.add(lb.Box((5.5, 4.5, -1.0), (6.5, 5.5, 1.0)), kind="wall", temperature=1.5)
    sim = finalise(lb, device, [lb.Thermal(tau=0.8)], decl)
    T = sim.fields["T"].host()[..., 0]
    assert T[6, 5] == np.float32(1.5)
    assert T[5, 5] != np.float32(1.5)
    assert T[6, 0] == np.float32(1.4)

def test_particle_creation_keys(lb, device):
    sim = finalise(lb, device, [lb.Particles(coupling="one_way")])
    h = sim.particles("particles")
    h.add(np.array([[3.5, 4.0, 0.0]]), kind="tracer")
    h.add(np.array([[5.5, 4.0, 0.0]]), kind="force", force=np.array([[0.0, 1e-6, 0.0]]))
    h.add(np.array([[0.2, 0.2, 0.0]]), kind="tracer", si=False)
    h.set_force([1], np.array([[0.0, 2e-6, 0.0]]))
    assert list(h.ids()) == [0, 1, 2]
    assert len(h.positions()) == 3 and len(h.active()) == 3
    c = h.counters()
    for name in ("lost_count", "lost_force", "next_id"):
        counter(c, name)
    assert counter(c, "next_id") == 3

@pytest.mark.parametrize("make", [lambda lb: lb.Thermal(tau=0.8, betaa=1), lambda lb: lb.Particles(kernels="phi2"), lambda lb: lb.Wall(temp=1.0),
                                  lambda lb: lb.MovingWall((0, 0, 0), temp=1.0), lambda lb: lb.VelocityInlet((0, 0, 0), tempera=1.0), lambda lb: lb.EquilibriumBoundary(1.0, (0, 0, 0), 1.0, extra=1)], ids=str)
def test_unknown_key_is_refused(lb, make):
    with pytest.raises(TypeError):
        make(lb)

def test_unknown_key_of_geometry_and_particles_add(lb, device):
    sim = finalise(lb, device, [lb.Thermal(tau=0.8), lb.Particles()])
    with pytest.raises(TypeError):
        sim.geometry.add(lb.Box((1, 1, 0), (2, 2, 0)), kind="wall", temp=1.0)
    with pytest.raises(TypeError):
        sim.particles("particles").add(np.zeros((1, 3)), colour="red")

@pytest.mark.parametrize("kw, req", [(dict(alpha=0.1, tau=0.8), "IO-29|EXT-18"), (dict(), "IO-29|EXT-18"), (dict(tau=0.5), "EXT-18")], ids=["alpha_and_tau", "no_keys", "tau_at_bound"])
def test_thermal_refusals(lb, device, kw, req):
    with pytest.raises(lb.ConfigurationError, match=req):
        finalise(lb, device, [lb.Thermal(**kw)])

@pytest.mark.parametrize("kw", [dict(kernel="phi5"), dict(integrator="rk4"), dict(coupling="three_way")], ids=str)
def test_particles_refusals(lb, device, kw):
    with pytest.raises(lb.ConfigurationError, match="IO-29"):
        finalise(lb, device, [lb.Particles(**kw)])

def test_implicit_wall_mode_with_thermal_is_refused(lb, device):
    with pytest.raises(lb.ConfigurationError, match="EXT-37"):
        finalise(lb, device, [lb.Thermal(tau=0.8)], wall_mode="implicit")

def test_inlet_without_temperature_with_thermal_is_refused(lb, device):
    def decl(sim):
        sim.boundary("x-", lb.VelocityInlet((0.02, 0.0, 0.0)))
    with pytest.raises((lb.ConfigurationError, TypeError), match="EXT-39|IO-29|temperature"):
        finalise(lb, device, [lb.Thermal(tau=0.8)], decl)

def test_pressure_outlet_takes_no_temperature(lb):
    with pytest.raises(TypeError):
        lb.PressureOutlet(density=1.0, temperature=1.0)

def test_modules_of_the_thermal_front_end_enable_the_thermal_lattice_and_the_outlet(lb, device):
    def decl(sim):
        sim.boundary("x-", lb.VelocityInlet((0.02, 0.0, 0.0), temperature=1.2))
        sim.boundary("x+", lb.PressureOutlet())
        sim.boundary("y-", lb.Wall())
        sim.boundary("y+", lb.Wall())
    sim = finalise(lb, device, [lb.Thermal(tau=0.8)], decl)
    text = sim.describe()
    for m in ("thermal.d2q5", "thermal.outlet", "boundary.pressure"):
        assert m in text, f"{m} is not among the modules: {text.splitlines()[0:6]}"

def test_names_equal_the_case_file_keys(lb):
    from turbolbm import _turbolbm as ext
    keys = set(ext._schema_keys())
    thermal = set(inspect.signature(lb.Thermal).parameters)
    particles = set(inspect.signature(lb.Particles).parameters)
    for k in thermal | particles:
        assert f"simulation.modules.{k}" in keys, f"case-file key simulation.modules.{k} is missing"
    assert "geometry.temperature" in keys and "boundary.temperature" in keys
    for k in ("set", "positions", "kind", "force", "si"):
        assert f"particles.{k}" in keys, f"case-file key particles.{k} is missing"
