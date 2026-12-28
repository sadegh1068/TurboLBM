import inspect

import numpy as np
import pytest

from m59_helpers import inv1_holds, phase_of, refused, require, same_state, state, world

TWO_M40 = 2.0 ** -40

def mass(sim):
    return sim.mass_total()

def test_h1_zero_force_added_equals_explicit_zero(lb, device):
    a = world(lb, device, gravity=False)
    b = world(lb, device, gravity=(0.0, 0.0, 0.0))
    c = world(lb, device, gravity=True)
    d = world(lb, device, gravity=True)
    d.add(lb.BodyForce((0.0, 0.0, -1e-4)))
    texts = [s.describe() for s in (a, b, c, d)]
    assert all("force.uniform" in t for t in texts)
    assert len({t.count("force.uniform") for t in texts}) == 1
    for s in (a, b, c):
        s.run(20)
    sa, sb, sc = state(a), state(b), state(c)
    assert same_state(sa, sb), "zero force added by the front end equals the explicit zero force"
    assert np.array_equal(a.fields["u"].host(), b.fields["u"].host())
    assert np.array_equal(a.fields["rho"].host(), b.fields["rho"].host())
    assert not same_state(sa, sc), "negative control: a force of 1e-4 changes the state"

def test_modules_by_name_equals_module_object(lb, device):
    a = world(lb, device, modules=["free_surface"], sigma=0.01)
    a.set_parameter("sigma", 0.01)
    b = world(lb, device, modules=[lb.FreeSurface(sigma=0.01)])
    c = world(lb, device, modules=[])
    c.add(lb.FreeSurface(sigma=0.01))
    for s in (a, b, c):
        s.run(10)
    assert same_state(state(a), state(b))
    assert same_state(state(a), state(c))
    assert np.array_equal(a.fields["u"].host(), b.fields["u"].host())

def test_h2_mass_total_dict_and_time_zero(lb, device):
    sim = world(lb, device)
    m = mass(sim)
    assert {"mass", "fluid_mass", "n_f", "n_i", "n_g", "n_inv5", "step"} <= set(m)
    ph = phase_of(sim)
    assert m["n_f"] == np.sum(ph == 1) and m["n_i"] == np.sum(ph == 2) and m["n_g"] == np.sum(ph == 3)
    assert m["n_f"] > 0 and m["n_i"] > 0 and m["n_g"] > 0
    assert m["n_inv5"] == 0 and m["step"] == 0
    fill = sim.fields["fill_level"].host().astype(np.float64)
    tol = (m["n_f"] + m["n_i"]) * TWO_M40
    assert abs(m["mass"] - np.sum(fill)) <= tol
    rho = sim.fields["rho"].host()
    fi = (ph == 1) | (ph == 2)
    host = float(np.sum((sim.fields["fill_level"].host() * rho)[fi].astype(np.float32).astype(np.float64)))
    assert abs(m["fluid_mass"] - host) <= tol
    z = world(lb, device, sigma=0.0)
    mz = z.mass_total()
    assert abs(mz["fluid_mass"] - np.sum(z.fields["fill_level"].host().astype(np.float64))) <= (mz["n_f"] + mz["n_i"]) * 2.0 ** -24

def test_h2_equal_on_one_and_two_blocks(lb, device):
    a, b = world(lb, device), world(lb, device, blocks=(2, 1, 1))
    m0 = mass(a)["mass"]
    t = 0
    for to in (0, 7, 8, 25):
        if to > t:
            a.run(to - t)
            b.run(to - t)
            t = to
        ma, mb = mass(a), mass(b)
        for k in ("mass", "fluid_mass", "n_f", "n_i", "n_g", "n_inv5", "step"):
            assert ma[k] == mb[k], f"t = {t}: {k}: {ma[k]} vs {mb[k]}"
        D = abs(ma["mass"] - m0) / (2.0 ** -24 * np.sqrt(max(t, 100) * (ma["n_f"] + ma["n_i"])))
        assert D <= 150.0, f"t = {t}: D = {D}"
    assert np.max(np.abs(a.fields["excess_mass"].host())) > 0.0
    assert np.array_equal(a.fields["excess_mass"].host(), b.fields["excess_mass"].host())

def test_h2_fluid_mass_after_bring_up_of_rho(lb, device):
    a, b = world(lb, device), world(lb, device)
    a.run(7)
    b.run(7)
    f1 = mass(a)["fluid_mass"]
    a.fields["rho"].host()
    f2 = mass(a)["fluid_mass"]
    b.fields["rho"].host()
    f3 = mass(b)["fluid_mass"]
    assert f1 == f2 == f3
    ph = phase_of(a)
    phi, rho = a.fields["fill_level"].host(), a.fields["rho"].host()
    fi = (ph == 1) | (ph == 2)
    host = float(np.sum((phi * rho)[fi].astype(np.float32).astype(np.float64)))
    m = mass(a)
    assert abs(m["fluid_mass"] - host) <= (m["n_f"] + m["n_i"]) * TWO_M40

def test_h3_read_of_stale_u_brings_up_once_and_changes_nothing(lb, device):
    a, b = world(lb, device), world(lb, device)
    a.run(7)
    b.run(7)
    before = state(a)
    u1 = a.fields["u"].host()
    assert a.fields["u"].valid_time == a.time == 7
    u2 = a.fields["u"].host()
    assert np.array_equal(u1, u2)
    a.fields["rho"].host()
    assert same_state(before, state(a))
    a.run(5)
    b.run(5)
    assert same_state(state(a), state(b))
    assert np.max(np.abs(state(b)["excess_mass"])) > 0.0
    assert np.array_equal(a.fields["u"].host(), b.fields["u"].host())
    assert np.array_equal(a.fields["rho"].host(), b.fields["rho"].host())

def test_h3_fill_level_read_needs_no_bring_up(lb, device):
    sim = world(lb, device, policy="strict")
    sim.run(6)
    for n in ("fill_level", "mass", "excess_mass"):
        sim.fields[n].host()
    msg = refused(lambda: sim.fields["u"].host())
    assert msg is not None and ("ARCH-9" in msg or "valid" in msg), msg

def _refused(sim, edit, what):
    before, m0 = state(sim), mass(sim)
    msg = refused(edit)
    assert msg is not None, f"{what}: the write was accepted"
    assert "FS-4" in msg and "after finalisation is refused" in msg, f"{what}: {msg}"
    assert same_state(before, state(sim)) and mass(sim)["mass"] == m0["mass"], "a refusal leaves the state as it was"

def test_h4_host_write_of_fill_level(lb, device):
    sim = world(lb, device)
    sim.run(5)

    def edit():
        with sim.fields["fill_level"].edit() as a:
            assert a[7, 5, 4] == 1.0
            a[7, 5, 4] = 0.0

    _refused(sim, edit, "fill_level")

@pytest.mark.parametrize("name", ["mass", "excess_mass", "phase"])
def test_h4_host_write_of_mass_excess_phase(lb, device, name):
    sim = world(lb, device)
    sim.run(5)

    def edit():
        with sim.fields[name].edit() as a:
            a[7, 5, 4] = a[7, 5, 4] + 1

    _refused(sim, edit, name)

def test_h4_host_write_of_celltype(lb, device):
    sim = world(lb, device)
    sim.run(5)

    def edit():
        with sim.fields["celltype"].edit() as c:
            c[12, 9, 8] = c[3, 3, 0]

    _refused(sim, edit, "celltype")

def test_h9_reflect_implicit_refused(lb, device):
    sim = world(lb, device, wall_mode="implicit")
    msg = refused(sim.finalize)
    assert msg is not None and "FS-37" in msg, msg
    world(lb, device).finalize()

def test_h9_moving_wall_and_moving_body_refused(lb, device):
    sim = world(lb, device, fill=False)
    sim.boundary("z+", lb.MovingWall((0.02, 0.0, 0.0)))
    msg = refused(sim.finalize)
    assert msg is not None and ("FS-51" in msg or "moving_wall" in msg), msg
    sim = world(lb, device, fill=False)
    sim.geometry.add(lb.Sphere((4.0, 5.5, 6.0), 1.5), kind="moving_wall", velocity=(0.01, 0.0, 0.0))
    msg = refused(sim.finalize)
    assert msg is not None and ("FS-51" in msg or "moving_wall" in msg), msg
    sim = world(lb, device, fill=False)
    sim.geometry.add(lb.Sphere((4.0, 5.5, 6.0), 1.5), kind="moving_wall", motion=lb.Motion(position=lambda t: (0.01 * t, 0.0, 0.0)))
    msg = refused(sim.finalize)
    assert msg is not None and ("FS-51" in msg or "ARCH-28" in msg or "IO-6" in msg), msg

def test_h9_pressure_outlet_refused(lb, device):
    sim = lb.Simulation(shape=(16, 12, 12), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device, modules=["free_surface"])
    for f in ("y-", "y+"):
        sim.boundary(f, lb.Periodic())
    for f in ("z-", "z+", "x-"):
        sim.boundary(f, lb.Wall())
    sim.boundary("x+", lb.PressureOutlet(density=1.0))
    msg = refused(sim.finalize)
    assert msg is not None and ("FS-51" in msg or "CORE-31" in msg), msg

def test_h9_thermal_and_particles_refused_when_they_exist(lb, device):
    Thermal = require(lb, "Thermal")
    sim = world(lb, device, modules=[lb.FreeSurface(), Thermal(alpha=0.05)])
    msg = refused(sim.finalize)
    assert msg is not None and "FS-51" in msg and "thermal" in msg.lower(), msg

def test_h9_particles_refused_when_they_exist(lb, device):
    Particles = require(lb, "Particles")
    sim = world(lb, device, modules=[lb.FreeSurface(), Particles()])
    msg = refused(sim.finalize)
    assert msg is not None and "FS-51" in msg and "particles" in msg.lower(), msg

def test_h9_lattice_and_streaming_refused(lb, device):
    sim = lb.Simulation(shape=(16, 12, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), devices=device, modules=["free_surface"])
    msg = refused(sim.finalize)
    assert msg is not None and ("FS-1" in msg or "d3q" in msg.lower()), msg
    sim = world(lb, device, streaming="two_array")
    msg = refused(sim.finalize)
    assert msg is not None and "streaming.inplace" in msg, msg
    for lat in ("D3Q15", "D3Q27"):
        sim = lb.Simulation(shape=(16, 12, 12), lattice=lat, collision=lb.TRT(viscosity=0.1), devices=device, modules=["free_surface"])
        for f in ("x-", "x+", "y-", "y+"):
            sim.boundary(f, lb.Periodic())
        for f in ("z-", "z+"):
            sim.boundary(f, lb.Wall())
        sim.fill(lb.Sphere((7.5, 5.5, 5.0), 3.5))
        sim.run(2)
        assert mass(sim)["n_i"] > 0, lat

def test_h9_unknown_module_name(lb, device):
    msg = refused(lambda: lb.Simulation(shape=(8, 8, 8), devices=device, modules=["free_surface_typo"]).finalize())
    assert msg is not None and "free_surface_typo" in msg, msg
    msg = refused(lambda: lb.Simulation(shape=(8, 8, 8), devices=device, modules=["free_surface.curvature"]).finalize())
    assert msg is not None and "free_surface" in msg, msg

def test_signature_has_the_repair_option_on_free_surface_only(lb):
    assert inspect.signature(lb.FreeSurface.__init__).parameters["init_repair"].default == "demote"
    for f in (lb.Simulation.__init__, lb.Simulation.fill):
        assert "init_repair" not in inspect.signature(f).parameters

def test_b1_mass_total_strict_and_consumer(lb, device, tmp_path):
    s = world(lb, device, policy="strict")
    s.run(6)
    msg = refused(s.mass_total)
    assert msg is not None and "ARCH-9" in msg, msg
    a = world(lb, device)
    a.run(6)
    c = world(lb, device, policy="strict")
    c.output.add(lb.Fields(str(tmp_path / "m59_b1_out"), fields=["rho"], every=6))
    c.run(6)
    assert dict(c.mass_total()) == dict(a.mass_total())

@pytest.mark.parametrize("name", ["fill_level", "celltype", "mass", "excess_mass", "phase"])
def test_b3_host_writes_refused_on_two_blocks(lb, device, name):
    sim = world(lb, device, blocks=(2, 1, 1))
    sim.run(5)

    def edit():
        with sim.fields[name].edit() as a:
            a[7, 5, 4] = a[3, 3, 0] if name == "celltype" else a[7, 5, 4] + 1

    _refused(sim, edit, name)

def test_b3_phase_view_equals_on_two_blocks(lb, device):
    a, b = world(lb, device), world(lb, device, blocks=(2, 1, 1))
    for t in (0, 9):
        if t:
            a.run(t)
            b.run(t)
        assert np.array_equal(phase_of(a), phase_of(b)), t

def test_curvature_name_string_refines_free_surface(lb, device):
    for mods in (["free_surface", "free_surface.curvature"], [lb.FreeSurface(), "free_surface.curvature"]):
        sim = world(lb, device, modules=mods, gravity=False)
        assert sim.curvature().shape == (16, 12, 12), mods
        assert sim.curvature_sums(0.0)["count"] > 0
    msg = refused(lambda: lb.Simulation(shape=(8, 8, 8), devices=device, modules=["free_surface.curvature"]).finalize())
    assert msg is not None and "free_surface" in msg, msg
