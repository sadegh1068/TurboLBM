import numpy as np
import pytest

from m59_helpers import box_phi_reference, cylinder_z_phi_reference, inv1_holds, phase_of, plane_volume_reference, refused, same_state, sphere_phi_reference, state, world

TWO_M40 = 2.0 ** -40

def test_fill_sphere_equals_the_plane_per_cell_reference(lb, device):
    sim = world(lb, device)
    got = sim.fields["fill_level"].host().astype(np.float64)
    ref = sphere_phi_reference((16, 12, 12), (7.5, 5.5, 5.0), 3.5)
    inner = got[:, :, 1:-1]
    assert np.max(np.abs(inner - ref[:, :, 1:-1])) <= 1e-6
    total = float(np.sum(inner))
    assert abs(total - float(np.sum(ref))) <= 1e-4
    vol = 4.0 / 3.0 * np.pi * 3.5 ** 3
    assert total > vol and abs(total - vol) <= 0.025 * vol, total
    assert np.all(got[:, :, 0] == 0.0) and np.all(got[:, :, -1] == 0.0)

def test_fill_sphere_exact_zero_and_one_away_from_the_surface(lb, device):
    sim = world(lb, device)
    got = sim.fields["fill_level"].host()
    i, j, k = np.meshgrid(np.arange(16), np.arange(12), np.arange(1, 11), indexing="ij")
    r = np.sqrt((i - 7.5) ** 2 + (j - 5.5) ** 2 + (k - 5.0) ** 2)
    g = got[:, :, 1:-1]
    assert np.all(g[3.5 - r >= 1.5] == 1.0) and np.all(g[3.5 - r <= -1.5] == 0.0)
    surface = np.abs(3.5 - r) < 0.4
    assert np.any(surface) and np.any((g[surface] > 0.0) & (g[surface] < 1.0))

def test_fill_box_is_the_exact_overlap(lb, device):
    sim = world(lb, device, fill=False)
    sim.fill(lb.Box((2.5, 2.5, 1.5), (10.5, 8.5, 4.5)))
    f = sim.fields["fill_level"].host()
    assert abs(float(np.sum(f.astype(np.float64))) - 144.0) < 1e-9
    assert f[5, 5, 3] == 1.0 and f[13, 5, 3] == 0.0 and set(np.unique(f)) <= {0.0, 1.0}
    lo, hi = (2.25, 2.5, 1.75), (10.5, 8.75, 4.25)
    q = world(lb, device, fill=False)
    q.fill(lb.Box(lo, hi))
    got = q.fields["fill_level"].host().astype(np.float64)
    ref = box_phi_reference((16, 12, 12), lo, hi)
    assert np.max(np.abs(got - ref)) <= 1e-12
    assert abs(float(np.sum(got)) - (8.25 * 6.25 * 2.5)) <= 1e-9

def test_fill_several_calls_take_the_larger_value(lb, device):
    a, b, c = world(lb, device, fill=False), world(lb, device, fill=False), world(lb, device, fill=False)
    a.fill(lb.Sphere((6.5, 5.5, 5.0), 3.0))
    b.fill(lb.Sphere((9.0, 5.5, 5.0), 2.5))
    c.fill(lb.Sphere((6.5, 5.5, 5.0), 3.0))
    c.fill(lb.Sphere((9.0, 5.5, 5.0), 2.5))
    fa, fb, fc = (s.fields["fill_level"].host() for s in (a, b, c))
    assert np.array_equal(fc, np.maximum(fa, fb))
    assert np.any(fa > fb) and np.any(fb > fa)

def test_fill_in_si_equals_lattice_bit_for_bit(lb, device):
    a = world(lb, device, fill=True)
    b = world(lb, device, fill=False, units=lb.Units(length=(0.5, 1.0), velocity=(2.0, 0.1), density=(4.0, 1.0)))
    b.fill(lb.Sphere((3.75, 2.75, 2.5), 1.75), si=True)
    assert np.array_equal(a.fields["fill_level"].host(), b.fields["fill_level"].host())

def test_fill_half_space_and_infinite_cylinder_are_exact(lb, device):
    h = world(lb, device, fill=False)
    h.fill(lb.HalfSpace((0.0, 0.0, 4.25), (0.0, 0.0, 1.0)))
    f = h.fields["fill_level"].host().astype(np.float64)
    ref = np.zeros((16, 12, 12))
    for k in range(1, 11):
        ref[:, :, k] = plane_volume_reference(-(k - 4.25), (0.0, 0.0, 1.0))
    assert np.max(np.abs(f[:, :, 1:-1] - ref[:, :, 1:-1])) <= 1e-12
    c = world(lb, device, fill=False)
    c.fill(lb.Cylinder((7.5, 5.5, 5.0), 3.0, axis="z"))
    g = c.fields["fill_level"].host().astype(np.float64)
    r2 = cylinder_z_phi_reference((16, 12, 12), (7.5, 5.5), 3.0)
    assert np.max(np.abs(g[:, :, 1:-1] - r2[:, :, 1:-1])) <= 1e-6

def test_fill_by_expression_snaps_and_warns(lb, device):
    sim = world(lb, device, fill=False)
    sim.init("fill_level", "(x==4)*(y==4)*(z==4)*(1-1e-7) + (x==5)*(y==4)*(z==4)*5e-7 + (x==6)*(y==4)*(z==4)*0.3 + (x==7)*(y==4)*(z==4)*1.5 - (x==8)*(y==4)*(z==4)*0.2")
    f = sim.fields["fill_level"].host()
    assert f[4, 4, 4] == 1.0 and f[5, 4, 4] == 0.0 and abs(f[6, 4, 4] - 0.3) < 1e-7 and f[7, 4, 4] == 1.0 and f[8, 4, 4] == 0.0
    w = "\n".join(sim.warnings())
    assert "clamp" in w and "2" in w, w

def test_s2_demote_invariant_after_setup(lb, device):
    sim = world(lb, device, fill=False)
    sim.init("fill_level", "(z>=1)*(z<=4)")
    ph, f = phase_of(sim), sim.fields["fill_level"].host()
    assert inv1_holds(ph)
    assert np.all(ph[:, :, 1:4] == 1) and np.all(ph[:, :, 4] == 2) and np.all(f[:, :, 4] == 1.0) and np.all(ph[:, :, 5:-1] == 3)
    m = sim.mass_total()
    assert m["n_i"] == 16 * 12 and abs(m["mass"] - 4.0 * 16 * 12) < 1e-3

THIN = [
    ("film h = 1", "(z==3)", 64, "(0, 0, 3) to (7, 7, 3)", (64, 0, 0), 64.0),
    ("film h = 2", "(z>=3)*(z<=4)", 128, "(0, 0, 3) to (7, 7, 4)", (128, 0, 0), 128.0),
    ("film h = 3", "(z>=3)*(z<=5)", 0, "", (192, 192, 192), 0.0),
    ("interface cell phi = 0.5", "0.5*(x==3)*(y==3)*(z==3)", 1, "(3, 3, 3) to (3, 3, 3)", (0.5, 0, 0), 0.5),
    ("fluid cell", "(x==3)*(y==3)*(z==3)", 1, "(3, 3, 3) to (3, 3, 3)", (1, 0, 0), 1.0),
]

@pytest.mark.parametrize("name,expr,count,box,fluid,parked", THIN, ids=[t[0] for t in THIN])
def test_section_11_8_thin_structures(lb, device, name, expr, count, box, fluid, parked):
    sim = world(lb, device, shape=(8, 8, 8), all_periodic=True, gravity=False, sigma=0.0, fill=False)
    sim.init("fill_level", expr)
    m0 = sim.mass_total()
    w = "\n".join(sim.warnings())
    if count:
        assert f"{count} interface cell" in w and box in w, w
    else:
        assert "no fluid neighbour" not in w, w
    assert abs(m0["fluid_mass"] - fluid[0]) <= 1e-4
    sim.run(1)
    m1 = sim.mass_total()
    assert abs(m1["fluid_mass"] - fluid[1]) <= 1e-4
    sim.run(1)
    m2 = sim.mass_total()
    assert abs(m2["fluid_mass"] - fluid[2]) <= 1e-4
    s = state(sim)
    assert abs(float(np.sum(s["mass"][phase_of(sim) == 3])) - parked) <= 1e-4
    assert abs(m1["mass"] - m0["mass"]) <= 1e-4 and abs(m2["mass"] - m0["mass"]) <= 1e-4

def test_s5_refusals(lb, device):
    for bad in (1.0 / 6.0, 0.2, -0.01):
        sim = world(lb, device, sigma=0.0)
        msg = refused(lambda: (sim.set_parameter("sigma", bad), sim.run(1)))
        assert msg is not None and "sigma" in msg and ("FS-45" in msg or "range" in msg), (bad, msg)
    world(lb, device, sigma=0.16666).run(1)

    def build(expr):
        sim = lb.Simulation(shape=(16, 12, 12), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device, modules=["free_surface"])
        for f in ("y-", "y+"):
            sim.boundary(f, lb.Periodic())
        for f in ("z-", "z+", "x+"):
            sim.boundary(f, lb.Wall())
        sim.boundary("x-", lb.EquilibriumBoundary(density=1.0, velocity=(0.0, 0.0, 0.0)))
        sim.init("fill_level", expr)
        return sim

    assert refused(build("(x<=4)").finalize) is None
    msg = refused(build("(x>=6)").finalize)
    assert msg is not None and ("FS-52" in msg or "INV-5" in msg) and "(" in msg, msg

def test_fill_after_finalisation_refused(lb, device):
    sim = world(lb, device)
    sim.run(2)
    before = state(sim)
    msg = refused(lambda: sim.fill(lb.Sphere((5.0, 5.0, 5.0), 2.0)))
    assert msg is not None and any(r in msg for r in ("IO-1", "FS-4")), msg
    after = state(sim)
    assert all(np.array_equal(before[k], after[k]) for k in before)

def test_parameters_by_name(lb, device):
    sim = world(lb, device)
    sim.run(1)
    sim.set_parameter("mark_epsilon", 0.05)
    sim.set_parameter("velocity_clamp", 1.0)
    sim.set_parameter("sigma", 0.02)
    m = refused(lambda: sim.set_parameter("mark_epsilon", 0.2))
    assert m is not None and "mark_epsilon" in m
    m = refused(lambda: sim.set_parameter("velocity_clamp", 0.001))
    assert m is not None and "velocity_clamp" in m
    m = refused(lambda: sim.set_parameter("init_repair", 1.0))
    assert m is not None and "init_repair" in m

def test_curvature_reader_and_field(lb, device):
    sim = world(lb, device, curvature=True, gravity=False)
    m, c = sim.mass_total(), sim.curvature_sums(0.0)
    assert 0 < c["count"] <= m["n_i"] and c["abs_dev"] >= 0.0 and c["sum"] < 0.0
    assert abs(c["sum"] / c["count"] + 1.0 / 3.5) <= 0.3 / 3.5, c["sum"] / c["count"]
    kappa = sim.curvature()
    assert kappa.shape == (16, 12, 12) and kappa.dtype == np.float32
    assert abs(float(np.sum(kappa.astype(np.float64))) - c["sum"]) <= 1e-3 * c["count"]
    plain = world(lb, device, gravity=False)
    msg = refused(plain.curvature)
    assert msg is not None and ("1.8" in msg or "FS-56" in msg) and "FS-49" not in msg, msg
    assert plain.curvature_sums(0.0)["count"] > 0

def test_curvature_read_in_the_middle_of_a_run_changes_nothing(lb, device):
    a, b = world(lb, device, curvature=True), world(lb, device, curvature=True)
    a.run(6)
    b.run(6)
    a.curvature()
    a.curvature_sums(0.0)
    a.run(6)
    b.run(6)
    assert same_state(state(a), state(b))
    assert np.array_equal(a.fields["u"].host(), b.fields["u"].host()) and np.array_equal(a.fields["rho"].host(), b.fields["rho"].host())
    assert a.mass_total()["mass"] == b.mass_total()["mass"]

def test_declared_twice_is_refused(lb, device):
    sim = world(lb, device)
    msg = refused(lambda: sim.add(lb.FreeSurface()))
    assert msg is not None and "declared twice" in msg, msg
    for mods in ([lb.FreeSurface(), lb.FreeSurface()], [lb.FreeSurface(), "free_surface"], ["free_surface", "free_surface"]):
        msg = refused(lambda: lb.Simulation(shape=(8, 8, 8), devices=device, modules=mods))
        assert msg is not None and "declared twice" in msg, (mods, msg)

def test_unknown_output_field_lists_the_free_surface_fields(lb, device, tmp_path):
    sim = world(lb, device)
    sim.output.add(lb.Fields(str(tmp_path / "m59_out_unused"), fields=["no_such_field"], every=1))
    msg = refused(sim.finalize)
    assert msg is not None and "no_such_field" in msg, msg
    assert all(n in msg for n in ("fill_level", "mass", "excess_mass")), msg
