import math

import numpy as np
import pytest

from pyhelpers import shear_wave, wave_amplitude

S16 = (16, 16, 16)
VEL = 0.5

def grid(shape):
    i, j, k = np.meshgrid(*[np.arange(n, dtype=np.float64) for n in shape], indexing="ij")
    return i, j, k

def sphere_pred(x, y, z, c, r):
    return (x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2 <= r * r

def box_pred(x, y, z, lo, hi):
    return (x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1]) & (z >= lo[2]) & (z <= hi[2])

def make_cyl(lb):
    return lb.Cylinder((12.0, 12.0, 8.0), 2.5, axis="z", length=4.0)

def pred_cyl(x, y, z):
    return ((x - 12) ** 2 + (y - 12) ** 2 <= 6.25) & (np.abs(z - 8) <= 2.0)

def pred_cone(x, y, z):
    s = z - 1.0
    radial = np.sqrt((x - 3) ** 2 + (y - 12) ** 2)
    return (s >= 0.0) & (s <= 3.0) & (radial <= 3.3 * (1.0 - s / 3.0))

def pred_torus(x, y, z):
    rad = np.sqrt((x - 4) ** 2 + (y - 4) ** 2)
    return np.sqrt((rad - 3.0) ** 2 + (z - 12) ** 2) <= 1.2

SHAPES = {
    "sphere": (lambda lb: lb.Sphere((4.0, 4.0, 4.0), 2.0), lambda x, y, z: sphere_pred(x, y, z, (4, 4, 4), 2.0)),
    "box": (lambda lb: lb.Box((9.0, 1.0, 1.0), (12.0, 3.0, 4.0)), lambda x, y, z: box_pred(x, y, z, (9, 1, 1), (12, 3, 4))),
    "cylinder": (make_cyl, pred_cyl),
    "cone": (lambda lb: lb.Cone((3.0, 12.0, 1.0), "z", 3.3, 3.0), pred_cone),
    "torus": (lambda lb: lb.Torus((4.0, 4.0, 12.0), "z", 3.0, 1.2), pred_torus),
    "halfspace": (lambda lb: lb.HalfSpace((0.0, 0.0, 14.5), (0.0, 0.0, -1.0)), lambda x, y, z: -(z - 14.5) <= 0.0),
    "subtract": (lambda lb: lb.Box((1.0, 7.0, 6.0), (8.0, 12.0, 9.0)) - lb.Sphere((4.5, 9.5, 7.5), 2.2),
                 lambda x, y, z: box_pred(x, y, z, (1, 7, 6), (8, 12, 9)) & ~sphere_pred(x, y, z, (4.5, 9.5, 7.5), 2.2)),
    "intersect": (lambda lb: lb.Box((9.0, 6.0, 12.0), (14.0, 9.0, 14.0)) & lb.Sphere((11.5, 7.5, 13.0), 2.4),
                  lambda x, y, z: box_pred(x, y, z, (9, 6, 12), (14, 9, 14)) & sphere_pred(x, y, z, (11.5, 7.5, 13), 2.4)),
    "union": (lambda lb: lb.Sphere((14.5, 3.5, 8.5), 1.2) | lb.Sphere((14.5, 3.5, 10.0), 1.2),
              lambda x, y, z: sphere_pred(x, y, z, (14.5, 3.5, 8.5), 1.2) | sphere_pred(x, y, z, (14.5, 3.5, 10), 1.2)),
}

def body_mask(sim):
    ct = sim.fields["celltype"].host()
    return (ct & 7) != 0

@pytest.mark.parametrize("name", list(SHAPES))
def test_shapes(lb, device, name):
    make, pred = SHAPES[name]
    sim = lb.Simulation(shape=S16, lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device)
    sim.geometry.add(make(lb), kind="moving_wall", velocity=(VEL, 0.0, 0.0))
    u = sim.fields["u"].host()
    expected = pred(*grid(S16))
    assert expected.sum() > 0
    mask = body_mask(sim)
    assert np.array_equal(mask, expected)
    assert np.all(u[mask][:, 0] == np.float32(VEL))
    assert not np.any(u[mask][:, 1:])

def test_sphere_cell_count(lb, device):
    sim = lb.Simulation(shape=(12, 12, 12), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device)
    sim.geometry.add(lb.Sphere((6.0, 6.0, 6.0), 2.0), kind="moving_wall", velocity=(VEL, 0.0, 0.0))
    mask = body_mask(sim)
    assert int(mask.sum()) == 33
    assert np.all(sim.fields["u"].host()[..., 0][mask] == np.float32(VEL))

def test_body_handles(lb, device):
    sim = lb.Simulation(shape=(8, 8, 8), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device)
    b1 = sim.geometry.add(lb.Sphere((2.0, 2.0, 2.0), 1.0), kind="wall")
    b2 = sim.geometry.add(lb.Sphere((5.0, 5.0, 5.0), 1.0), kind="wall")
    assert isinstance(b1, lb.Body) and isinstance(b2, lb.Body)
    assert b1.id != b2.id
    with pytest.raises(NotImplementedError):
        sim.geometry.add(lb.Sphere((2.0, 5.0, 5.0), 1.0), kind="wall", motion="oscillate")

def test_boundary_values(lb, device):
    sim = lb.Simulation(shape=(8, 8, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), devices=device)
    sim.boundary("x-", lb.VelocityInlet((0.0625, 0.0, 0.0)))
    sim.boundary("x+", lb.PressureOutlet(density=1.25))
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.MovingWall((0.125, 0.0, 0.0)))
    u = sim.fields["u"].host()
    rho = sim.fields["rho"].host()
    assert np.array_equal(u[0, 1:7, 0, 0], np.full(6, 0.0625, np.float32))
    assert np.array_equal(rho[7, 1:7, 0], np.full(6, 1.25, np.float32))
    assert np.array_equal(u[1:7, 7, 0, 0], np.full(6, 0.125, np.float32))
    assert not np.any(u[1:7, 0, 0, :])
    assert not np.any(u[3:5, 3:5, 0, :])

def test_equilibrium_boundary(lb, device):
    sim = lb.Simulation(shape=(8, 8, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), devices=device)
    sim.boundary("x-", lb.EquilibriumBoundary(1.5, (0.0625, 0.0, 0.0)))
    sim.boundary("y-", lb.Periodic())
    u = sim.fields["u"].host()
    rho = sim.fields["rho"].host()
    assert np.array_equal(u[0, 1:7, 0, 0], np.full(6, 0.0625, np.float32))
    assert np.array_equal(rho[0, 1:7, 0], np.full(6, 1.5, np.float32))
    assert rho[4, 4, 0] == 1.0 and u[4, 4, 0, 0] == 0.0

def test_second_declaration_replaces(lb, device):
    sim = lb.Simulation(shape=(8, 8, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), devices=device)
    sim.boundary("x-", lb.VelocityInlet((0.0625, 0.0, 0.0)))
    sim.boundary("x-", lb.VelocityInlet((0.125, 0.0, 0.0)))
    assert np.array_equal(sim.fields["u"].host()[0, 1:7, 0, 0], np.full(6, 0.125, np.float32))

def test_face_refusals(lb, device):
    def sim2d():
        return lb.Simulation(shape=(6, 6, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), devices=device)
    with pytest.raises(ValueError, match="IO-8"):
        s = sim2d()
        s.boundary("q-", lb.Wall())
        s.finalize()
    with pytest.raises(ValueError):
        s = sim2d()
        s.boundary("z+", lb.Wall())
        s.finalize()
    with pytest.raises(TypeError):
        sim2d().boundary("x-", "wall")

def test_after_finalisation(lb, device):
    sim = lb.Simulation(shape=(6, 6, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), devices=device)
    sim.add(lb.BodyForce((2e-5, 0.0, 0.0)))
    sim.run(1)
    with pytest.raises(ValueError, match="IO-1.*after finalisation"):
        sim.geometry.add(lb.Sphere((3.0, 3.0, 0.0), 1.0), kind="wall")
    with pytest.raises(ValueError, match="IO-1"):
        sim.boundary("x-", lb.Wall())
    with pytest.raises(ValueError, match="IO-1"):
        sim.init("u", "0.01, 0")
    with pytest.raises(ValueError, match="IO-1"):
        sim.add(lb.BodyForce((1e-5, 0.0, 0.0)))
    sim.set_parameter("body_force", (1e-5, 0.0, 0.0))
    sim.run(1)
    assert sim.time == 2
    assert sim.fields["rho"].host().shape == (6, 6, 1)

def test_init_fills(lb, device):
    sim = lb.Simulation(shape=(8, 8, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), devices=device)
    sim.init("u", "0.25*y/H, 0", H=8.0)
    u = sim.fields["u"].host()
    j = np.arange(8, dtype=np.float32)
    expected = np.broadcast_to(0.25 * j / 8.0, (8, 8))
    assert np.allclose(u[:, :, 0, 0], expected, rtol=0, atol=1e-6 * float(expected.max()))
    assert np.max(np.abs(u[..., 1])) <= 1e-6 * float(expected.max())

@pytest.mark.parametrize("field,text", [("u", "0.01*q, 0"), ("u", "1, 2, 3"), ("u", "1+, 0"), ("u", "sqrt(x-3), 0"), ("nonexistent", "1")])
def test_init_refusals(lb, device, field, text):
    sim = lb.Simulation(shape=(6, 6, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), devices=device)
    with pytest.raises(ValueError) as e:
        sim.init(field, text)
        sim.finalize()
    if field == "u":
        assert "IO-28" in str(e.value)

def test_more_than_three_force_bodies(lb, device):
    def build(n):
        sim = lb.Simulation(shape=(12, 12, 4), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device)
        for b in range(n):
            body = sim.geometry.add(lb.Sphere((2.0 + 2.5 * b, 5.0, 2.0), 0.6), kind="wall")
            sim.diagnostics.add(lb.BodyForce(body, every=1000))
        sim.finalize()
    build(3)
    with pytest.raises(lb.ConfigurationError, match="IO-13"):
        build(4)

def _si_units(lb):
    return lb.Units(length=(8.0, 16), velocity=(2.0, 0.0625), density=(4.0, 1.0))

def test_si_equals_lattice(lb, device):
    def mk(si):
        sim = lb.Simulation(shape=(16, 16, 4), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device, units=_si_units(lb))
        if si:
            sim.geometry.add(lb.Sphere((2.0, 2.0, 1.0), 1.0), kind="moving_wall", velocity=(1.0, 0.0, 0.0), si=True)
        else:
            sim.geometry.add(lb.Sphere((4.0, 4.0, 2.0), 2.0), kind="moving_wall", velocity=(0.03125, 0.0, 0.0))
        return sim
    a, b = mk(True).fields["u"].host(), mk(False).fields["u"].host()
    assert np.count_nonzero(a[..., 0]) > 10
    assert np.array_equal(a, b)
    sim_b = mk(False)
    mask = body_mask(sim_b)
    assert mask.sum() > 10
    assert np.all(a[..., 0][mask] == np.float32(0.03125))
    sim = lb.Simulation(shape=(8, 8, 4), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device, units=_si_units(lb))
    sim.init("u", "1.0, 0, 0", si=True)
    assert np.all(sim.fields["u"].host()[..., 0] == np.float32(0.03125))

def test_si_without_units_is_refused(lb, device):
    with pytest.raises(ValueError, match="IO-2"):
        sim = lb.Simulation(shape=(8, 8, 4), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device)
        sim.geometry.add(lb.Sphere((2.0, 2.0, 2.0), 1.0), kind="wall", si=True)
        sim.finalize()
    with pytest.raises(ValueError, match="IO-2"):
        sim = lb.Simulation(shape=(8, 8, 4), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device)
        sim.init("u", "0.1*y, 0, 0", si=True)
        sim.finalize()

def test_units_02_unit_1(lb):
    un = lb.Units(length=(1.0e-3, 46.4), velocity=(4.50, 0.05), density=(1024.8103, 1.0))
    assert un.m == pytest.approx(1.0e-3 / 46.4, rel=1e-12)
    assert un.s == pytest.approx(un.m * 0.05 / 4.50, rel=1e-12)
    assert un.kg == pytest.approx(1024.8103 * un.m ** 3, rel=1e-12)
    assert un.viscosity(1.0508e-6) == pytest.approx(5.417e-4, rel=1e-3)
    assert un.length(1.0e-3) == pytest.approx(46.4, rel=1e-12)
    assert un.velocity(4.50) == pytest.approx(0.05, rel=1e-12)
    assert un.density(1024.8103) == pytest.approx(1.0, rel=1e-12)
    assert un.re(0.05, 46.4, un.viscosity(1.0508e-6)) == pytest.approx(4.50 * 1.0e-3 / 1.0508e-6, rel=1e-3)

@pytest.mark.parametrize("bad", [(0.0, 1.0), (-1.0, 1.0), (float("nan"), 1.0), (float("inf"), 1.0)])
def test_units_refusals(lb, bad):
    with pytest.raises(ValueError, match="CORE-18"):
        lb.Units(length=bad, velocity=(1.0, 0.05), density=(1.0, 1.0))

def test_through_the_api(lb, device):
    def warned(u_lat):
        un = lb.Units(length=(1.0, 32), velocity=(1.0, u_lat), density=(1.0, 1.0))
        sim = lb.Simulation(shape=(6, 6, 6), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device, units=un)
        sim.finalize()
        return any("CORE-19" in w for w in sim.warnings())
    assert warned(2e-4) and warned(2.9e-4)
    assert not warned(3e-4) and not warned(5e-2)
    plain = lb.Simulation(shape=(6, 6, 6), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device)
    plain.finalize()
    assert not any("CORE-19" in w for w in plain.warnings())

def test_describe(lb, device):
    sim = lb.Simulation(shape=(8, 8, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), storage="f16s", devices=device)
    sim.boundary("x-", lb.Wall())
    sim.boundary("x+", lb.Wall())
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.MovingWall((0.05, 0.0, 0.0)))
    d = sim.describe()
    for edge in ("x-/y-", "x+/y-", "x-/y+", "x+/y+"):
        assert f"corner {edge}: wall" in d
    assert "storage self-test: f16s" in d
    assert "health_combine every 1000 steps" in d
    assert sim.describe() == d

@pytest.mark.parametrize("make", [
    lambda lb: lb.SRT(viscosity=0.1),
    lambda lb: lb.TRT(viscosity=0.1),
    lambda lb: lb.TRT(viscosity=0.1, magic=3 / 16),
    lambda lb: lb.MRT(preset="trt", viscosity=0.1),
    lambda lb: lb.MRT(preset="trt", viscosity=0.1, bulk_viscosity=0.2),
], ids=["srt", "trt", "trt_magic", "mrt_trt", "mrt_bulk"])
def test_collision_viscosity_decay(lb, device, make):
    sim = shear_wave(lb, device, collision=make(lb), n=32)
    a0 = wave_amplitude(sim.fields["u"].host(), 32)
    assert a0 == pytest.approx(0.02, rel=1e-5)
    sim.run(200)
    ratio = wave_amplitude(sim.fields["u"].host(), 32) / a0
    expected = math.exp(-0.1 * (2 * math.pi / 32) ** 2 * 200)
    assert ratio == pytest.approx(expected, rel=0.02)

def test_collision_viscosity_sets_the_rate(lb, device):
    sim = shear_wave(lb, device, collision=lb.TRT(viscosity=0.05), n=32)
    a0 = wave_amplitude(sim.fields["u"].host(), 32)
    sim.run(200)
    ratio = wave_amplitude(sim.fields["u"].host(), 32) / a0
    assert ratio == pytest.approx(math.exp(-0.05 * (2 * math.pi / 32) ** 2 * 200), rel=0.02)

def test_subgrid_adds_viscosity(lb, device):
    def ratio(with_model):
        sim = shear_wave(lb, device)
        if with_model:
            sim.add(lb.Subgrid("smagorinsky", constant=0.5))
        a0 = wave_amplitude(sim.fields["u"].host())
        sim.run(50)
        return wave_amplitude(sim.fields["u"].host()) / a0
    plain, sgs = ratio(False), ratio(True)
    assert sgs < plain * 0.995

def test_bodyforce_vector_accelerates(lb, device):
    F = 1e-5
    sim = lb.Simulation(shape=(6, 6, 6), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device)
    sim.add(lb.BodyForce((F, 0.0, 0.0)))
    sim.run(50)
    u = sim.fields["u"].host()
    assert np.ptp(u[..., 0]) < 1e-9
    assert abs(float(u[0, 0, 0, 0]) - 50 * F) <= F * 1.0001
    assert float(u[0, 0, 0, 0]) > 0
    assert np.max(np.abs(u[..., 1:])) < 1e-9

def test_declaration_refusals_of_the_constructor(lb, device):
    with pytest.raises(ValueError):
        lb.Simulation(shape=(4, 4, 1), lattice="D9Q99", collision=lb.TRT(viscosity=0.1), devices=device).finalize()
    with pytest.raises(ValueError):
        lb.Simulation(shape=(0, 4, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), devices=device).finalize()

def test_modules_dir_keyword(lb, device, tmp_path, monkeypatch):
    wrong = tmp_path / "no_modules_here"
    wrong.mkdir()
    with pytest.raises(Exception) as e:
        s = lb.Simulation(shape=(6, 6, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), devices=device, modules_dir=str(wrong))
        s.finalize()
    assert "no_modules_here" in str(e.value)
    empty = tmp_path / "empty_cwd"
    empty.mkdir()
    monkeypatch.chdir(empty)
    s = lb.Simulation(shape=(6, 6, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), devices=device)
    s.finalize()
    s.run(2)
    assert s.time == 2

def test_warning_wall_replaces_moving_wall(lb, device):
    def warnings(with_wall):
        s = lb.Simulation(shape=(8, 8, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), devices=device)
        s.geometry.add(lb.Sphere((0.0, 4.0, 0.0), 2.0), kind="moving_wall", velocity=(0.05, 0.0, 0.0))
        if with_wall:
            s.boundary("x-", lb.Wall())
        s.finalize()
        return s.warnings()
    assert any(w.startswith("IO-8:") for w in warnings(True))
    assert not any(w.startswith("IO-8:") for w in warnings(False))

def test_failed_finalisation_is_repeatable(lb, device, tmp_path):
    blocker = tmp_path / "a_file"
    blocker.write_text("x")
    s = lb.Simulation(shape=(6, 6, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), devices=device)
    s.output.add(lb.Fields(str(blocker / "out"), fields=["rho"], every=10))
    with pytest.raises(OSError, match="IO-") as e1:
        s.finalize()
    with pytest.raises(OSError, match="IO-") as e2:
        s.finalize()
    assert type(e1.value) is type(e2.value) and str(e1.value) == str(e2.value)
    for call in (lambda: s.run(1), lambda: s.describe(), lambda: s.fields["rho"].host()):
        with pytest.raises(OSError) as e3:
            call()
        assert str(e3.value) == str(e1.value)
    assert s.time == 0
    blocker.unlink()
    s.finalize()
    s.run(3)
    assert s.time == 3
    assert (blocker / "out").is_dir() and (blocker / "out" / "run_manifest.toml").exists()

def _unit_cube(path, lo, hi):
    c = [[(lo, hi)[(n >> a) & 1][a] for a in range(3)] for n in range(8)]
    faces = [(0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6), (0, 1, 4), (1, 5, 4), (2, 6, 3), (3, 6, 7), (0, 4, 2), (2, 4, 6), (1, 3, 5), (3, 7, 5)]
    path.write_text("".join(f"v {x} {y} {z}\n" for x, y, z in c) + "".join(f"f {a + 1} {b + 1} {d + 1}\n" for a, b, d in faces))

def _wall_box(lb, sim):
    sim.geometry.add(lb.Box((-1.0, 9.5, -1.0), (17.0, 12.0, 9.0)), kind="moving_wall", velocity=(0.05, 0.0, 0.0))

def _wall_overlap(lb, sim):
    _wall_box(lb, sim)
    sim.geometry.add(lb.Box((3.0, 8.0, -1.0), (8.0, 12.0, 9.0)), kind="moving_wall", velocity=(0.0, 0.0, 0.03))
    sim.geometry.add(lb.Box((6.0, 8.0, -1.0), (11.0, 12.0, 9.0)), kind="wall")

def _wall_interpolated(lb, sim):
    _wall_box(lb, sim)
    sim.geometry.add(lb.Sphere((8.1, 4.2, 4.2), 2.3), kind="wall", interpolated=True)

def _wall_rotating(lb, sim):
    sim.geometry.add(lb.Box((5.7, 3.7, 1.7), (10.3, 6.3, 6.3)), kind="moving_wall", motion=lb.Motion(angle=([0.0, 100.0], [0.0, 1.0]), point=(8.0, 5.0, 4.0)))

INIT_ORDER = {
    "zero": (_wall_box, "0, 0, 0", (1, 1, 1)),
    "nonzero": (_wall_box, "0.02, 0.01, 0", (1, 1, 1)),
    "overlap": (_wall_overlap, "0.02, 0, 0", (1, 1, 1)),
    "interpolated": (_wall_interpolated, "0.02, 0, 0", (1, 1, 1)),
    "rotating": (_wall_rotating, "0.02, 0, 0", (1, 1, 1)),
    "blocks": (_wall_box, "0.02, 0, 0", (2, 1, 1)),
    "mesh": (None, "0.02, 0, 0", (1, 1, 1)),
}

@pytest.mark.parametrize("name", list(INIT_ORDER))
def test_moving_wall_velocity_does_not_depend_on_the_place_of_init(lb, device, tmp_path, name):
    add, init, blocks = INIT_ORDER[name]
    if name == "mesh":
        _unit_cube(tmp_path / "cube.obj", (4.6, 3.6, 2.6), (9.4, 7.4, 5.4))
        add = lambda lb, sim: sim.geometry.add(lb.Mesh(tmp_path / "cube.obj"), kind="moving_wall", velocity=(0.05, 0.0, 0.0))
    got = {}
    for order in ("init first", "shape first", "shape between"):
        sim = lb.Simulation(shape=(16, 12, 8), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device, blocks=blocks)
        if order == "shape between":
            sim.init("u", "0.1, 0.1, 0.1")
        if order != "init first":
            add(lb, sim)
        sim.init("u", init)
        sim.init("rho", "1 + 0.01*sin(2*pi*x/16)")
        if order == "init first":
            add(lb, sim)
        start = sim.fields["u"].host().copy()
        sim.run(20)
        got[order] = [start] + [sim.fields[f].host().copy() for f in ("u", "rho", "celltype")]
    start = got["init first"][0]
    if name != "rotating":
        assert np.any(np.all(start == np.float32((0.05, 0.0, 0.0)), axis=-1))
    for order in ("shape first", "shape between"):
        for a, b in zip(got["init first"], got[order]):
            assert np.array_equal(a, b), order

def closed_box(lb, device, lattice, shape, moving, **kw):
    sim = lb.Simulation(shape=shape, lattice=lattice, collision=lb.TRT(viscosity=0.05), devices=device, **kw)
    for face in ("x-", "x+", "y-", "y+", "z-", "z+")[:2 * len(shape)]:
        if face not in dict(moving):
            sim.boundary(face, lb.Wall())
    for face, velocity in moving:
        sim.boundary(face, lb.MovingWall(velocity))
    return sim

def fluid_mass(sim):
    fluid = (sim.fields["celltype"].host() & 7) == 0
    return sim.fields["rho"].host().astype(np.float64)[fluid].sum()

TWO_LIDS = [("y+", (0.1, 0.0, 0.0)), ("x+", (0.0, 0.1, 0.0))]
ROUNDED_LIDS = [("y+", (0.1, 1e-18, 0.0)), ("x+", (0.0, 0.1, 0.0))]
THREE_LIDS = [("x+", (0.0, 0.05, 0.03)), ("y+", (0.06, 0.0, -0.04)), ("z+", (0.02, 0.05, 0.0))]

@pytest.mark.parametrize("moving", [TWO_LIDS, TWO_LIDS[::-1], ROUNDED_LIDS, THREE_LIDS], ids=["y+ then x+", "x+ then y+", "rounded normal part", "three"])
@pytest.mark.parametrize("lattice", ["D2Q9", "D3Q15", "D3Q19", "D3Q27"])
def test_mass_is_constant_where_moving_walls_meet(lb, device, lattice, moving):
    if lattice == "D2Q9" and len(moving) == 3:
        moving = [("x+", (0.0, 0.05, 0.0)), ("y+", (0.06, 0.0, 0.0)), ("x-", (0.0, -0.08, 0.0))]
    sim = closed_box(lb, device, lattice, (18, 18) if lattice == "D2Q9" else (12, 12, 12), moving)
    before = fluid_mass(sim)
    sim.run(300)
    assert abs(fluid_mass(sim) / before - 1.0) < 1e-6
    assert np.max(np.abs(sim.fields["u"].host())) > 0.01

def test_edge_of_moving_walls_with_the_same_velocity_moves_with_them(lb, device):
    v = (0.0, 0.0, 0.05)
    sim = closed_box(lb, device, "D3Q19", (10, 10, 10), [("x+", v), ("y+", v)])
    u, ct = sim.fields["u"].host(), sim.fields["celltype"].host() & 7
    assert np.all(u[-1, -1, 1:-1] == np.float32(v))
    assert np.all(ct[-1, -1, 1:-1] == ct[-1, 5, 5])
    before = fluid_mass(sim)
    sim.run(300)
    assert abs(fluid_mass(sim) / before - 1.0) < 1e-6

@pytest.mark.parametrize("inlet_last", [False, True])
@pytest.mark.parametrize("factor", [1.0 + 1e-6, 1.5])
def test_edge_of_velocity_inlet_and_moving_walls_takes_the_later_declaration(lb, device, factor, inlet_last):
    v = 0.05
    sim = lb.Simulation(shape=(40, 14), lattice="D2Q9", collision=lb.TRT(viscosity=0.05), devices=device)
    faces = [("x-", lb.VelocityInlet((factor * v, 0.0, 0.0))), ("y-", lb.MovingWall((v, 0.0, 0.0))), ("y+", lb.MovingWall((v, 0.0, 0.0)))]
    for face, condition in faces[1:] + faces[:1] if inlet_last else faces:
        sim.boundary(face, condition)
    sim.boundary("x+", lb.PressureOutlet(density=1.0))
    sim.init("u", f"{v}, 0")
    u = sim.fields["u"].host()
    assert np.all(u[0, [0, -1], 0, 0] == np.float32(factor * v if inlet_last else v))
    if factor < 1.1:
        sim.run(1000)
        u = sim.fields["u"].host()[1:-1, 1:-1, 0]
        assert np.max(np.abs(u[..., 0] / v - 1.0)) < 1e-3 and np.max(np.abs(u[..., 1] / v)) < 1e-3

def test_edge_of_moving_walls_on_blocks_and_after_a_restart(lb, device, tmp_path):
    one = closed_box(lb, device, "D3Q19", (12, 12, 12), THREE_LIDS)
    split = closed_box(lb, device, "D3Q19", (12, 12, 12), THREE_LIDS, blocks=(2, 2, 1))
    split.checkpoint(str(tmp_path / "ck"), 1000000)
    before = fluid_mass(one)
    one.run(200)
    split.run(100)
    split.write_checkpoint()
    again = lb.Simulation.restart(str(tmp_path / "ck"), blocks=(1, 1, 2))
    again.run(100)
    for name in ("rho", "u", "celltype"):
        assert np.array_equal(one.fields[name].host(), again.fields[name].host())
    assert abs(fluid_mass(again) / before - 1.0) < 1e-6

@pytest.mark.parametrize("order", [1, -1])
def test_edge_of_moving_walls_takes_the_temperature_declared_last(lb, device, order):
    sim = lb.Simulation(shape=(12, 12), lattice="D2Q9", collision=lb.TRT(viscosity=0.05), devices=device)
    sim.add(lb.Thermal(alpha=0.05))
    for face in ("x-", "y-"):
        sim.boundary(face, lb.Wall())
    lids = [("y+", lb.MovingWall((0.1, 0.0, 0.0), temperature=1.5)), ("x+", lb.MovingWall((0.0, 0.1, 0.0), temperature=0.5))][::order]
    for face, condition in lids:
        sim.boundary(face, condition)
    assert sim.fields["T"].host()[-1, -1].ravel()[0] == np.float32(lids[-1][1].temperature)
    assert not np.any(sim.fields["u"].host()[-1, -1])
