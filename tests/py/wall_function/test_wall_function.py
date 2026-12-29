import re
import struct

import numpy as np
import pytest

from pyhelpers import ckpt_dir

def solid(sim, patch=0):
    return (np.asarray(sim.field("celltype", patch)) & 3) != 0

def channel(lb, device, wf, nu, g, n=(16, 28, 16), lo=1.5, H=24.0, storage="f32", u0=0.05, noise=0.0, subgrid=True, refine=False, collision=None):
    sim = lb.Simulation(shape=n, lattice="D3Q19", collision=collision or lb.Regularised(nu), storage=storage, devices=device)
    if subgrid:
        sim.add(lb.Subgrid("wale", 0.325))
    for a, b in ((-9, lo), (lo + H, n[1] + 9)):
        sim.geometry.add(lb.Box((-9, a, -9), (n[0] + 9, b, n[2] + 9)), interpolated=True, wall_function=wf)
    sim.add(lb.BodyForce((g, 0.0, 0.0)))
    k = 2 * np.pi
    s = f"max(0, min(1, min(y - {lo}, {lo + H} - y)/3))"
    sim.init("u", f"{u0}*{s} + {noise}*{s}*sin({k / n[0]}*x + {k / n[2]}*z), {noise}*{s}*cos({k / n[2]}*z), {noise}*{s}*sin({k / n[0]}*x)")
    if refine:
        sim.boundary("y-", lb.Wall())
        sim.boundary("y+", lb.Wall())
        sim.add_refinement((0, 0, 0), (n[0], 8, n[2]))
    return sim

def test_resolved_wall_stays_no_slip(lb, device):
    a, b = (channel(lb, device, wf, 0.01, 2 * 0.01 * 0.05 / 144, noise=0.002) for wf in (False, True))
    a.run(600)
    b.run(600)
    assert np.array_equal(np.asarray(a.field("u")), np.asarray(b.field("u")))
    w = b.wall_function()
    assert len(w["weight"]) == 2 * 16 * 16 and (w["weight"] == 0).all()

def test_friction_follows_the_law(lb, device):
    g = 1e-6
    sim = channel(lb, device, True, 1e-4, g, noise=0.004)
    f = ~solid(sim)
    momentum = lambda: float((np.asarray(sim.field("u"), dtype=np.float64)[..., 0] * np.asarray(sim.field("rho"), dtype=np.float64))[f].sum())
    mass0 = float(np.asarray(sim.field("rho"), dtype=np.float64)[f].sum())
    sim.run(6000)
    m0, law, felt = momentum(), [], []
    for _ in range(40):
        w = sim.wall_function()
        assert (w["weight"] > 0.99).all() and (w["share"] >= 0).all()
        law.append(w["stress"][:, 0].sum())
        felt.append(w["friction"][:, 0].sum())
        sim.run(50)
    lost = (g * f.sum() * 2000 - momentum() + m0) / 2000
    assert abs(np.mean(felt) / lost - 1.0) < 0.02, (np.mean(felt), lost)
    assert abs(np.mean(law) / lost - 1.0) < 0.05, (np.mean(law), lost)
    assert abs(np.asarray(sim.field("rho"), dtype=np.float64)[f].sum() / mass0 - 1.0) < 1e-5

def test_stress_is_the_law(lb, device):
    nu = 1e-4
    sim = channel(lb, device, 3.0, nu, 1e-6, noise=0.004)
    sim.run(600)
    w = sim.wall_function()
    np.testing.assert_allclose(w["distance"], 0.5, atol=1e-6)
    np.testing.assert_allclose(w["sample"], 3.0, atol=1e-6)
    np.testing.assert_allclose(np.abs(w["normal"][:, 1]), 1.0, atol=1e-6)
    u = np.asarray(sim.field("u"), dtype=np.float64)
    i, j, k = w["cell"].T
    up = w["normal"][:, 1].round().astype(int)
    us = 0.5 * (u[i, j + 2 * up, k] + u[i, j + 3 * up, k])
    us[:, 1] = 0.0
    speed, ut = np.linalg.norm(us, axis=1), w["u_tau"].astype(np.float64)
    y = ut * 3.0 / nu
    law = np.log1p(0.41 * y) / 0.41 + (5.2 - np.log(0.41) / 0.41) * (1 - np.exp(-y / 11) - y / 11 * np.exp(-y / 3))
    # the field u is one step newer than the velocity in the stress
    np.testing.assert_allclose(speed / ut, law, rtol=1e-2)
    np.testing.assert_allclose(w["stress"][:, 0], ut**2 / speed * us[:, 0], rtol=2e-2)

def test_normals_of_a_tilted_and_a_round_wall(lb, device):
    n = 32
    e = np.array([0.0, 2.0, 1.0]) / np.sqrt(5)
    sim = lb.Simulation(shape=(8, n, n), lattice="D3Q19", collision=lb.Regularised(1e-3), storage="f32", devices=device)
    sim.add(lb.Subgrid("wale", 0.325))
    for f in ("y-", "y+", "z-", "z+"):
        sim.boundary(f, lb.Wall())
    sim.geometry.add(lb.HalfSpace((0.0, 9.3, 5.0), tuple(e)), wall_function=True)
    w = sim.wall_function()
    y, z = w["cell"][:, 1], w["cell"][:, 2]
    np.testing.assert_allclose(w["normal"] @ e, 1.0, atol=1e-4)
    np.testing.assert_allclose(w["distance"], (y - 9.3) * e[1] + (z - 5.0) * e[2], atol=1e-3)
    c, R = 15.6, 12.3
    sim = lb.Simulation(shape=(8, n, n), lattice="D3Q19", collision=lb.Regularised(1e-3), storage="f32", devices=device)
    sim.add(lb.Subgrid("wale", 0.325))
    sim.geometry.add(lb.Box((-9, -9, -9), (99, 99, 99)) - lb.Cylinder((4, c, c), R, "x", 99), wall_function=True)
    w = sim.wall_function()
    d = w["cell"][:, 1:] - c
    r = np.hypot(*d.T)
    assert len(r) > 8 * 60
    np.testing.assert_allclose(w["distance"], R - r, atol=0.08)
    assert (-(w["normal"][:, 1:] * d).sum(1) / r > 0.99).all()

def test_corner_and_gap_are_left_plain(lb, device):
    sim = lb.Simulation(shape=(8, 20, 20), lattice="D3Q19", collision=lb.Regularised(1e-3), storage="f32", devices=device)
    sim.add(lb.Subgrid("wale", 0.325))
    sim.geometry.add(lb.Box((-9, -9, -9), (99, 99, 99)) - lb.Box((-9, 2.5, 2.5), (99, 16.5, 6.5)), wall_function=True)
    w = sim.wall_function()
    cells = {tuple(q) for q in w["cell"][:, 1:].tolist()}
    assert {(3, 3), (3, 6), (16, 3), (16, 6)}.isdisjoint(cells) and (9, 3) in cells
    m = (w["cell"][:, 1] > 6) & (w["cell"][:, 1] < 13)
    assert w["sample"][m].max() <= 2.0 + 1e-6

def test_refined_patch_and_restart(lb, device, tmp_path):
    kw = dict(noise=0.004, refine=True, storage="f16s_sr")
    a = channel(lb, device, True, 2e-4, 1e-6, **kw)
    a.checkpoint(tmp_path / "c", every=40)
    a.run(80)
    assert len(a.wall_function(0)["weight"]) == 16 * 16 and (a.wall_function(0)["cell"][:, 1] > 8).all()
    assert len(a.wall_function(1)["weight"]) == 32 * 32 and (a.wall_function(1)["weight"] > 0).all()
    b = lb.Simulation.restart(ckpt_dir(tmp_path / "c", 40))
    b.run(40)
    for p in (0, 1):
        assert np.array_equal(np.asarray(a.field("u", p)), np.asarray(b.field("u", p)))
        assert np.array_equal(a.wall_function(p)["stress"], b.wall_function(p)["stress"])

def test_refusals(lb, device):
    def case(collision, *parts, **kw):
        sim = lb.Simulation(shape=(8, 16, 16), lattice="D3Q19", collision=collision, devices=device)
        for q in parts:
            sim.add(q)
        sim.geometry.add(lb.Sphere((4, 8, 8), 3), **kw)
        return sim
    hrr, wale = lb.Regularised(0.01), lb.Subgrid("wale", 0.325)
    with pytest.raises(ValueError, match="BND-21"):
        case(hrr, wale, wall_function=9.0)
    with pytest.raises(TypeError, match="BND-21"):
        case(hrr, wale, wall_function="yes")
    for collision, parts, kw, word in ((hrr, (wale,), {"force": True}, "force"), (hrr, (), {}, "WALE"), (hrr, (lb.Subgrid("smagorinsky", 0.1),), {}, "WALE"), (lb.TRT(0.01), (wale,), {}, "regularised"), (lb.Cumulant(0.01), (wale,), {}, "regularised")):
        with pytest.raises(lb.ConfigurationError, match="BND-21.*" + word):
            case(collision, *parts, wall_function=True, **kw).run(1)

def test_little_damping_is_refused(lb, device):
    for sigma in (0.92, 1.0):
        with pytest.raises(lb.ConfigurationError, match="BND-21.*sigma"):
            channel(lb, device, True, 1e-4, 1e-6, collision=lb.Regularised(1e-4, sigma=sigma)).run(1)
        channel(lb, device, False, 1e-4, 1e-6, collision=lb.Regularised(1e-4, sigma=sigma)).run(1)
    sim = channel(lb, device, True, 1e-4, 1e-6)
    sim.run(1)
    with pytest.raises(ValueError, match="BND-21.*reg_sigma"):
        sim.set_parameter("reg_sigma", 0.95)
    sim.set_parameter("reg_sigma", 0.8)
    sim.run(1)

def test_sigma_limit_after_a_restart(lb, device, tmp_path):
    a = channel(lb, device, True, 1e-4, 1e-6, n=(8, 28, 8))
    a.checkpoint(tmp_path / "c", every=2)
    a.set_parameter("reg_sigma", 0.625)
    a.run(2)
    b = lb.Simulation.restart(ckpt_dir(tmp_path / "c", 2))
    with pytest.raises(ValueError, match="BND-21.*reg_sigma"):
        b.set_parameter("reg_sigma", 0.95)
    b.set_parameter("reg_sigma", 0.8)
    b.run(1)
    text = ckpt_dir(tmp_path / "c", 2) / "checkpoint.toml"
    old, new = (struct.pack(">d", v).hex() for v in (0.625, 1.0))
    stored = text.read_text(encoding="utf-8")
    assert old in stored.lower()
    text.write_text(re.sub(old, new, stored, flags=re.IGNORECASE), encoding="utf-8", newline="\n")
    with pytest.raises(lb.ConfigurationError, match="BND-21.*reg_sigma"):
        lb.Simulation.restart(ckpt_dir(tmp_path / "c", 2))

def test_blocks_are_refused(lb, device):
    sim = lb.Simulation(shape=(16, 28, 8), lattice="D3Q19", collision=lb.Regularised(1e-4), devices=device, blocks=(2, 1, 1))
    sim.add(lb.Subgrid("wale", 0.325))
    sim.geometry.add(lb.Box((-9, -9, -9), (25, 1.5, 17)), wall_function=True)
    with pytest.raises(lb.ConfigurationError, match="more than one block"):
        sim.run(1)

def test_restart_on_a_single_grid(lb, device, tmp_path):
    a = channel(lb, device, True, 1e-4, 1e-6, noise=0.004)
    a.checkpoint(tmp_path / "c", every=100)
    a.run(200)
    b = lb.Simulation.restart(ckpt_dir(tmp_path / "c", 100))
    line = [q for q in a.describe().splitlines() if q.startswith("boundary.wall_function: patch 0")]
    assert len(line) == 1 and line[0] in b.describe().splitlines()
    b.run(100)
    assert np.array_equal(np.asarray(a.field("u")), np.asarray(b.field("u")))
    wa, wb = a.wall_function(), b.wall_function()
    assert all(np.array_equal(wa[k], wb[k]) for k in wa) and (wa["weight"] > 0.5).all()

def test_two_dimensions(lb, device):
    g, n = 1e-6, (32, 28, 1)
    sim = lb.Simulation(shape=n, lattice="D2Q9", collision=lb.Regularised(1e-4), storage="f32", devices=device)
    sim.add(lb.Subgrid("wale", 0.325))
    for a, b in ((-9, 1.5), (25.5, 37)):
        sim.geometry.add(lb.Box((-9, a, -9), (41, b, 9)), wall_function=True)
    sim.add(lb.BodyForce((g, 0.0, 0.0)))
    sim.init("u", "0.05*max(0, min(1, min(y - 1.5, 25.5 - y)/3)), 0")
    f = ~solid(sim)
    momentum = lambda: float((np.asarray(sim.field("u"), dtype=np.float64)[..., 0] * np.asarray(sim.field("rho"), dtype=np.float64))[f].sum())
    sim.run(3000)
    m0, felt = momentum(), []
    for _ in range(20):
        w = sim.wall_function()
        felt.append(w["friction"][:, 0].sum())
        sim.run(50)
    assert len(w["weight"]) == 64 and (w["weight"] > 0.99).all()
    lost = (g * f.sum() * 1000 - momentum() + m0) / 1000
    assert abs(np.mean(felt) / lost - 1.0) < 0.03, (np.mean(felt), lost)

def test_reversed_flow_at_the_wall_gets_no_wall_function(lb, device):
    sim = channel(lb, device, True, 1e-4, 0.0)
    sim.run(500)
    w = sim.wall_function()
    assert (w["weight"] > 0.99).all()
    u = np.asarray(sim.field("u"), dtype=np.float64)[..., 0].mean(axis=(0, 2))
    turn = 0.5 * (u[3] + u[6])
    sim.set_parameter("body_force", (-turn / 100, 0.0, 0.0))
    sim.run(100)
    sim.set_parameter("body_force", (0.0, 0.0, 0.0))
    u = np.asarray(sim.field("u"), dtype=np.float64)[..., 0].mean(axis=(0, 2))
    assert u[3] < 0 < u[6], u[:8]
    sim.run(600)
    u = np.asarray(sim.field("u"), dtype=np.float64)[..., 0].mean(axis=(0, 2))
    assert u[3] < 0 < u[6], u[:8]
    w = sim.wall_function()
    assert (w["weight"] == 0).all() and (w["share"] == 0).all()

def test_mass_at_a_round_wall(lb, device):
    n, c, R, k = 32, 15.6, 12.3, 2 * np.pi / 32
    def drift(wf):
        sim = lb.Simulation(shape=(n, n, n), lattice="D3Q19", collision=lb.Regularised(1e-4), storage="f32", devices=device)
        sim.add(lb.Subgrid("wale", 0.325))
        sim.geometry.add(lb.Box((-9, -9, -9), (99, 99, 99)) - lb.Cylinder((16, c, c), R, "x", 99), interpolated=True, wall_function=wf)
        sim.add(lb.BodyForce((1e-6, 0.0, 0.0)))
        s = f"max(0, min(1, ({R} - sqrt((y - {c})*(y - {c}) + (z - {c})*(z - {c})))/3))"
        sim.init("u", f"0.05*{s}, 0.004*{s}*sin({k}*x), 0.004*{s}*cos({k}*x)")
        f = ~solid(sim)
        mass = lambda: float(np.asarray(sim.field("rho"), dtype=np.float64)[f].sum())
        sim.run(200)
        m0 = mass()
        sim.run(4000)
        return mass() / m0 - 1.0, sim
    plain, _ = drift(False)
    law, sim = drift(True)
    assert (sim.wall_function()["weight"] > 0.9).mean() > 0.9
    assert abs(law) < 1e-4, (law, plain)

@pytest.mark.parametrize("wall_at, side", [("lower", 6), ("upper", 6), ("lower", 7), ("upper", 7)])
def test_patch_edge_near_the_wall_is_refused(lb, device, wall_at, side):
    """walls at 1.5 and 25.5: a patch of 6 rows ends 4 coarse (8 fine) cells from the wall, one of 7 rows 10 fine cells"""
    def case(wf):
        sim = lb.Simulation(shape=(16, 28, 16), lattice="D3Q19", collision=lb.Regularised(1e-4), devices=device)
        sim.add(lb.Subgrid("wale", 0.325))
        for a, b in ((-9, 1.5), (25.5, 37)):
            sim.geometry.add(lb.Box((-9, a, -9), (25, b, 25)), interpolated=True, wall_function=wf)
        sim.boundary("y-", lb.Wall())
        sim.boundary("y+", lb.Wall())
        sim.add_refinement((0, 0, 0) if wall_at == "lower" else (0, 28 - side, 0), (16, side, 16) if wall_at == "lower" else (16, 28, 16))
        return sim
    if side == 7:
        case(True).run(1)
        return
    with pytest.raises(lb.ConfigurationError, match="BND-21.*only 8 cells.*edge of the patch"):
        case(True).run(1)
    case(False).run(1)
