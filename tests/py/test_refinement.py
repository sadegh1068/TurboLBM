import tomllib

import numpy as np
import pytest
import turbolbm as lb

def _dev():
    return "auto"

def test_hierarchy_validation_and_metadata():
    sim = lb.Simulation(shape=(32, 32), lattice="D2Q9", collision=lb.SRT(viscosity=0.1), devices=_dev())
    p1 = sim.add_refinement((8, 8), (24, 24))
    assert p1 == 1
    p2 = sim.add_refinement((4, 4), (28, 28), parent=p1)
    assert p2 == 2

    patches = sim.patches
    assert len(patches) == 3
    assert patches[0]["level"] == 0 and patches[0]["dx"] == 1.0 and patches[0]["interior"] == (32, 32, 1)
    assert patches[1]["level"] == 1 and patches[1]["dx"] == 0.5 and patches[1]["interior"] == (32, 32, 1)
    assert patches[2]["level"] == 2 and patches[2]["dx"] == 0.25 and patches[2]["interior"] == (48, 48, 1)

    with pytest.raises(lb.ConfigurationError):
        sim.add_refinement((0, 0), (10, 10), parent=p1)

    sim2 = lb.Simulation(shape=(32, 32), lattice="D2Q9", collision=lb.SRT(viscosity=0.1), devices=_dev())
    sim2.add_refinement((4, 4), (16, 16))
    with pytest.raises(lb.ConfigurationError):
        sim2.add_refinement((12, 12), (24, 24))

@pytest.mark.parametrize("lattice,shape,lo,hi,collision,storage", [
    ("D2Q9", (32, 32), (8, 8), (24, 24), lb.SRT(viscosity=0.1), "f32"),
    ("D2Q9", (32, 32), (8, 8), (24, 24), lb.TRT(viscosity=0.1), "f16s"),
    ("D2Q9", (32, 32), (8, 8), (24, 24), lb.Regularised(viscosity=0.1, sigma=0.9), "f32"),
    ("D3Q19", (20, 20, 20), (5, 5, 5), (15, 15, 15), lb.SRT(viscosity=0.1), "f32"),
])
def test_rest_state_zero_spurious_velocity(lattice, shape, lo, hi, collision, storage):
    sim = lb.Simulation(shape=shape, lattice=lattice, collision=collision, storage=storage, devices=_dev())
    p1 = sim.add_refinement(lo, hi)
    sim.run(20)
    assert sim.time == 20
    assert sim.patches[p1]["step"] == 40

    for pid in (0, p1):
        rho = sim.field("rho", patch=pid)
        u = sim.field("u", patch=pid)
        assert np.max(np.abs(rho - 1.0)) < 1e-5
        assert np.max(np.abs(u)) < 1e-5

def _poiseuille_analytic(y, H, force_x, nu):
    s = y - 0.5
    return (force_x / (2.0 * nu)) * s * (H - s)

def test_poiseuille_2d_wall_touching_and_interior_refinement():
    Nx, Ny = 40, 20
    H = Ny - 2
    nu = 0.1
    u_max_target = 0.04
    fx = 8.0 * nu * u_max_target / (H * H)

    sim_a = lb.Simulation(shape=(Nx, Ny), lattice="D2Q9", collision=lb.TRT(viscosity=nu), devices=_dev())
    sim_a.boundary("y-", lb.Wall())
    sim_a.boundary("y+", lb.Wall())
    sim_a.add(lb.BodyForce((fx, 0.0, 0.0)))
    p1 = sim_a.add_refinement((0, 0), (Nx // 2, Ny))
    sim_a.run(3500)

    u0 = sim_a.field("u", patch=0)[:, :, 0, 0]
    u1 = sim_a.field("u", patch=p1)[:, :, 0, 0]
    info1 = sim_a.patches[p1]

    yf = info1["origin"][1] + np.arange(info1["interior"][1]) * info1["dx"]
    fluid_f = (yf > 0.5) & (yf < 0.5 + H)
    u_exact_f = _poiseuille_analytic(yf[fluid_f], H, fx, nu)
    err_f = np.max(np.abs(u1[:, fluid_f] - u_exact_f[None, :])) / u_max_target
    print(f"  [Poiseuille wall-touching] fine err={err_f:.4%}", end="")
    assert err_f < 0.005, f"Wall-touching fine Poiseuille error {err_f:.4%}"

    yc = np.arange(1, Ny - 1, dtype=np.float64)
    u_exact_c = _poiseuille_analytic(yc, H, fx, nu)
    err_c = np.max(np.abs(u0[Nx // 2:, 1:Ny - 1] - u_exact_c[None, :])) / u_max_target
    print(f" coarse err={err_c:.4%}", end="")
    assert err_c < 0.005, f"Coarse Poiseuille error {err_c:.4%}"

    uy1 = sim_a.field("u", patch=p1)[:, fluid_f, 0, 1]
    assert np.max(np.abs(uy1)) / u_max_target < 0.005

    sim_b = lb.Simulation(shape=(Nx, Ny), lattice="D2Q9", collision=lb.TRT(viscosity=nu), devices=_dev())
    sim_b.boundary("y-", lb.Wall())
    sim_b.boundary("y+", lb.Wall())
    sim_b.add(lb.BodyForce((fx, 0.0, 0.0)))
    pb = sim_b.add_refinement((10, 4), (30, 16))
    sim_b.run(3500)

    ub = sim_b.field("u", patch=pb)[:, :, 0, 0]
    infob = sim_b.patches[pb]
    yfb = infob["origin"][1] + np.arange(infob["interior"][1]) * infob["dx"]
    u_exact_b = _poiseuille_analytic(yfb, H, fx, nu)
    err_b = np.max(np.abs(ub - u_exact_b[None, :])) / u_max_target
    print(f" interior err={err_b:.4%}")
    assert err_b < 0.005, f"Interior-box fine Poiseuille error {err_b:.4%}"

def test_poiseuille_2d_three_levels():
    Nx, Ny = 32, 20
    H = Ny - 2
    nu = 0.08
    u_max_target = 0.03
    fx = 8.0 * nu * u_max_target / (H * H)

    sim = lb.Simulation(shape=(Nx, Ny), lattice="D2Q9", collision=lb.TRT(viscosity=nu), devices=_dev())
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.add(lb.BodyForce((fx, 0.0, 0.0)))
    p1 = sim.add_refinement((6, 3), (26, 17))
    p2 = sim.add_refinement((6, 4), (34, 24), parent=p1)

    sim.run(3500)
    assert sim.patches[0]["step"] == 3500
    assert sim.patches[p1]["step"] == 7000
    assert sim.patches[p2]["step"] == 14000

    for pid in (p1, p2):
        info = sim.patches[pid]
        u = sim.field("u", patch=pid)[:, :, 0, 0]
        y = info["origin"][1] + np.arange(info["interior"][1]) * info["dx"]
        u_exact = _poiseuille_analytic(y, H, fx, nu)
        err = np.max(np.abs(u - u_exact[None, :])) / u_max_target
        print(f"  [3-level L{info['level']}] err={err:.4%}", end="")
        assert err < 0.005, f"Level {info['level']} Poiseuille error {err:.4%}"
    print()

def test_convected_vortex_across_interface():
    Nx, Ny = 64, 64
    nu = 0.04
    U0 = 0.05
    beta = 0.02
    rc = 6.0
    xc0, yc0 = 18.0, 32.0

    expr_u = (
        "U0 - beta * ((y - yc) / rc) * exp(-0.5 * (((x - xc) / rc) * ((x - xc) / rc) + ((y - yc) / rc) * ((y - yc) / rc))), "
        "beta * ((x - xc) / rc) * exp(-0.5 * (((x - xc) / rc) * ((x - xc) / rc) + ((y - yc) / rc) * ((y - yc) / rc)))"
    )
    expr_rho = "1.0 - 1.5 * beta * beta * exp(-(((x - xc) / rc) * ((x - xc) / rc) + ((y - yc) / rc) * ((y - yc) / rc)))"
    consts = {"U0": U0, "beta": beta, "rc": rc, "xc": xc0, "yc": yc0}

    sim_mr = lb.Simulation(shape=(Nx, Ny), lattice="D2Q9", collision=lb.Regularised(viscosity=nu, sigma=0.9), devices=_dev())
    sim_mr.init("u", expr_u, **consts)
    sim_mr.init("rho", expr_rho, **consts)
    p1 = sim_mr.add_refinement((24, 16), (48, 48))

    sim_ref = lb.Simulation(shape=(2 * Nx, 2 * Ny), lattice="D2Q9", collision=lb.Regularised(viscosity=2.0 * nu, sigma=0.9), devices=_dev())
    expr_u_ref = (
        "U0 - beta * (((0.5*y - 0.25) - yc) / rc) * exp(-0.5 * ((((0.5*x - 0.25) - xc) / rc) * (((0.5*x - 0.25) - xc) / rc) + (((0.5*y - 0.25) - yc) / rc) * (((0.5*y - 0.25) - yc) / rc))), "
        "beta * (((0.5*x - 0.25) - xc) / rc) * exp(-0.5 * ((((0.5*x - 0.25) - xc) / rc) * (((0.5*x - 0.25) - xc) / rc) + (((0.5*y - 0.25) - yc) / rc) * (((0.5*y - 0.25) - yc) / rc)))"
    )
    expr_rho_ref = "1.0 - 1.5 * beta * beta * exp(-((((0.5*x - 0.25) - xc) / rc) * (((0.5*x - 0.25) - xc) / rc) + (((0.5*y - 0.25) - yc) / rc) * (((0.5*y - 0.25) - yc) / rc)))"
    sim_ref.init("u", expr_u_ref, **consts)
    sim_ref.init("rho", expr_rho_ref, **consts)

    rho_init = sim_mr.field("rho", patch=0)
    mass_init = float(np.sum(rho_init, dtype=np.float64))

    sim_mr.run(400)
    sim_ref.run(800)

    u_fine = sim_mr.field("u", patch=p1)[:, :, 0, :]
    u_ref_slice = sim_ref.field("u", patch=0)[48:96, 32:96, 0, :]
    l2_entry = np.linalg.norm(u_fine - u_ref_slice) / np.linalg.norm(u_ref_slice)
    assert l2_entry < 0.015, f"Vortex entry L2 error {l2_entry:.4%}"

    sim_mr.run(400)
    sim_ref.run(800)

    u_coarse = sim_mr.field("u", patch=0)[:, :, 0, :]
    u_ref_full = sim_ref.field("u", patch=0)[:, :, 0, :]
    u_ref_c = 0.25 * (
        u_ref_full[0::2, 0::2] + u_ref_full[1::2, 0::2] +
        u_ref_full[0::2, 1::2] + u_ref_full[1::2, 1::2]
    )
    l2_exit = np.linalg.norm(u_coarse - u_ref_c) / np.linalg.norm(u_ref_c)
    assert l2_exit < 0.02, f"Vortex exit L2 error {l2_exit:.4%}"

    mass_end = float(np.sum(sim_mr.field("rho", patch=0), dtype=np.float64))
    vortex_deficit = abs(mass_init - float(Nx * Ny))
    assert abs(mass_end - mass_init) < 0.15 * vortex_deficit, (
        f"Mass drift {abs(mass_end - mass_init):.3e} exceeds 15% of vortex mass deficit {vortex_deficit:.3e}"
    )

@pytest.mark.parametrize("collision,subgrid", [
    (lb.SRT(viscosity=0.05), lb.Subgrid("smagorinsky", 0.15)),
    (lb.MRT(viscosity=0.05), None),
    (lb.Regularised(viscosity=0.05, sigma=1.0), None),
    (lb.Regularised(viscosity=0.05, sigma=0.9), lb.Subgrid("wale", 0.5)),
])
def test_collision_and_subgrid_composition(collision, subgrid):
    sim = lb.Simulation(shape=(32, 20), lattice="D2Q9", collision=collision, devices=_dev())
    if subgrid is not None:
        sim.add(subgrid)
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.add(lb.BodyForce((1e-4, 0.0, 0.0)))
    p1 = sim.add_refinement((8, 4), (24, 16))
    sim.run(100)
    u1 = sim.field("u", patch=p1)
    assert np.all(np.isfinite(u1))
    assert np.mean(u1[:, :, 0, 0]) > 0.0

def test_coarse_open_boundary_with_interior_refinement():
    sim = lb.Simulation(shape=(48, 24), lattice="D2Q9", collision=lb.Regularised(viscosity=0.05, sigma=0.9), devices=_dev())
    sim.add(lb.Subgrid("wale", 0.5))
    sim.boundary("x-", lb.EquilibriumBoundary(1.0, (0.04, 0.0, 0.0)))
    sim.boundary("x+", lb.CharacteristicBoundary(sigma=0.25))
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.geometry.add(lb.Cylinder(center=(16.0, 12.0, 0.0), radius=2.5, axis=2), kind="wall", force=True)
    p1 = sim.add_refinement((10, 4), (30, 20))
    sim.run(100)
    u1 = sim.field("u", patch=p1)
    assert np.all(np.isfinite(u1))

def test_3d_d3q19_poiseuille_and_body_force():
    Nx, Ny, Nz = 24, 16, 16
    H = Ny - 2
    nu = 0.1
    u_max = 0.03
    fx = 8.0 * nu * u_max / (H * H)

    sim = lb.Simulation(shape=(Nx, Ny, Nz), lattice="D3Q19", collision=lb.TRT(viscosity=nu), devices=_dev())
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.add(lb.BodyForce((fx, 0.0, 0.0)))
    p1 = sim.add_refinement((6, 3, 4), (18, 13, 12))
    sim.run(1800)

    info = sim.patches[p1]
    u1 = sim.field("u", patch=p1)[:, :, :, 0]
    assert np.all(np.isfinite(u1))
    yf = info["origin"][1] + np.arange(info["interior"][1]) * info["dx"]
    u_exact = _poiseuille_analytic(yf, H, fx, nu)
    err = np.max(np.abs(u1 - u_exact[None, :, None])) / u_max
    print(f"  [3D D3Q19 Poiseuille] err={err:.4%}")
    assert err < 0.005, f"3D D3Q19 fine Poiseuille error {err:.4%}"

    sim_s = lb.Simulation(shape=(24, 24, 24), lattice="D3Q19", collision=lb.SRT(viscosity=0.15), devices=_dev())
    sim_s.init("u", "0.02, 0, 0")
    sim_s.add(lb.BodyForce((2e-5, 0.0, 0.0)))
    body = sim_s.geometry.add(lb.Sphere(center=(12.0, 12.0, 12.0), radius=2.5), kind="wall", force=True)
    sim_s.add_refinement((6, 6, 6), (18, 18, 18))
    sim_s.run(50)
    fval = sim_s.forces(body)
    assert fval["links"] > 0
    assert np.all(np.isfinite(fval["force"]))
    assert fval["force"][0] > 0.0

def test_rejected_refinement_does_not_poison_simulation():
    sim = lb.Simulation(shape=(32, 32), lattice="D2Q9", collision=lb.SRT(viscosity=0.1), devices=_dev())
    p1 = sim.add_refinement((8, 8), (24, 24))
    assert p1 == 1
    with pytest.raises(lb.ConfigurationError):
        sim.add_refinement((0, 0), (10, 10), parent=p1)
    assert len(sim.patches) == 2
    p2 = sim.add_refinement((4, 4), (28, 28), parent=p1)
    assert p2 == 2
    assert len(sim.patches) == 3
    sim.run(5)
    assert sim.time == 5

def test_poiseuille_patch_one_cell_from_wall_preserves_noslip():
    Nx, Ny = 32, 18
    H = Ny - 2
    nu = 0.1
    u_max = 0.03
    fx = 8.0 * nu * u_max / (H * H)

    sim = lb.Simulation(shape=(Nx, Ny), lattice="D2Q9", collision=lb.TRT(viscosity=nu), devices=_dev())
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.add(lb.BodyForce((fx, 0.0, 0.0)))
    p1 = sim.add_refinement((6, 1), (26, Ny - 1))
    sim.run(2500)

    info = sim.patches[p1]
    u1 = sim.field("u", patch=p1)[:, :, 0, 0]
    yf = info["origin"][1] + np.arange(info["interior"][1]) * info["dx"]
    u_exact = _poiseuille_analytic(yf, H, fx, nu)
    err = np.max(np.abs(u1 - u_exact[None, :])) / u_max
    assert err < 0.008, f"Patch 1 cell from wall lost no-slip (err={err:.4%})"

def test_two_array_streaming_refused_with_refinement():
    sim = lb.Simulation(
        shape=(32, 32), lattice="D2Q9", collision=lb.SRT(viscosity=0.1),
        streaming="two_array", devices=_dev(),
    )
    sim.add_refinement((8, 8), (24, 24))
    with pytest.raises(lb.ConfigurationError):
        sim.finalize()

def test_runtime_omega_change_rescales_fine_patch():
    Nx, Ny = 32, 18
    H = Ny - 2
    nu_init = 0.1
    nu_new = 0.2
    u_max_init = 0.04
    fx = 8.0 * nu_init * u_max_init / (H * H)

    sim = lb.Simulation(shape=(Nx, Ny), lattice="D2Q9", collision=lb.SRT(viscosity=nu_init), devices=_dev())
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.add(lb.BodyForce((fx, 0.0, 0.0)))
    p1 = sim.add_refinement((6, 3), (26, Ny - 3))
    sim.run(200)

    omega_new = 1.0 / (3.0 * nu_new + 0.5)
    sim.set_parameter("omega", [omega_new])
    sim.run(2500)

    info = sim.patches[p1]
    u1 = sim.field("u", patch=p1)[:, :, 0, 0]
    yf = info["origin"][1] + np.arange(info["interior"][1]) * info["dx"]
    u_exact_new = _poiseuille_analytic(yf, H, fx, nu_new)
    u_max_new = 0.5 * u_max_init
    err = np.max(np.abs(u1 - u_exact_new[None, :])) / u_max_new
    assert err < 0.01, f"Runtime omega rescale failed on fine patch (err={err:.4%})"

def test_refined_output_and_clean_checkpoint_refusal(tmp_path):
    out_dir = tmp_path / "ref_out"
    sim = lb.Simulation(shape=(32, 32), lattice="D2Q9", collision=lb.SRT(viscosity=0.1), devices=_dev())
    sim.add_refinement((8, 8), (24, 24))
    sim.output.add(lb.Fields(str(out_dir), fields=["rho", "u"], every=5, formats=("vtkhdf",)))
    sim.run(10)

    files = sorted(out_dir.glob("fields_*.vtkhdf"))
    assert len(files) == 2, f"Expected 2 VTKHDF output files, got {files}"

    with pytest.raises(ValueError, match="IO-22"):
        sim.write_checkpoint()

    sim_ck = lb.Simulation(shape=(32, 32), lattice="D2Q9", collision=lb.SRT(viscosity=0.1), devices=_dev())
    sim_ck.add_refinement((8, 8), (24, 24))
    sim_ck.checkpoint(str(tmp_path / "ck"), every=5)
    sim_ck.run(10)
    assert sorted(p.name for p in (tmp_path / "ck").iterdir() if p.name.startswith("ckpt_")) == ["ckpt_000000000005", "ckpt_000000000010"]

def _manifest(directory):
    with open(directory / "run_manifest.toml", "rb") as f:
        return tomllib.load(f)

def _manifest_case(out_dir, refined):
    sim = lb.Simulation(shape=(32, 32), lattice="D2Q9", collision=lb.SRT(viscosity=0.1), devices=_dev())
    if refined:
        sim.add_refinement((8, 8), (24, 24))
    sim.output.add(lb.Fields(str(out_dir), fields=["rho", "u"], every=5, formats=("vtkhdf",)))
    return sim

def test_refined_run_manifest(tmp_path):
    out_dir = tmp_path / "ref"
    sim = _manifest_case(out_dir, True)
    sim.finalize()
    m0 = _manifest(out_dir)
    assert m0["run"]["status"] == "running"
    assert "ended_utc" not in m0["run"]

    sim.run(10)
    m = _manifest(out_dir)
    assert m["run"]["status"] == "completed" and m["run"]["last_step"] == 10
    assert m["run"]["ended_utc"]
    assert len(m["block"]) == 1 and m["block"][0]["owned"] == [32, 32, 1]
    assert len(m["device"]) == 1 and m["device"][0]["blocks"] == [0]

    plain_dir = tmp_path / "plain"
    plain = _manifest_case(plain_dir, False)
    plain.run(10)
    assert m["model"] == _manifest(plain_dir)["model"]

def test_refined_run_manifest_stopped(tmp_path):
    out_dir = tmp_path / "ref"
    sim = _manifest_case(out_dir, True)
    sim.finalize()
    (out_dir / "STOP").write_text("stop\n")
    sim.run(300)
    m = _manifest(out_dir)
    assert m["run"]["status"] == "stopped"
    assert 0 < m["run"]["last_step"] < 300 and m["run"]["last_step"] == sim.time
    assert m["run"]["ended_utc"]

def test_sparse_shell_snapshot_avoids_full_volume_copy():
    import re
    sim = lb.Simulation(shape=(36, 36, 36), lattice="D3Q19", collision=lb.SRT(viscosity=0.1), devices=_dev())
    sim.add_refinement((6, 6, 6), (30, 30, 30))
    desc = sim.describe()
    m = re.search(r"snap\s+(\d+)", desc)
    assert m is not None, f"Could not find snap count in describe():\n{desc}"
    snap_cells = int(m.group(1))
    old_bbox_cells = 28 ** 3
    assert snap_cells < 0.60 * old_bbox_cells, (
        f"Expected sparse hollow shell (< 60% of {old_bbox_cells}), got {snap_cells}"
    )

@pytest.mark.parametrize("subgrid", [
    lb.Subgrid("smagorinsky", 0.18),
    lb.Subgrid("wale", 0.5),
])
def test_les_interface_local_tau_eff_high_shear_channel(subgrid):
    Nx, Ny, Nz = 24, 18, 12
    nu = 0.004
    fx = 3.0e-5
    sim = lb.Simulation(shape=(Nx, Ny, Nz), lattice="D3Q19", collision=lb.Regularised(viscosity=nu, sigma=0.9), devices=_dev())
    sim.add(subgrid)
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.add(lb.BodyForce((fx, 0.0, 0.0)))
    p1 = sim.add_refinement((4, 3, 0), (20, Ny - 3, Nz))
    sim.run(200)
    u0 = sim.field("u", patch=0)
    u1 = sim.field("u", patch=p1)
    assert np.all(np.isfinite(u0)) and np.all(np.isfinite(u1))
    assert float(np.mean(u1[:, :, :, 0])) > 0.0
    assert abs(float(np.mean(u1[0, :, :, 0])) - float(np.mean(u0[3, 3:Ny - 3, :, 0]))) / max(1e-6, float(np.mean(u1[:, :, :, 0]))) < 0.08

def _plug_flow(lattice, patch, inlet="face", u=0.02):
    d = 2 if lattice == "D2Q9" else 3
    sim = lb.Simulation(shape=(48, 8, 8)[:d], lattice=lattice, collision=lb.SRT(viscosity=0.05), devices=_dev())
    sim.init("u", f"{u}, 0" + ", 0" * (d - 2))
    if inlet == "face":
        sim.boundary("x-", lb.VelocityInlet((u, 0, 0)))
    else:
        sim.boundary("x-", lb.Wall())
        sim.geometry.add(lb.Box((0.5, -1, -1), (1.5, 9, 9)), kind="moving_wall", velocity=(u, 0, 0))
    sim.boundary("x+", lb.PressureOutlet(density=1.0))
    sim.add_refinement((patch[0], 0, 0)[:d], (patch[1], 8, 8)[:d])
    return sim

def _check_plug_flow(sim, u=0.02):
    sim.run(600)
    coarse, fine = sim.field("u")[40:45, ..., 0], sim.field("u", patch=1)[..., 0]
    assert np.abs(coarse / u - 1).max() < 1e-3
    assert np.abs(fine / u - 1).max() < 1e-3

@pytest.mark.parametrize("lattice", ["D2Q9", "D3Q19"])
@pytest.mark.parametrize("start", [2, 3, 4])
def test_patch_near_velocity_inlet_keeps_the_flow_rate(lattice, start):
    _check_plug_flow(_plug_flow(lattice, (start, 36)))

def test_patch_near_moving_wall_shape_keeps_the_flow_rate():
    _check_plug_flow(_plug_flow("D3Q19", (3, 36), inlet="shape"))

def test_distance_between_patch_and_inlet_or_pressure_outlet():
    _plug_flow("D2Q9", (2, 44)).finalize()
    for patch in ((1, 44), (2, 45)):
        with pytest.raises(lb.ConfigurationError, match="clear cells"):
            _plug_flow("D2Q9", patch).finalize()

def test_distance_between_patch_edge_and_moving_wall_inside():
    for lo, accepted in ((9.6, True), (9.1, False)):
        sim = lb.Simulation(shape=(32, 32), lattice="D2Q9", collision=lb.SRT(viscosity=0.05), devices=_dev())
        sim.geometry.add(lb.Box((lo, 14, -1), (12, 18, 1)), kind="moving_wall", velocity=(0, 0.02, 0))
        sim.add_refinement((8, 8), (24, 24))
        if accepted:
            sim.finalize()
        else:
            with pytest.raises(lb.ConfigurationError, match="clear cells"):
                sim.finalize()

@pytest.mark.parametrize("init", ["0, 0", "0.02, 0.01"])
def test_moving_wall_velocity_does_not_depend_on_the_place_of_init_with_a_patch(init):
    got = []
    for first in (True, False):
        sim = lb.Simulation(shape=(32, 32), lattice="D2Q9", collision=lb.SRT(viscosity=0.05), devices=_dev())
        if first:
            sim.init("u", init)
        sim.geometry.add(lb.Box((14, 14, -1), (18, 18, 1)), kind="moving_wall", velocity=(0, 0.05, 0))
        if not first:
            sim.init("u", init)
        sim.add_refinement((8, 8), (24, 24))
        start = [sim.field("u", patch=p).copy() for p in (0, 1)]
        sim.run(20)
        got.append(start + [sim.field(f, patch=p).copy() for f in ("u", "rho") for p in (0, 1)])
    for u in got[0][:2]:
        assert np.any(np.all(u[..., :2] == np.float32((0, 0.05)), axis=-1))
    for a, b in zip(*got):
        assert np.array_equal(a, b)

@pytest.mark.parametrize("shape,patches", [
    ((44, 36, 28), [((10, 9, 9), (14, 13, 13), 0), ((14, 4, 4), (36, 32, 24), 0)]),
    ((44, 36, 28), [((14, 4, 4), (36, 32, 24), 0), ((10, 9, 9), (14, 13, 13), 0)]),
    ((20, 16, 14), [((3, 3, 3), (17, 13, 11), 0), ((7, 8, 6), (11, 12, 10), 1), ((11, 3, 3), (25, 17, 13), 1)]),
])
def test_touching_patches_do_not_depend_on_how_the_run_is_split(shape, patches):
    def velocities(chunks):
        sim = lb.Simulation(shape=shape, lattice="D3Q19", collision=lb.TRT(viscosity=0.02), devices=_dev())
        sim.init("u", "0.08*sin(2*pi*y/Ny), 0.05*sin(2*pi*z/Nz), 0.04*sin(2*pi*x/Nx)")
        for lo, hi, parent in patches:
            sim.add_refinement(lo, hi, parent=parent)
        for n in chunks:
            sim.run(n)
        return [np.array(sim.field("u", patch=i)) for i in range(len(patches) + 1)]

    split = velocities([1] * 12)
    for _ in range(2):
        for a, b in zip(split, velocities([12])):
            np.testing.assert_array_equal(a, b)

@pytest.mark.parametrize("order", [("x-", "y-", "x+", "y+"), ("y+", "x+", "x-", "y-"), ("x-", "x+", "y+", "y-")])
@pytest.mark.parametrize("walls", [{"x+": (0, 0.1, 0), "y+": (0.1, 0, 0)}, {"y+": (0.1, 0, 0)}], ids=["two lids", "one lid"])
def test_patch_over_the_edges_of_moving_walls_keeps_the_mass(walls, order):
    sim = lb.Simulation(shape=(20, 20), lattice="D2Q9", collision=lb.TRT(viscosity=0.05), devices=_dev())
    for face in order:
        sim.boundary(face, lb.MovingWall(walls[face]) if face in walls else lb.Wall())
    sim.add_refinement((0, 0), (20, 20))
    corners = np.ix_((0, -1), (0, -1))
    root, fine = ((sim.field("celltype", patch=p) & 7).squeeze() for p in (0, 1))
    assert np.array_equal(fine[corners], root[corners])
    for p in (0, 1):
        assert not np.any(sim.field("u", patch=p).squeeze()[corners])

    def mass():
        return sim.field("rho", patch=1).squeeze().astype(np.float64)[fine == 0].sum()

    before = mass()
    sim.run(300)
    assert abs(mass() / before - 1.0) < 1e-6


def _smagorinsky_run(lattice, collision, patches, constant, at_rest=False, checkpoint=None):
    shape = (28, 24) if lattice == "D2Q9" else (16, 16, 14)
    sim = lb.Simulation(shape=shape, lattice=lattice, collision=collision, devices=_dev())
    sim.add(lb.Subgrid("smagorinsky", constant))
    if at_rest:
        sim.add(lb.BodyForce((0.0, 0.0, 0.0)))
        sim.boundary("y-", lb.Wall())
        sim.boundary("y+", lb.Wall())
    else:
        sim.init("u", "0.08*sin(2*pi*y/Ny), 0.05*sin(2*pi*x/Nx)" + ("" if lattice == "D2Q9" else ", 0.04*sin(2*pi*x/Nx)"))
    for lo, hi, parent in patches:
        sim.add_refinement(lo, hi, parent=parent)
    if checkpoint is not None:
        sim.checkpoint(checkpoint, every=1000)
    return sim

def _all_fields(sim):
    return [np.array(sim.field(name, patch=i)) for i in range(len(sim.patches)) for name in ("rho", "u")]

_SMAGORINSKY_CASES = [
    ("D2Q9", lb.TRT(viscosity=0.002), [((6, 4), (22, 20), 0), ((8, 8), (24, 24), 1)]),
    ("D3Q19", lb.Regularised(viscosity=0.002, sigma=0.9), [((3, 3, 3), (8, 12, 10), 0), ((8, 3, 3), (13, 12, 10), 0)]),
]

@pytest.mark.parametrize("lattice,collision,patches", _SMAGORINSKY_CASES)
def test_les_cs_set_at_step_0_equals_a_run_built_with_it(lattice, collision, patches):
    built = _smagorinsky_run(lattice, collision, patches, 0.25)
    changed = _smagorinsky_run(lattice, collision, patches, 0.05)
    changed.finalize()
    changed.set_parameter("les_cs", 0.25)
    for sim in (built, changed):
        sim.run(6)
    for a, b in zip(_all_fields(built), _all_fields(changed)):
        np.testing.assert_array_equal(a, b)

def test_les_cs_set_before_a_checkpoint_holds_after_the_restart(tmp_path):
    lattice, collision, patches = _SMAGORINSKY_CASES[0]
    built = _smagorinsky_run(lattice, collision, patches, 0.25)
    changed = _smagorinsky_run(lattice, collision, patches, 0.05, checkpoint=str(tmp_path / "ck"))
    changed.finalize()
    changed.set_parameter("les_cs", 0.25)
    changed.run(6)
    changed.write_checkpoint()
    restarted = lb.Simulation.restart(str(tmp_path / "ck"))
    built.run(12)
    restarted.run(6)
    for a, b in zip(_all_fields(built), _all_fields(restarted)):
        np.testing.assert_array_equal(a, b)

def test_les_cs_set_during_a_run_reaches_the_patch_exchange():
    lattice, collision, patches = _SMAGORINSKY_CASES[0]
    built = _smagorinsky_run(lattice, collision, patches, 0.25, at_rest=True)
    changed = _smagorinsky_run(lattice, collision, patches, 0.05, at_rest=True)
    for sim in (built, changed):
        sim.run(7)
    for a, b in zip(_all_fields(built), _all_fields(changed)):
        np.testing.assert_array_equal(a, b)
    changed.set_parameter("les_cs", 0.25)
    for sim in (built, changed):
        sim.set_parameter("body_force", (1e-3, 0.0, 0.0))
        sim.run(60)
    for a, b in zip(_all_fields(built), _all_fields(changed)):
        np.testing.assert_array_equal(a, b)

def _square_in_periodic_box(patches, lo=8.6, checkpoint=None):
    sim = lb.Simulation(shape=(24, 24), lattice="D2Q9", collision=lb.TRT(viscosity=1 / 6), devices=_dev())
    body = sim.geometry.add(lb.Box((lo, lo), (14.4, 14.4)), force=True)
    sim.add(lb.BodyForce((2e-6, 0.0, 0.0)))
    for lo, hi, parent in patches:
        sim.add_refinement(lo, hi, parent=parent)
    if checkpoint is not None:
        sim.checkpoint(checkpoint, every=100000)
    return sim, body, 2e-6 * (24 * 24 - 6 * 6)

@pytest.mark.parametrize("patches,links", [
    ([((8, 8), (16, 16), 0)], 140),
    ([((8, 6), (18, 22), 0), ((15, 4), (18, 28), 1)], 140),
    ([((6, 6), (18, 18), 0), ((4, 4), (20, 20), 1)], 284),
    ([((4, 16), (20, 22), 0)], 68),
], ids=["inside a patch", "beside the inner patch", "inside the inner patch", "beside a patch"])
def test_force_in_a_refined_run_balances_the_body_force(patches, links):
    sim, body, exact = _square_in_periodic_box(patches)
    sim.run(2000)
    f = sim.forces(body)
    assert f["links"] == links
    assert abs(f["force"][0] / exact - 1.0) < 0.01
    assert abs(f["force"][1] / exact) < 0.001

@pytest.mark.parametrize("patches,lo,reason", [
    ([((4, 4), (12, 20), 0)], 8.6, "partly in the unrefined part and partly in refined patch 1"),
    ([((4, 4), (12, 20), 0), ((12, 4), (20, 20), 0)], 8.6, "partly in refined patch 1 and partly in refined patch 2"),
    ([((4, 4), (20, 20), 0), ((4, 4), (16, 28), 1)], 8.6, "partly in refined patch 1 and partly in refined patch 2"),
    ([((8, 8), (18, 18), 0)], 8.1, "less than one parent cell away from the edge of refined patch 1"),
], ids=["half in a patch", "two patches", "half in the inner patch", "too close to the edge"])
def test_force_of_a_body_across_the_edge_of_a_patch_is_refused(patches, lo, reason):
    sim, body, _ = _square_in_periodic_box(patches, lo)
    with pytest.raises(lb.ConfigurationError, match="IO-13: .*" + reason):
        sim.forces(body)

def test_force_on_a_floor_body_in_a_patch_needs_a_wall_on_the_face_below():
    def floor_force(faces):
        sim = lb.Simulation(shape=(16, 20), lattice="D2Q9", collision=lb.TRT(viscosity=1 / 6), devices=_dev())
        body = sim.geometry.add(lb.Box((-0.4, -0.4), (15.4, 3.4)), force=True)
        sim.add(lb.BodyForce((2e-6, 0.0, 0.0)))
        for face in faces:
            sim.boundary(face, lb.Wall())
        sim.add_refinement((0, 0), (16, 10))
        sim.run(3000 if len(faces) == 2 else 1)
        return sim.forces(body)["force"][0]

    assert abs(floor_force(("y-", "y+")) / (2e-6 * 16 * 15 / 2) - 1.0) < 0.01
    with pytest.raises(lb.ConfigurationError, match=r"declare a body that covers an outer face of the box with boundary\(\)"):
        floor_force(("y+",))

def test_force_after_a_restart_with_a_patch(tmp_path):
    for name, patches in (("inside", [((6, 6), (18, 18), 0)]), ("across", [((4, 4), (12, 20), 0)])):
        sim, body, _ = _square_in_periodic_box(patches, checkpoint=str(tmp_path / name))
        sim.run(20)
        sim.write_checkpoint()
        again = lb.Simulation.restart(str(tmp_path / name))
        if name == "across":
            with pytest.raises(lb.ConfigurationError, match="partly in refined patch 1"):
                again.forces(lb.Body(1))
            continue
        want, got = sim.forces(body), again.forces(lb.Body(1))
        assert want["links"] == got["links"] and want["links"] > 0
        np.testing.assert_array_equal(want["force"], got["force"])
        np.testing.assert_array_equal(want["torque"], got["torque"])
