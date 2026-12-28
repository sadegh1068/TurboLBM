import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "image_output"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "thermal_particles"))
import m67_front as F   # noqa: E402
from m4_helpers import slab_mask, slab_t5   # noqa: E402

BLOCKS = {"1": (1, 1, 1), "8": (2, 2, 2)}
FORCE = 1e-4
MW = 2
MOVE_V = 0.04
ACC = 2e-4
CENTRE = (8.0, 6.0, 6.0)

C = np.array([(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1), (1, 1, 0), (-1, -1, 0), (1, 0, 1), (-1, 0, -1), (0, 1, 1), (0, -1, -1),
              (1, -1, 0), (-1, 1, 0), (1, 0, -1), (-1, 0, 1), (0, 1, -1), (0, -1, 1)])
W = np.array([1 / 3] + [1 / 18] * 6 + [1 / 36] * 12, dtype=np.float32)
OPP = [0] + [i + 1 if i % 2 == 1 else i - 1 for i in range(1, 19)]

def global_f(root, step, nb):
    full = None
    for b in range(nb):
        with h5py.File(Path(root) / f"ckpt_{step:012d}" / f"block_{b}.h5", "r") as f:
            pad, own, off = (tuple(int(x) for x in f.attrs[k]) for k in ("pad", "owned", "offset"))
            a = f["fields/f"][()][:, pad[2]:pad[2] + own[2], pad[1]:pad[1] + own[1], pad[0]:pad[0] + own[0]]
        if full is None:
            full = np.zeros((19,) + tuple(F.TOP[::-1]), np.float32)
        full[:, off[2]:off[2] + own[2], off[1]:off[1] + own[1], off[0]:off[0] + own[0]] = a
    return full

def host_moments(f_zyx, ct, t, uwall):
    p = t % 2
    A = np.transpose(f_zyx, (0, 3, 2, 1)).astype(np.float32)
    f = np.zeros_like(A)
    f[0] = A[0]
    for i in range(1, 19, 2):
        s_i, s_ib = (i, i + 1) if p == 1 else (i + 1, i)
        f[i] = A[s_i]
        f[i + 1] = np.roll(A[s_ib], shift=tuple(-c for c in C[i]), axis=(0, 1, 2))
    kind = ct & 7
    for k in range(1, 19):
        co = C[OPP[k]]
        ky = np.roll(kind, shift=tuple(-c for c in co), axis=(0, 1, 2))
        cu = np.float32(co[0] * uwall[0] + co[1] * uwall[1] + co[2] * uwall[2])
        f[k] = np.where(ky == MW, f[k] - np.float32(6.0) * W[k] * cu, f[k])
    rho = 1 + f.sum(0)
    u = np.einsum("kxyz,kc->xyzc", f, C.astype(np.float32)) / rho[..., None]
    u[..., 0] += FORCE / (2 * rho)
    return rho, u

def masks(ct):
    kind = ct & 7
    fluid = kind == 0
    adj = np.zeros_like(fluid)
    for k in range(1, 19):
        adj |= np.roll(kind == MW, shift=tuple(-c for c in C[k]), axis=(0, 1, 2))
    return fluid, adj & fluid

def cells_over(read, host, mask, tol):
    d = np.abs(read - host)
    if d.ndim == 4:
        d = d.max(-1)
    return int((d[mask] > tol).sum())

def revox_run(lb, device, base, name, blocks, steps, fields_every=None):
    r = F.run_case(lb, device, base, name, "plain", BLOCKS[blocks], steps, None, moving=MOVE_V, fields_every=fields_every)
    r.f = global_f(Path(base) / name / "ck", steps, int(np.prod(BLOCKS[blocks])))
    return r

def accel_sim(lb, device, blocks):
    def accel(t):
        t = max(t, 0.0)
        return (0.5 * ACC * t * t, 0.0, 0.0)
    sim = lb.Simulation(shape=F.TOP, lattice="D3Q19", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device, blocks=BLOCKS[blocks], health=False)
    F._periodic_xy_walls_z(lb, sim)
    sim.add(lb.BodyForce((FORCE, 0.0, 0.0)))
    sim.geometry.add(lb.Sphere(CENTRE, 2.2), kind="moving_wall", motion=lb.Motion(position=accel, point=CENTRE))
    return sim

def accel_read_run(lb, device, base, name, blocks, steps):
    sim = accel_sim(lb, device, blocks)
    root = Path(base) / name / "ck"
    sim.checkpoint(str(root), 10 ** 6)
    sim.run(steps)
    out = {n: np.array(sim.fields[n].host()) for n in ("rho", "u", "celltype")}
    sim.write_checkpoint()
    out["f"] = global_f(root, steps, int(np.prod(BLOCKS[blocks])))
    return out

def accel_file_run(lb, device, base, name, t_out, steps=21):
    sim = accel_sim(lb, device, "1")
    d = Path(base) / name
    sim.output.add(lb.Fields(str(d / "fields"), fields=["rho", "u"], every=t_out))
    sim.checkpoint(str(d / "ck"), t_out)
    sim.run(steps)
    with h5py.File(d / "fields" / f"fields_{t_out:010d}.vtkhdf", "r") as f:
        rho = np.transpose(f["VTKHDF/PointData/rho"][()], (2, 1, 0))
        u = np.transpose(f["VTKHDF/PointData/u"][()], (2, 1, 0, 3))
    ct = np.array(sim.fields["celltype"].host())
    return dict(rho=rho, u=u, celltype=ct, f=global_f(d / "ck", t_out, 1))

@pytest.mark.parametrize("blocks", ["1", "8"])
def test_t1_moments_read_after_a_revoxelisation_equal_the_host_moments_with_the_current_body_velocity(lb, device, tmp_path, blocks):
    steps = 28
    r = revox_run(lb, device, tmp_path, "t1", blocks, steps)
    before = F.run_case(lb, device, tmp_path, "t1_prev", "plain", BLOCKS[blocks], 21, None, moving=MOVE_V)
    kind, kind_prev = r.celltype & 7, before.celltype & 7
    fluid, adj = masks(r.celltype)
    new = (kind_prev == 0) & (kind == MW)
    near_new = np.zeros_like(fluid)
    for k in range(1, 19):
        near_new |= np.roll(new, shift=tuple(-c for c in C[k]), axis=(0, 1, 2))
    near_new &= fluid
    print(f"T1 {blocks} block(s): newly covered {int(new.sum())}, fluid cells next to them {int(near_new.sum())}, fluid cells next to the body {int(adj.sum())}")
    assert near_new.sum() >= 40, f"precondition: {int(near_new.sum())} fluid cells next to cells covered at the last re-voxelisation"
    assert set(np.unique(kind[:, :, 1:-1])) == {0, MW}, "precondition: the only body kind is moving wall"
    rho_h, u_h = host_moments(r.f, r.celltype, steps, (MOVE_V, 0.0, 0.0))
    n_rho, n_u = cells_over(r.derived["rho"], rho_h, fluid, 1e-6), cells_over(r.derived["u"], u_h, fluid, 1e-6)
    e_rho, e_u = float(np.abs(r.derived["rho"] - rho_h)[fluid].max()), float(np.abs(r.derived["u"] - u_h)[fluid].max())
    print(f"T1 {blocks} block(s): fluid cells over 1e-6: rho {n_rho}, u {n_u} of {int(fluid.sum())}; max error rho {e_rho:.2e}, u {e_u:.2e}")
    assert n_rho == 0 and n_u == 0, f"{n_rho} rho and {n_u} u fluid cells differ from the host moments by more than 1e-6 (max {e_rho:.2e}, {e_u:.2e}); of them next to newly covered cells: {cells_over(r.derived['rho'], rho_h, near_new, 1e-6)}"

@pytest.mark.parametrize("blocks", ["1", "8"])
def test_t2_derived_fields_do_not_depend_on_whether_a_field_output_was_due(lb, device, tmp_path, blocks):
    steps = 28
    off = F.run_case(lb, device, tmp_path, "t2_off", "plain", BLOCKS[blocks], steps, None, moving=MOVE_V)
    on = F.run_case(lb, device, tmp_path, "t2_on", "plain", BLOCKS[blocks], steps, None, moving=MOVE_V, fields_every=5)
    n_files = len(list((tmp_path / "t2_on" / "fields").glob("*.vtkhdf")))
    assert n_files >= 5, f"precondition: {n_files} field files written (steps 5, 10, ..., 25)"
    assert np.array_equal(off.celltype, on.celltype), "precondition: the same cell types"
    body = (off.celltype & 7) != 0
    assert body.sum() > 40, "precondition: a body"
    ro_off, ro_on = off.derived["rho"].copy(), on.derived["rho"].copy()
    ro_off[body] = 0.0
    ro_on[body] = 0.0
    d_rho = ro_off.view(np.uint32) != ro_on.view(np.uint32)
    d_u = off.derived["u"].view(np.uint32) != on.derived["u"].view(np.uint32)
    print(f"T2 {blocks} block(s): rho non-body cells differing {int(d_rho.sum())}, u components differing {int(d_u.sum())}, max |d rho| {float(np.abs(ro_off - ro_on).max()):.2e}")
    assert not d_rho.any() and not d_u.any(), f"after the run, with a field output every 5 steps against none: {int(d_rho.sum())} rho cells (non-body) and {int(d_u.sum())} u components differ"

@pytest.mark.parametrize("blocks", ["1", "8"])
@pytest.mark.parametrize("steps", [13, 14])
def test_t3_accelerating_body_read_uses_the_wall_velocity_of_the_current_step(lb, device, tmp_path, blocks, steps):
    r = accel_read_run(lb, device, tmp_path, f"t3_{blocks}_{steps}", blocks, steps)
    first = accel_read_run(lb, device, tmp_path, f"t3_{blocks}_{steps}_first", blocks, 1)
    assert np.array_equal(r["celltype"], first["celltype"]), "precondition: no cell changed type during the run (no re-voxelisation)"
    fluid, adj = masks(r["celltype"])
    assert adj.sum() >= 40, f"precondition: {int(adj.sum())} fluid cells next to the body"
    rho_c, u_c = host_moments(r["f"], r["celltype"], steps, (ACC * steps, 0.0, 0.0))
    rho_p, u_p = host_moments(r["f"], r["celltype"], steps, (ACC * (steps - 1), 0.0, 0.0))
    lag_visible = cells_over(u_c, u_p, adj, 1e-5)
    assert lag_visible >= 40, f"precondition (host only): the velocities of step t and t-1 differ by more than 1e-5 in {lag_visible} cells next to the body"
    n_cur = (cells_over(r["rho"], rho_c, adj, 1e-7), cells_over(r["u"], u_c, adj, 1e-7))
    n_prev = cells_over(r["u"], u_p, adj, 1e-5)
    print(f"T3 {blocks} block(s), {steps} steps: next to the body {int(adj.sum())} cells; against U(t): rho {n_cur[0]}, u {n_cur[1]} over 1e-7 (max u {float(np.abs(r['u'] - u_c)[adj].max()):.2e}); "
          f"against U(t-1): u over 1e-5 in {n_prev}; host cur-prev over 1e-5 in {lag_visible}")
    assert n_prev >= 40, f"the read agrees with the moments of the previous step in all but {n_prev} cells: the one-step lag is not what differs"
    assert n_cur == (0, 0), f"read after {steps} steps differs from the host moments with U(t) in {n_cur[0]} rho and {n_cur[1]} u cells next to the body"
    assert cells_over(r["rho"], rho_c, fluid, 1e-6) == 0 and cells_over(r["u"], u_c, fluid, 1e-6) == 0, "a fluid cell away from the body differs from the host moments by more than 1e-6"

@pytest.mark.parametrize("t_out,steps", [(7, 14), (14, 21)])
def test_t4_accelerating_body_field_output_file_uses_the_wall_velocity_of_its_step(lb, device, tmp_path, t_out, steps):
    r = accel_file_run(lb, device, tmp_path, f"t4_{t_out}", t_out, steps)
    fluid, adj = masks(r["celltype"])
    assert adj.sum() >= 40, f"precondition: {int(adj.sum())} fluid cells next to the body"
    rho_c, u_c = host_moments(r["f"], r["celltype"], t_out, (ACC * t_out, 0.0, 0.0))
    rho_p, u_p = host_moments(r["f"], r["celltype"], t_out, (ACC * (t_out - 1), 0.0, 0.0))
    lag_visible = cells_over(u_c, u_p, adj, 1e-5)
    assert lag_visible >= 40, f"precondition (host only): the velocities of step t and t-1 differ by more than 1e-5 in {lag_visible} cells"
    n_cur = (cells_over(r["rho"], rho_c, adj, 1e-7), cells_over(r["u"], u_c, adj, 1e-7))
    n_prev = cells_over(r["u"], u_p, adj, 1e-5)
    print(f"T4 step {t_out}: next to the body {int(adj.sum())} cells; file against U(t): rho {n_cur[0]}, u {n_cur[1]} over 1e-7 (max u {float(np.abs(r['u'] - u_c)[adj].max()):.2e}); against U(t-1): u over 1e-5 in {n_prev}")
    assert n_prev >= 40, f"the file agrees with the moments of the previous step in all but {n_prev} cells"
    assert n_cur == (0, 0), f"the field output of step {t_out} differs from the host moments with U(t) in {n_cur[0]} rho and {n_cur[1]} u cells next to the body"

def table_sim(lb, device, blocks):
    sim = lb.Simulation(shape=F.TOP, lattice="D3Q19", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device, blocks=BLOCKS[blocks], health=False)
    F._periodic_xy_walls_z(lb, sim)
    sim.add(lb.BodyForce((FORCE, 0.0, 0.0)))
    motion = lb.Motion(position=((-1.0, 100.0), ((-MOVE_V, 0.0, 0.0), (MOVE_V * 100.0, 0.0, 0.0))), point=CENTRE)
    sim.geometry.add(lb.Sphere(CENTRE, 2.2), kind="moving_wall", motion=motion)
    return sim

def body_edge(ct):
    kind = ct & 7
    edge = np.zeros_like(kind, dtype=bool)
    for k in range(1, 19):
        edge |= np.roll(kind == 0, shift=tuple(-c for c in C[k]), axis=(0, 1, 2))
    return edge & (kind == MW)

@pytest.mark.parametrize("blocks", ["1", "8"])
def test_b1_read_at_step_0_uses_the_wall_velocity_of_step_0(lb, device, tmp_path, blocks):
    sim = table_sim(lb, device, blocks)
    root = tmp_path / "ck"
    sim.checkpoint(str(root), 10 ** 6)
    out = {n: np.array(sim.fields[n].host()) for n in ("rho", "u", "celltype")}
    assert sim.time == 0, "precondition: no step was made"
    sim.write_checkpoint()
    f = global_f(root, 0, int(np.prod(BLOCKS[blocks])))
    fluid, adj = masks(out["celltype"])
    edge = body_edge(out["celltype"])
    assert adj.sum() >= 40 and edge.sum() >= 20, f"precondition: {int(adj.sum())} fluid cells and {int(edge.sum())} body cells at the surface"
    rho_h, u_h = host_moments(f, out["celltype"], 0, (MOVE_V, 0.0, 0.0))
    n_body = int((np.abs(out["u"][edge] - np.array([MOVE_V, 0.0, 0.0], np.float32)).max(-1) > 1e-7).sum())
    n_rho, n_u = cells_over(out["rho"], rho_h, fluid, 1e-6), cells_over(out["u"], u_h, fluid, 1e-6)
    print(f"B1 {blocks} block(s): surface body cells {int(edge.sum())} with u != U: {n_body}; fluid cells over 1e-6: rho {n_rho}, u {n_u} of {int(fluid.sum())}; max rho {float(np.abs(out['rho'] - rho_h)[fluid].max()):.2e}")
    assert n_body == 0, f"{n_body} of {int(edge.sum())} surface cells of the body hold a u other than the wall velocity at t = 0"
    assert n_rho == 0 and n_u == 0, f"{n_rho} rho and {n_u} u fluid cells at t = 0 differ from the host moments with the wall velocity of step 0 by more than 1e-6"

def slab_fluid(t, N=128, W=20, U=0.05):
    return ~slab_mask(t, N, W, U)

def slab_T(lb, device, steps, blocks=(1, 1, 1), hint=403):
    sim = slab_t5(lb, device, "adiabatic", steps_hint=hint, blocks=blocks)
    if steps:
        sim.run(steps)
    return sim.fields["T"].host()[:, 0, 0].astype(np.float64), sim

@pytest.mark.parametrize("blocks", [(1, 1, 1), (8, 1, 1)])
def test_b2_b3_thermal_read_at_step_0_next_to_a_moving_adiabatic_body(lb, device, blocks):
    T, _ = slab_T(lb, device, 0, blocks)
    f = slab_fluid(0)
    assert f.sum() == 128 - 20, "precondition: the fluid cells of the slab"
    dev = np.abs(T[f] - 1.3) / 1.3
    print(f"B2 blocks {blocks}: max |T - 1.3| / 1.3 = {dev.max():.2e} over {int(f.sum())} fluid cells, over 6e-7 in {int((dev > 6e-7).sum())}; T range {T[f].min():.4f} .. {T[f].max():.4f}")
    assert dev.max() <= 6.0e-7, f"T at t = 0 next to the moving adiabatic body: max |T - 1.3| / 1.3 = {dev.max():.2e} (T from {T[f].min():.4f} to {T[f].max():.4f})"

def test_b3_field_output_at_step_0(lb, device, tmp_path):
    sim = slab_t5(lb, device, "adiabatic", steps_hint=403)
    sim.output.add(lb.Fields(str(tmp_path / "fields"), fields=["T"], every=5))
    sim.run(5)
    p = tmp_path / "fields" / f"fields_{0:010d}.vtkhdf"
    if not p.is_file():
        pytest.skip(f"the front end writes no field output at step 0 (files: {sorted(q.name for q in (tmp_path / 'fields').glob('*.vtkhdf'))})")
    with h5py.File(p, "r") as h:
        T = np.array(h["VTKHDF/PointData/T"][()]).reshape(-1).astype(np.float64)
    f = slab_fluid(0)
    dev = np.abs(T[f] - 1.3) / 1.3
    assert dev.max() <= 6.0e-7, f"T in the field output of step 0: max |T - 1.3| / 1.3 = {dev.max():.2e}"

@pytest.mark.parametrize("steps", [399, 400, 401, 410])
def test_b4_T_next_to_a_moving_adiabatic_body_does_not_depend_on_the_read_step(lb, device, steps):
    T, _ = slab_T(lb, device, steps, hint=412)
    f = slab_fluid(steps)
    dev = np.abs(T[f] - 1.3) / 1.3
    print(f"B4 {steps} steps: max |T - 1.3| / 1.3 = {dev.max():.2e}, over 6e-7 in {int((dev > 6e-7).sum())} of {int(f.sum())} fluid cells")
    assert dev.max() <= 6.0e-7, f"after {steps} steps: max |T - 1.3| / 1.3 = {dev.max():.2e}"
