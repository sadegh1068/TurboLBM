import functools
import os
import shutil
import subprocess
import tempfile
import time
import tomllib
from pathlib import Path

import numpy as np

import references as ref

ROOT = Path(__file__).resolve().parents[3]
CHUNK = 1000
MAX_STEPS = 400000
LID = 0.1
D2Q9 = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]

class CaseFailed(RuntimeError):
    pass

def output_dir(name):
    env = os.environ.get("TURBOLBM_BUILD_DIR")
    base = Path(env) if env else ROOT / "build" / "dev"
    d = base / "test-output" / name
    d.mkdir(parents=True, exist_ok=True)
    return d

def _advance(sim, steps=CHUNK):
    t0 = sim.time
    sim.run(steps)
    if sim.stopped or sim.time != t0 + steps:
        raise CaseFailed(f"run({steps}) from time {t0} ended at time {sim.time} (stopped={sim.stopped})")

def _csv(path, header, columns):
    cols = [np.asarray(c, dtype=np.float64) for c in columns]
    n = max(len(c) for c in cols)
    with open(path, "w") as f:
        f.write(",".join(header) + "\n")
        for k in range(n):
            f.write(",".join(("%.9g" % c[k]) if k < len(c) else "" for c in cols) + "\n")

def declare_manifest(lb, sim, output):
    if output is not None:
        return Path(output), False
    tmp = tempfile.mkdtemp(prefix="turbolbm_gate_manifest_")
    sim.output.add(lb.Fields(tmp, fields=["rho"], every=10 ** 9, formats=("vtkhdf",)))
    return Path(tmp), True

def read_device(directory, temporary):
    with open(Path(directory) / "run_manifest.toml", "rb") as f:
        m = tomllib.load(f)
    if temporary:
        shutil.rmtree(directory, ignore_errors=True)
    dev = m["device"]
    return dict(dev[0] if isinstance(dev, list) else dev)

def cavity_profiles(u, N):
    uu = np.asarray(u, dtype=np.float64)
    h = N // 2
    u_line = 0.5 * (uu[h, 1:N + 1, 0, 0] + uu[h + 1, 1:N + 1, 0, 0]) / LID
    v_line = 0.5 * (uu[1:N + 1, h, 0, 1] + uu[1:N + 1, h + 1, 0, 1]) / LID
    c = (np.arange(1, N + 1) - 0.5) / N
    return c, u_line, c.copy(), v_line

def cavity_error(u, N, Re):
    yc, ul, xc, vl = cavity_profiles(u, N)
    u_s = np.interp(ref.GHIA_Y, yc, ul)
    v_s = np.interp(ref.GHIA_X, xc, vl)
    u_r = np.asarray(ref.GHIA_U[Re])
    v_r = np.asarray(ref.GHIA_V[Re])
    err = max(np.abs(u_s - u_r).max(), np.abs(v_s - v_r).max())
    return float(err), u_s, v_s

CAVITY_TOL = 1e-6

def run_cavity(lb, device, Re, N, streaming=None, max_steps=MAX_STEPS, tol=CAVITY_TOL, fixed_steps=None, output=None, extend_to=None):
    nu = LID * N / Re
    kw = {} if streaming is None else {"streaming": streaming}
    sim = lb.Simulation(shape=(N + 2, N + 2, 1), lattice="D2Q9", collision=lb.TRT(viscosity=nu), storage="f32", devices=device, **kw)
    for face in ("x-", "x+", "y-"):
        sim.boundary(face, lb.Wall())
    sim.boundary("y+", lb.MovingWall((LID, 0.0)))
    if output is not None:
        sim.output.add(lb.Fields(str(output), fields=["rho", "u"], every=int(fixed_steps), formats=("vtkhdf",)))
    mdir, mtmp = declare_manifest(lb, sim, output)
    sim.finalize()
    device_info = read_device(mdir, mtmp)
    prev = np.asarray(sim.fields["u"].host())[1:N + 1, 1:N + 1, 0, :]
    history = []
    converged = False
    t0 = time.time()
    while True:
        _advance(sim)
        u = np.asarray(sim.fields["u"].host())
        cur = u[1:N + 1, 1:N + 1, 0, :]
        change = float(np.abs(cur - prev).max())
        prev = cur
        history.append((sim.time, change))
        if fixed_steps is not None:
            if sim.time >= fixed_steps:
                break
            continue
        if change < tol:
            converged = True
            break
        if sim.time >= max_steps:
            break
    wall = time.time() - t0
    rho = np.asarray(sim.fields["rho"].host())
    err, u_s, v_s = cavity_error(u, N, Re)
    stop_step = sim.time
    err_ext, steps_ext = None, None
    if extend_to is not None and converged:
        while sim.time < extend_to:
            _advance(sim)
            u2 = np.asarray(sim.fields["u"].host())
            cur = u2[1:N + 1, 1:N + 1, 0, :]
            history.append((sim.time, float(np.abs(cur - prev).max())))
            prev = cur
        err_ext, steps_ext = cavity_error(u2, N, Re)[0], sim.time
    return {"stop_step": stop_step, "error_extended": err_ext, "steps_extended": steps_ext, "n_history_stop": stop_step // CHUNK,
            "Re": Re, "N": N, "nu": nu, "converged": converged or fixed_steps is not None, "steps": stop_step, "history": history,
            "u": u, "rho": rho, "error": err, "u_s": u_s, "v_s": v_s, "warnings": sim.warnings(), "wall_s": wall, "streaming": streaming, "device": device_info}

@functools.lru_cache(maxsize=None)
def cavity_cached(lb, device, Re, N, streaming=None):
    return run_cavity(lb, device, Re, N, streaming)

def write_cavity(r, name="val_cav"):
    d = output_dir(name)
    tag = "re%d_n%d" % (r["Re"], r["N"])
    Re, N = r["Re"], r["N"]
    _csv(d / f"cavity_{tag}_profiles.csv", ["y", "u_sim", "u_ghia", "x", "v_sim", "v_ghia"],
         [ref.GHIA_Y, r["u_s"], ref.GHIA_U[Re], ref.GHIA_X, r["v_s"], ref.GHIA_V[Re]])
    yc, ul, xc, vl = cavity_profiles(r["u"], N)
    _csv(d / f"cavity_{tag}_centrelines.csv", ["y_cell", "u_line", "x_cell", "v_line"], [yc, ul, xc, vl])
    _csv(d / f"cavity_{tag}_history.csv", ["step", "max_change"], [[h[0] for h in r["history"]], [h[1] for h in r["history"]]])
    np.savez(d / f"cavity_{tag}_fields.npz", u=r["u"][1:N + 1, 1:N + 1, 0, :] / LID, rho=r["rho"][1:N + 1, 1:N + 1, 0],
             Re=Re, N=N, steps=r["steps"], error=r["error"], error_extended=(-1.0 if r["error_extended"] is None else r["error_extended"]),
             steps_extended=(r["steps_extended"] or 0))
    return d

NX, NY = 442, 84
U_BAR = 0.05
U_M = 1.5 * U_BAR
D_CELLS = 20
NU_CYL = 0.05
CX = CY = 40.5
RADIUS = 10.0

def cylinder_mask():
    i, j = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
    return (i - CX) ** 2 + (j - CY) ** 2 <= RADIUS ** 2

def count_links(ct):
    kind = ct & 7
    body = (kind == 1) & (((ct >> 3) & 3) != 0)
    fluid = kind == 0
    n = 0
    for (i, j) in np.argwhere(body):
        for (dx, dy) in D2Q9:
            if fluid[i + dx, j + dy]:
                n += 1
    return n, body, fluid

def run_cylinder(lb, device, streaming=None, max_steps=MAX_STEPS, tol=1e-6, fixed_steps=None, output=None):
    kw = {} if streaming is None else {"streaming": streaming}
    sim = lb.Simulation(shape=(NX, NY, 1), lattice="D2Q9", collision=lb.TRT(viscosity=NU_CYL), storage="f32", devices=device, **kw)
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.boundary("x-", lb.VelocityInlet((U_M, 0.0, 0.0)))
    sim.boundary("x+", lb.PressureOutlet(density=1.0))
    body = sim.geometry.add(lb.Cylinder((CX, CY, 0.0), RADIUS, axis="z"), kind="wall", force=True)
    if output is not None:
        sim.output.add(lb.Fields(str(output), fields=["rho", "u"], every=int(fixed_steps), formats=("vtkhdf",)))
    mdir, mtmp = declare_manifest(lb, sim, output)
    sim.finalize()
    device_info = read_device(mdir, mtmp)
    y = np.arange(1, 83) - 0.5
    with sim.fields["u"].edit() as u:
        u[0, :, 0, :] = 0.0
        u[0, 1:83, 0, 0] = 4.0 * U_M * y * (82.0 - y) / 82.0 ** 2
    ct = np.asarray(sim.fields["celltype"].host())[:, :, 0]
    n_host, body_mask, fluid = count_links(ct)
    mask = cylinder_mask()
    mask_ok = bool(np.array_equal(body_mask, mask)) and int(mask.sum()) == 316
    scale = 2.0 / (1.0 * U_BAR ** 2 * D_CELLS)
    hist = []
    prev = None
    converged = False
    t0 = time.time()
    while True:
        _advance(sim)
        f = sim.forces(body)
        cd, cl = scale * float(f["force"][0]), scale * float(f["force"][1])
        hist.append((sim.time, cd, cl))
        if fixed_steps is not None:
            if sim.time >= fixed_steps:
                break
        else:
            if prev is not None and abs(cd - prev) / abs(cd) < tol:
                converged = True
                break
            if sim.time >= max_steps:
                break
        prev = cd
    wall = time.time() - t0
    rho = np.asarray(sim.fields["rho"].host())[:, :, 0]
    uf = np.asarray(sim.fields["u"].host())[:, :, 0, :]
    rho_f = 0.5 * (float(rho[30, 40]) + float(rho[30, 41]))
    rho_b = 0.5 * (float(rho[51, 40]) + float(rho[51, 41]))
    dpstar = (rho_f - rho_b) / (3.0 * U_BAR ** 2)
    return {"converged": converged or fixed_steps is not None, "steps": sim.time, "history": hist, "cd": hist[-1][1], "cl": hist[-1][2], "dpstar": dpstar,
            "err_cd": abs(hist[-1][1] - ref.CD_REF) / ref.CD_REF, "err_dp": abs(dpstar - ref.DPSTAR_REF) / ref.DPSTAR_REF,
            "links_api": int(f["links"]), "links_host": n_host, "mask_ok": mask_ok, "rho": rho, "u": uf, "ct": ct,
            "warnings": sim.warnings(), "wall_s": wall, "streaming": streaming, "rho_f": rho_f, "rho_b": rho_b, "device": device_info}

@functools.lru_cache(maxsize=None)
def cylinder_cached(lb, device, streaming=None):
    return run_cylinder(lb, device, streaming)

def write_cylinder(r, name="val_cyl"):
    d = output_dir(name)
    _csv(d / "cylinder_2d1_history.csv", ["step", "c_D", "c_L"], [[h[0] for h in r["history"]], [h[1] for h in r["history"]], [h[2] for h in r["history"]]])
    cl_mid = 0.5 * (ref.ST_CL[0] + ref.ST_CL[1])
    _csv(d / "cylinder_2d1_summary.csv", ["quantity", "simulated", "reference", "interval_low", "interval_high", "rel_error"],
         [[0, 1, 2], [r["cd"], r["dpstar"], r["cl"]], [ref.CD_REF, ref.DPSTAR_REF, cl_mid], [ref.ST_CD[0], ref.ST_DPSTAR[0], ref.ST_CL[0]],
          [ref.ST_CD[1], ref.ST_DPSTAR[1], ref.ST_CL[1]], [r["err_cd"], r["err_dp"], (r["cl"] - cl_mid) / cl_mid]])
    _csv(d / "cylinder_2d1_axis_rho.csv", ["i", "rho_axis"], [np.arange(NX), 0.5 * (r["rho"][:, 40] + r["rho"][:, 41])])
    np.savez(d / "cylinder_2d1_fields.npz", rho=r["rho"], u=r["u"], celltype=r["ct"], steps=r["steps"], cd=r["cd"], cl=r["cl"], dpstar=r["dpstar"])
    return d

FROZEN = Path(os.environ.get("TURBOLBM_L3_FROZEN") or ROOT / "tests" / "l3" / "data" / "frozen.toml")

def load_frozen():
    import tomllib
    with open(FROZEN, "rb") as f:
        return tomllib.load(f)

def nvidia_smi_info():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout
        return out.strip().splitlines()[0].strip()
    except Exception:
        return ""

def same_device(ident, prov):
    return (ident.get("name"), ident.get("driver"), ident.get("platform")) == (prov.get("device"), prov.get("driver"), prov.get("platform"))

def baseline_check(prov, row, ident):
    return same_device(ident, prov), 1.2 * row["baseline"]
