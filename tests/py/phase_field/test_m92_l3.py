import math
import os
import shutil
import tempfile
import time
import tomllib
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from pyhelpers import build_output_dir, save_png

pytestmark = pytest.mark.full

SIGMA, XI, MOB = 1e-3, 5.0, 0.02
UMAX_STABLE = 0.3

@pytest.fixture(scope="module")
def l3_device():
    return os.environ.get("TURBOLBM_DEVICE", "gpu")

out_dir = partial(build_output_dir, name="m9_2")

def write_csv(lb, name, header, rows):
    with open(out_dir(lb) / f"{name}.csv", "w") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(x if isinstance(x, str) else "%.9g" % x for x in r) + "\n")

def plt_mod():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt

def save(lb, fig, name):
    save_png(out_dir(lb) / f"{name}.png", fig)

def with_manifest(lb, sim):
    tmp = tempfile.mkdtemp(prefix="turbolbm_m92_manifest_")
    sim.output.add(lb.Fields(tmp, fields=["phi"], every=10 ** 9, formats=("vtkhdf",)))
    return Path(tmp)

def device_name(directory):
    try:
        with open(Path(directory) / "run_manifest.toml", "rb") as f:
            dev = tomllib.load(f)["device"]
        dev = dev[0] if isinstance(dev, list) else dev
        return str(dev.get("name", "?")).replace(",", " ")
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        return "unknown"
    finally:
        shutil.rmtree(directory, ignore_errors=True)

def scalar(sim, name):
    a = np.asarray(sim.fields[name].host(), dtype=np.float64)
    return a[..., 0] if a.ndim == 4 else a

def speed(sim):
    u = np.asarray(sim.fields["u"].host(), dtype=np.float64)
    return np.sqrt(np.sum(u * u, axis=-1))

def sigma_eff_factor(xi):
    n = np.arange(-60, 61, dtype=np.float64)
    tp = lambda d: 0.5 * (1.0 - np.tanh(d / (0.5 * xi)))
    d = 0.5 * (tp(n + 1.0) - tp(n - 1.0))
    return 1.5 * xi * np.sum(d * d)

def pf(lb, ratio, nu_h, nu_l, sigma=SIGMA, xi=XI, mobility=MOB, gravity=(0, 0, 0)):
    return lb.PhaseField(rho_light=1.0 / ratio, rho_heavy=1.0, nu_light=nu_l, nu_heavy=nu_h, sigma=sigma, xi=xi, mobility=mobility, gravity=gravity)

def drop_run(lb, dev, d3, ratio, nu_h, nu_l, R=24.0, steps=40000, chunk=1000):
    N = 96 if d3 else 128
    c = N / 2
    r2 = f"(x - {c})**2 + (y - {c})**2" + (f" + (z - {c})**2" if d3 else "")
    sim = lb.Simulation(shape=(N, N, N) if d3 else (N, N, 1), lattice="D3Q19" if d3 else "D2Q9", devices=dev, modules=[pf(lb, ratio, nu_h, nu_l)])
    sim.init("phi", f"0.5*(1 - tanh((sqrt({r2}) - {R})/{XI / 2}))")
    mdir = with_manifest(lb, sim)
    rho_l, drho = 1.0 / ratio, 1.0 - 1.0 / ratio
    trace, status, note = [], "pass", ""
    t0 = time.time()
    t = 0
    while t < steps:
        try:
            sim.run(chunk)
        except Exception as e:
            status, note = ("stopped" if "PF-14" in str(e) else "error"), str(e).splitlines()[0][:160]
            break
        t += chunk
        phi, p, us = scalar(sim, "phi"), scalar(sim, "p"), speed(sim)
        fin = bool(np.isfinite(phi).all() and np.isfinite(p).all() and np.isfinite(us).all())
        inn, out = phi > 0.99, phi < 0.01
        dp = float(p[inn].mean() - p[out].mean()) if fin and inn.any() and out.any() else float("nan")
        umax = float(us.max()) if fin else float("nan")
        trace.append((t, float(np.nanmin(phi)), rho_l + float(np.nanmin(phi)) * drho, umax, dp))
        if not fin or umax > UMAX_STABLE:
            status = "unstable"
            break
    secs = time.time() - t0
    cut = None
    if trace and status == "pass":
        phi, p = scalar(sim, "phi"), scalar(sim, "p")
        k = N // 2 if d3 else 0
        cut = (np.arange(N), phi[:, N // 2, k].copy(), p[:, N // 2, k].copy())
    devname = device_name(mdir)
    del sim
    return dict(d3=d3, ratio=ratio, nu_h=nu_h, nu_l=nu_l, R=R, trace=np.array(trace, dtype=np.float64).reshape(-1, 5), status=status, note=note, steps=t, secs=secs, cut=cut, device=devname)

def judge_drop(r):
    se = sigma_eff_factor(XI) * SIGMA
    r["dp"] = r["trace"][-1, 4] if len(r["trace"]) else float("nan")
    dim_f = 2.0 if r["d3"] else 1.0
    r["lap_sigma"] = r["dp"] * r["R"] / (dim_f * SIGMA)
    r["lap_eff"] = r["dp"] * r["R"] / (dim_f * se)
    tol, val = 0.03, r["lap_eff"]
    r["tol"] = tol
    if r["status"] == "pass" and not abs(val - 1.0) < tol:
        r["status"] = "window"
    tr = r["trace"]
    r["dp_drift"] = float(abs(tr[-1, 4] - tr[-11, 4]) / abs(tr[-1, 4])) if len(tr) > 11 and tr[-1, 4] != 0 else float("nan")
    return r

DROP_CSV = ["lattice", "rho_star", "nu_heavy", "nu_light", "R", "status", "steps", "dp", "dpR_over_dsigma", "dpR_over_dsigma_eff", "tolerance", "dp_drift_last10k", "min_phi", "min_rho", "max_u_end", "seconds", "device", "note"]

def drop_row(r):
    tr = r["trace"]
    mn_phi = float(tr[:, 1].min()) if len(tr) else float("nan")
    mn_rho = float(tr[:, 2].min()) if len(tr) else float("nan")
    um = float(tr[-1, 3]) if len(tr) else float("nan")
    return ("D3Q19" if r["d3"] else "D2Q9", r["ratio"], r["nu_h"], r["nu_l"], r["R"], r["status"], r["steps"], r["dp"], r["lap_sigma"], r["lap_eff"], r["tol"], r["dp_drift"], mn_phi, mn_rho, um, r["secs"], r["device"], r["note"].replace(",", ";"))

def write_drops(lb, name, results, title):
    write_csv(lb, name, DROP_CSV, [drop_row(r) for r in results])
    rows = []
    for i, r in enumerate(results):
        rows += [(i, r["ratio"], *x) for x in r["trace"]]
    write_csv(lb, name + "_trace", ["run", "rho_star", "step", "min_phi", "min_rho", "max_u", "dp"], rows)
    plt = plt_mod()
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
    se = sigma_eff_factor(XI)
    for r in results:
        tr = r["trace"]
        if not len(tr):
            continue
        lab = f"{'D3Q19' if r['d3'] else 'D2Q9'} rho*={r['ratio']:g} nuH={r['nu_h']:g} [{r['status']}]"
        dim_f = 2.0 if r["d3"] else 1.0
        line, = ax[0, 0].plot(tr[:, 0], tr[:, 4] * r["R"] / (dim_f * SIGMA), label=lab)
        ax[0, 1].semilogy(tr[:, 0], np.maximum(tr[:, 3], 1e-12), color=line.get_color())
        ax[1, 0].plot(tr[:, 0], tr[:, 1], color=line.get_color())
        if r["cut"] is not None:
            x, phi, p = r["cut"]
            ax[1, 1].plot(x, p / (SIGMA / r["R"]), color=line.get_color())
    ax[0, 0].axhline(1.0, color="k", lw=0.8)
    ax[0, 0].axhline(se, color="k", ls=":", lw=0.8)
    ax[0, 0].set_ylabel("dp R / (d sigma), d = 1 (2D), 2 (3D)")
    ax[0, 0].set_title("dotted: sigma_eff / sigma", fontsize=9)
    ax[0, 0].set_xlabel("step")
    ax[0, 1].set_ylabel("max |u|")
    ax[0, 1].set_xlabel("step")
    ax[1, 0].set_ylabel("min phi")
    ax[1, 0].set_xlabel("step")
    ax[1, 1].set_ylabel("p / (sigma / R), cut through the centre (end)")
    ax[1, 1].set_xlabel("x (cells)")
    for a in ax.flat:
        a.grid(True, alpha=0.3)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    fig.suptitle(title)
    save(lb, fig, name)

def test_case1_static_drop_3d(lb, l3_device):
    res = [judge_drop(drop_run(lb, l3_device, True, ratio, 0.1, 0.1)) for ratio in (1.0, 10.0)]
    write_drops(lb, "case1_drop3d", res, "case 1: static drop D3Q19 96^3, R = 24, nu = 0.1")
    for r in res:
        print(drop_row(r))
    for r in res:
        assert r["status"] == "pass", drop_row(r)

SWEEP = (10.0, 100.0, 1000.0)

@pytest.mark.parametrize("d3", [False, True], ids=["D2Q9", "D3Q19"])
def test_case2_density_ratio_sweep_drop(lb, l3_device, d3):
    res = [judge_drop(drop_run(lb, l3_device, d3, ratio, 0.01, 0.1)) for ratio in SWEEP]
    name = "case2_sweep_" + ("d3q19" if d3 else "d2q9")
    write_drops(lb, name, res, f"case 2: density-ratio sweep, {'D3Q19 96^3' if d3 else 'D2Q9 128^2'}, R = 24, nu_H = 0.01, nu_L = 0.1")
    for r in res:
        print(drop_row(r))
    want = EXPECTED_SWEEP["D3Q19" if d3 else "D2Q9"]
    for r in res:
        assert r["status"] in want[r["ratio"]], drop_row(r)

EXPECTED_SWEEP = {
    "D2Q9": {10.0: {"pass"}, 100.0: {"pass"}, 1000.0: {"pass"}},
    "D3Q19": {10.0: {"pass"}, 100.0: {"pass"}, 1000.0: {"pass"}},
}

ROWS = 64

def poiseuille_reference(phi_rows, rho_l, rho_h, nu_l, nu_h, g):
    H = len(phi_rows)
    M = H * 100
    y = np.arange(M + 1) / 100.0
    phi = np.interp(y - 0.5, np.arange(H, dtype=np.float64), phi_rows)
    rho = rho_l + phi * (rho_h - rho_l)
    mu = rho * (3 * nu_l + phi * (3 * nu_h - 3 * nu_l)) / 3.0
    dy = 0.01
    cum = lambda f: np.concatenate(([0.0], np.cumsum(0.5 * dy * (f[1:] + f[:-1]))))
    G = cum(g * rho)
    A = cum(1.0 / mu)
    B = cum(G / mu)
    C = B[-1] / A[-1]
    idx = np.arange(H) * 100 + 50
    return C * A[idx] - B[idx]

def t6_run(lb, dev, ratio, g=1e-6, cap=400000, tol=1e-6):
    nu_l = 1.0 / 6.0
    nu_h = nu_l * 100.0 / ratio
    sim = lb.Simulation(shape=(4, ROWS + 2, 1), lattice="D2Q9", devices=dev, modules=[pf(lb, ratio, nu_h, nu_l, sigma=0.0, xi=4.0, gravity=(g, 0, 0))])
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.init("phi", "0.5*(1 + tanh(((y - 0.5) - 32)/2))")
    mdir = with_manifest(lb, sim)
    steps, prev, change, status, note = 0, 0.0, 1.0, "pass", ""
    ux = phi_rows = None
    rho_l = 1.0 / ratio

    def profile():
        u = np.asarray(sim.fields["u"].host(), dtype=np.float64)[:, 1:ROWS + 1, 0, 0].mean(axis=0)
        ph = scalar(sim, "phi")[:, 1:ROWS + 1, 0].mean(axis=0)
        return u, ph

    def l2(u, ph):
        ref = poiseuille_reference(ph, rho_l, 1.0, nu_l, nu_h, g)
        return float(np.sqrt(np.sum((u - ref) ** 2) / np.sum(ref ** 2))), ref

    while steps < cap:
        try:
            sim.run(1000)
        except Exception as e:
            status, note = ("stopped" if "PF-14" in str(e) else "error"), str(e).splitlines()[0][:160]
            break
        steps += 1000
        ux, phi_rows = profile()
        if not (np.isfinite(ux).all() and np.isfinite(phi_rows).all()) or np.abs(ux).max() > UMAX_STABLE:
            status = "unstable"
            break
        m = float(ux.max())
        change = abs(m - prev) / m if prev > 0 else 1.0
        prev = m
        if change < tol:
            break
    res = dict(ratio=ratio, nu_h=nu_h, nu_l=nu_l, status=status, note=note, steps=steps, change=change, device=device_name(mdir), l2=float("nan"))
    if status == "pass" and ux is not None:
        res["l2"], ref = l2(ux, phi_rows)
        res["profile"] = (np.arange(ROWS) + 0.5, ux, ref, phi_rows)
        if not res["l2"] < 0.02:
            res["status"] = "window"
    return res

EXPECTED_T6 = {10.0: {"pass"}, 100.0: {"pass"}, 1000.0: {"pass"}}

def test_case2_layered_poiseuille_sweep(lb, l3_device):
    res = [t6_run(lb, l3_device, ratio) for ratio in SWEEP]
    write_csv(lb, "case2_t6", ["rho_star", "nu_heavy", "nu_light", "status", "steps", "last_rel_change", "l2", "device", "note"],
              [(r["ratio"], r["nu_h"], r["nu_l"], r["status"], r["steps"], r["change"], r["l2"], r["device"], r["note"].replace(",", ";")) for r in res])
    rows = []
    for r in res:
        if "profile" in r:
            y, u, ref, ph = r["profile"]
            rows += [(r["ratio"], *v) for v in zip(y, u, ref, ph)]
    write_csv(lb, "case2_t6_profiles", ["rho_star", "y", "ux", "ux_ref", "phi"], rows)
    plt = plt_mod()
    fig, ax = plt.subplots(1, len(res), figsize=(13, 4.2), constrained_layout=True)
    for a, r in zip(ax, res):
        if "profile" in r:
            y, u, ref, ph = r["profile"]
            a.plot(ref / ref.max(), y, "k-", label="quadrature reference")
            a.plot(u / ref.max(), y, "o", ms=3, mfc="none", color="tab:red", label="TurboLBM")
            a.plot(ph, y, ":", color="tab:blue", label="phi")
        a.set_title(f"rho* = {r['ratio']:g}: ||du||_2 = {r['l2']:.4f} [{r['status']}]", fontsize=9)
        a.set_xlabel("u_x / max(u_ref), phi")
        a.set_ylabel("y (cells from the lower wall)")
        a.grid(True, alpha=0.3)
    ax[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("case 2: layered Poiseuille flow (T6), D2Q9 4 x 64, mu* = 100, tau_L = 0.5, light below")
    save(lb, fig, "case2_t6")
    for r in res:
        print(r["ratio"], r["status"], r["steps"], r["l2"], r["device"], r["note"])
    for r in res:
        assert r["status"] in EXPECTED_T6[r["ratio"]], (r["ratio"], r["status"], r["l2"], r["note"])

TB_L = 259
TB_T0 = 24000
TB_RHO_STAR, TB_MU_STAR, TB_EO, TB_RE = 1000.0, 100.0, 100.0, 200.0

def taylor_params(L=TB_L, t0=TB_T0):
    At = (TB_RHO_STAR - 1.0) / (TB_RHO_STAR + 1.0)
    g = L / (At * t0 * t0)
    U0 = math.sqrt(g * L)
    nu_h = 0.22 * U0 * L / TB_RE
    nu_l = nu_h * TB_RHO_STAR / TB_MU_STAR
    sigma = (1.0 - 1.0 / TB_RHO_STAR) * g * L * L / TB_EO
    return dict(L=L, t0=t0, At=At, g=g, U0=U0, nu_h=nu_h, nu_l=nu_l, sigma=sigma, xi=5.0, M=0.02)

def taylor_expr(L):
    a = 0.4 * L
    xr = 0.5 + 0.5 * L
    xc = xr + 3 * L - a
    yc = 0.5 + L / 2
    qx, qy = f"({xr} - x)", f"(abs(y - {yc}) - {a})"
    box = f"(sqrt(max({qx}, 0)**2 + max({qy}, 0)**2) + min(max({qx}, {qy}), 0))"
    circ = f"(sqrt((x - {xc})**2 + (y - {yc})**2) - {a})"
    return f"0.5*(1 + tanh(where(x < {xc}, {box}, {circ})/2.5))"

def front_position(phi):
    best = -1.0
    light = phi < 0.5
    for j in range(phi.shape[1]):
        idx = np.nonzero(light[:, j])[0]
        if len(idx) == 0:
            continue
        i = int(idx.max())
        if i + 1 >= phi.shape[0]:
            continue
        a, b = phi[i, j], phi[i + 1, j]
        best = max(best, i + (0.5 - a) / (b - a) if b != a else float(i))
    return best

def taylor_run(lb, dev, t_end=20.0):
    P = taylor_params()
    L = P["L"]
    sim = lb.Simulation(shape=(10 * L + 2, L + 2, 1), lattice="D2Q9", devices=dev,
                        modules=[lb.PhaseField(rho_light=1.0 / TB_RHO_STAR, rho_heavy=1.0, nu_light=P["nu_l"], nu_heavy=P["nu_h"], sigma=P["sigma"], xi=P["xi"], mobility=P["M"],
                                               gravity=(-P["g"], 0, 0))])
    for f in ("x-", "x+", "y-", "y+"):
        sim.boundary(f, lb.Wall())
    sim.init("phi", taylor_expr(L))
    mdir = with_manifest(lb, sim)
    every = TB_T0 // 2
    rows, status, note = [], "pass", ""
    prog = out_dir(lb) / "case3_taylor_progress.csv"
    with open(prog, "w") as f:
        f.write("t_star,step,front_x,front_over_L,min_phi,max_u\n")
    t_wall = time.time()

    def sample(step):
        phi = scalar(sim, "phi")[1:-1, 1:-1, 0]
        us = speed(sim)[1:-1, 1:-1, 0]
        fin = bool(np.isfinite(phi).all() and np.isfinite(us).all())
        xf = front_position(phi) + 1.0 if fin else float("nan")
        r = (step / TB_T0, step, xf, (xf - 0.5) / L, float(np.nanmin(phi)), float(np.nanmax(us)) if fin else float("nan"))
        with open(prog, "a") as f:
            f.write(",".join("%.9g" % v for v in r) + "\n")
        return r, fin

    rows.append(sample(0)[0])
    for k in range(1, int(round(t_end * 2)) + 1):
        try:
            sim.run(every)
        except Exception as e:
            status, note = ("stopped" if "PF-14" in str(e) else "error"), str(e).splitlines()[0][:160]
            break
        r, fin = sample(k * every)
        rows.append(r)
        if not fin or r[5] > UMAX_STABLE:
            status = "unstable"
            break
        if r[3] > 9.3:
            note = f"stopped at t* = {r[0]:g}: front at {r[3]:.2f} L"
            break
    secs = time.time() - t_wall
    final_phi = scalar(sim, "phi")[:, :, 0].copy() if status == "pass" else None
    devname = device_name(mdir)
    del sim
    rows = np.array(rows, dtype=np.float64)
    fr = float("nan")
    if status == "pass" and len(rows) >= 6:
        last = rows[-5:]
        slope = np.polyfit(last[:, 1], last[:, 2], 1)[0]
        fr = slope / P["U0"]
    return dict(P=P, rows=rows, status=status, note=note, fr=fr, secs=secs, device=devname, final_phi=final_phi)

def write_taylor(lb, r):
    P = r["P"]
    name = "case3_taylor"
    write_csv(lb, name, ["t_star", "step", "front_x", "front_over_L", "min_phi", "max_u"], [tuple(x) for x in r["rows"]])
    write_csv(lb, name + "_summary", ["L", "t0", "At", "g", "U0", "nu_heavy", "nu_light", "sigma", "xi", "mobility", "status", "Fr", "seconds", "device", "note"],
              [(P["L"], P["t0"], P["At"], P["g"], P["U0"], P["nu_h"], P["nu_l"], P["sigma"], P["xi"], P["M"], r["status"], r["fr"], r["secs"], r["device"], r["note"].replace(",", ";"))])
    plt = plt_mod()
    fig = plt.figure(figsize=(12, 6.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.8])
    ax = fig.add_subplot(gs[0])
    rows = r["rows"]
    ax.plot(rows[:, 0], (rows[:, 2] - rows[0, 2]) / P["L"], "o", ms=4, label="front at phi = 0.5 (displacement / L)")
    if math.isfinite(r["fr"]):
        tt = np.linspace(rows[-5, 0], rows[-1, 0], 10)
        last = rows[-5:]
        c = np.polyfit(last[:, 0], (last[:, 2] - rows[0, 2]) / P["L"], 1)
        ax.plot(tt, np.polyval(c, tt), "r-", label=f"fit over the last five points: Fr = {r['fr']:.4f}")
    tt = np.linspace(0, rows[-1, 0], 10)
    ax.plot(tt, 0.217 * tt * math.sqrt(1.0 / P["At"]), "k:", label="slope of Fr = 0.217 [Fa17 p. 10]")
    ax.set_xlabel("t* = t / t0")
    ax.set_ylabel("front displacement / L")
    ax.set_title(f"case 3: planar Taylor bubble, L = {P['L']}, rho* = 1000, mu* = 100, Eo = 100, Re_r = 200, xi = {P['xi']:g}, M = {P['M']:.3g} [{r['status']}]", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    if r["final_phi"] is not None:
        a2 = fig.add_subplot(gs[1])
        im = a2.imshow(r["final_phi"].T, origin="lower", cmap="Greys", vmin=0, vmax=1, aspect="equal", interpolation="nearest")
        a2.set_title(f"phi at t* = {rows[-1, 0]:g} (grey heavy, white light)", fontsize=9)
        a2.set_xlabel("x (cells)")
        a2.set_ylabel("y")
        fig.colorbar(im, ax=a2, shrink=0.6)
    save(lb, fig, name)

FR_PUBLISHED = 0.217

def test_case3_planar_taylor_bubble(lb, l3_device):
    r = taylor_run(lb, l3_device)
    write_taylor(lb, r)
    print(r["status"], r["fr"], r["secs"], r["device"], r["note"])
    assert r["status"] == "pass", (r["status"], r["note"])
    assert abs(r["fr"] / FR_PUBLISHED - 1.0) <= 0.03, r["fr"]
