from functools import partial

import numpy as np
import pytest
from pyhelpers import optional_plt, save_png, savetxt_csv, build_output_dir

out_dir = partial(build_output_dir, name="m7_2")
plt_mod = optional_plt

def write_csv(lb, name, header, rows):
    savetxt_csv(out_dir(lb) / f"{name}.csv", header, rows)

def save(lb, fig, name):
    save_png(out_dir(lb) / f"{name}.png", fig)

def u_of(s):
    return np.asarray(s.fields["u"].host(), dtype=np.float64)

def rho_of(s):
    r = np.asarray(s.fields["rho"].host(), dtype=np.float64)
    return r[..., 0] if r.ndim == 4 else r

def cumulant_sim(lb, device, shape, nu, storage="f32", bulk_rate=1.0):
    return lb.Simulation(shape=shape, lattice="D3Q27", collision=lb.Cumulant(viscosity=nu, bulk_rate=bulk_rate), storage=storage, devices=device)

SHEAR_ROWS = [
    (32, 1e-2, 0.0, "f32", 0.01), (32, 1e-2, 0.1, "f32", 0.01), (64, 1e-3, 0.0, "f32", 0.01), (64, 1e-3, 0.1, "f32", 0.01),
    (32, 1e-2, 0.0, "f16s_sr", 0.03), (32, 1e-2, 0.1, "f16s_sr", 0.03),
]

def shear_run(lb, device, L, nu, u0, storage, amp=1e-2):
    k = 2 * np.pi / L
    steps = int(min(1.5 / (nu * k * k), 20000))
    every = max(1, steps // 100)
    s = cumulant_sim(lb, device, (L, 1, 1), nu, storage)
    s.init("u", f"{u0}, {amp}*sin(2*pi*x/{L}), 0")
    x = np.arange(L)
    ts, amps = [], []
    for t in range(0, steps + 1, every):
        if t:
            s.run(every)
        uy = u_of(s)[:, 0, 0, 1]
        ts.append(t)
        amps.append(np.abs(np.sum(uy * np.exp(-1j * k * x))) * 2 / L)
    ts, amps = np.array(ts, dtype=np.float64), np.array(amps)
    sel = ts > steps // 3
    slope = np.polyfit(ts[sel], np.log(amps[sel]), 1)[0]
    return ts, amps, -slope / (k * k) / nu

def test_shear_wave_viscosity(lb, device):
    results, curves = [], []
    for (L, nu, u0, st, tol) in SHEAR_ROWS:
        ts, amps, ratio = shear_run(lb, device, L, nu, u0, st)
        results.append((L, nu, u0, st, tol, ratio))
        curves.append((f"L={L} nu={nu:g} u0={u0} {st}", ts, amps / amps[0], np.exp(-nu * (2 * np.pi / L) ** 2 * ts), ratio))
        print(f"shear L={L} nu={nu:g} u0={u0} {st}: nu_m/nu = {ratio:.5f}")
    write_csv(lb, "shear_wave_ratios", ["L", "nu", "u0", "f16s_sr", "tolerance", "nu_m_over_nu"],
              [(L, nu, u0, st == "f16s_sr", tol, r) for (L, nu, u0, st, tol, r) in results])
    rows = []
    for i, (label, ts, a, ref, _) in enumerate(curves):
        rows += [(i, t, ai, ri) for t, ai, ri in zip(ts, a, ref)]
    write_csv(lb, "shear_wave_curves", ["row", "step", "a_over_a0", "analytic"], rows)
    plt = plt_mod()
    if plt:
        fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
        for label, ts, a, ref, ratio in curves:
            line, = ax.semilogy(ts, a, label=f"{label}: {ratio:.4f}")
            ax.semilogy(ts, ref, ":", color=line.get_color())
        ax.set_xscale("symlog", linthresh=1000)
        ax.set_xlabel("step")
        ax.set_ylabel("a(t) / a(0) (dotted: exp(-nu k^2 t))")
        ax.set_title("cumulant D3Q27 shear waves, legend: nu_m / nu")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
        save(lb, fig, "shear_wave_decay")
    for (L, nu, u0, st, tol, ratio) in results:
        assert abs(ratio - 1) <= tol, (L, nu, u0, st, ratio)

def sound_run(lb, device, w2, L=32, nu=1e-2, amp=1e-3):
    k = 2 * np.pi / L
    zeta = 2 / 9 * (1 / w2 - 0.5)
    G = k * k / 2 * (4 / 3 * nu + zeta)
    steps = int(3.0 / G)
    every = 5
    s = cumulant_sim(lb, device, (L, 1, 1), nu, bulk_rate=w2)
    s.init("rho", f"1 + {amp}*cos(2*pi*x/{L})")
    x = np.arange(L)
    ts, es = [], []
    for t in range(0, steps + 1, every):
        if t:
            s.run(every)
        r = rho_of(s)[:, 0, 0]
        j = r * u_of(s)[:, 0, 0, 0]
        ts.append(t)
        es.append(np.abs(np.sum((r - 1) * np.exp(-1j * k * x))) ** 2 / 3 + np.abs(np.sum(j * np.exp(-1j * k * x))) ** 2)
    ts, es = np.array(ts, dtype=np.float64), np.array(es)
    sel = ts > steps // 3
    slope = np.polyfit(ts[sel], np.log(es[sel]), 1)[0]
    zm = 2 * (-slope / 2) / k ** 2 - 4 / 3 * nu
    return ts, es, zm, zeta

def test_sound_wave_bulk_viscosity(lb, device):
    res = []
    plt = plt_mod()
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True) if plt else (None, None)
    rows = []
    for w2 in (1.0, 1.5):
        ts, es, zm, z = sound_run(lb, device, w2)
        res.append((w2, zm, z))
        rows += [(w2, t, e / es[0]) for t, e in zip(ts, es)]
        print(f"sound omega_2 = {w2}: zeta_m = {zm:.6f}, (2/9)(1/omega_2 - 1/2) = {z:.6f}, ratio {zm / z:.5f}")
        if ax is not None:
            ax.semilogy(ts, es / es[0], label=f"omega_2 = {w2}: zeta_m / zeta = {zm / z:.4f}")
    write_csv(lb, "sound_wave_energy", ["omega_2", "step", "E_over_E0"], rows)
    write_csv(lb, "sound_wave_zeta", ["omega_2", "zeta_measured", "zeta_formula"], res)
    if ax is not None:
        ax.set_xlabel("step")
        ax.set_ylabel("acoustic energy E(t) / E(0)")
        ax.set_title("cumulant D3Q27 sound wave, L = 32, nu = 0.01")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower left", framealpha=0.9)
        save(lb, fig, "sound_wave_decay")
    for w2, zm, z in res:
        assert abs(zm / z - 1) <= 0.02, (w2, zm, z)

def test_taylor_green_galilean_correction(lb, device):
    L, nu, u0, U = 32, 1e-2, 0.096, 0.001
    Lz = 3 * L // 2
    k2 = (2 * np.pi / L) ** 2 + (4 * np.pi / (3 * L)) ** 2
    steps = int(1.0 / (nu * k2))
    s = cumulant_sim(lb, device, (L, 3, Lz), nu)
    s.init("rho", f"1 + {3 * U * U / 2}*(cos(4*pi*x/{L}) + cos(8*pi*z/{3 * L}))")
    s.init("u", f"{u0} + {U}*sin(2*pi*x/{L})*cos(4*pi*z/{3 * L}), 0, {-1.5 * U}*cos(2*pi*x/{L})*sin(4*pi*z/{3 * L})")
    x = np.arange(L)[:, None]
    z = np.arange(Lz)[None, :]
    kern = np.exp(-2j * np.pi * x / L) * np.sin(4 * np.pi * z / (3 * L))
    ts, amps = [], []
    for t in range(0, steps + 1, 2):
        if t:
            s.run(2)
        w = u_of(s)[:, 1, :, 2]
        ts.append(t)
        amps.append(np.abs(np.sum(w * kern)))
    ts, amps = np.array(ts, dtype=np.float64), np.array(amps)
    sel = ts > steps // 3
    ratio = -np.polyfit(ts[sel], np.log(amps[sel]), 1)[0] / k2 / nu
    print(f"Taylor-Green L = {L}, nu = {nu}, u0 = {u0}: nu_m / nu = {ratio:.5f} ({steps} steps)")
    write_csv(lb, "taylor_green", ["step", "amplitude", "analytic"], np.column_stack([ts, amps / amps[0], np.exp(-nu * k2 * ts)]))
    plt = plt_mod()
    if plt:
        fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
        ax.semilogy(ts, amps / amps[0], label=f"cumulant: nu_m / nu = {ratio:.5f}")
        ax.semilogy(ts, np.exp(-nu * k2 * ts), ":", label="exp(-nu k^2 t)")
        ax.set_xlabel("step")
        ax.set_ylabel("w-mode amplitude / initial")
        ax.set_title("Taylor-Green [GSPK (104)-(107)], 32 x 3 x 48, u0 = 0.096")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower left", framealpha=0.9)
        save(lb, fig, "taylor_green")
    assert abs(ratio - 1) <= 0.005, ratio

def test_pipe_poiseuille_and_force_balance(lb, device):
    R, umax, tau = 63, 0.1, 1.0
    nu = (tau - 0.5) / 3
    f = 4 * nu * umax / R ** 2
    n = 2 * R + 2
    s = cumulant_sim(lb, device, (1, n, n), nu)
    s.add(lb.BodyForce((f, 0.0, 0.0)))
    c = R + 0.5
    walls = lb.Box((-2.0, -2.0, -2.0), (3.0, n + 2.0, n + 2.0)) - lb.Cylinder((0.5, c, c), R, axis="x", length=8.0)
    body = s.geometry.add(walls, kind="wall", force=True)
    diag = s.diagnostics.add(lb.BodyForce(body, every=1000))
    j, k = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    r2 = (j - c) ** 2 + (k - c) ** 2
    fluid = r2 < R * R
    theo = f / (4 * nu) * (R * R - r2)
    limit = int(20 * (2 * R) ** 2 / nu)
    E_prev, E, t = 1.0, 1.0, 0
    hist = [(0, 1.0)]
    first = True
    while t < limit:
        s.run(1000)
        t += 1000
        u = u_of(s)[0]
        if first:
            moving = np.abs(u).sum(-1) > 0
            assert np.array_equal(moving, fluid), "the voxelised pipe is not the geometry"
            first = False
        sim_u = np.sqrt((u ** 2).sum(-1))[fluid]
        E = float(np.sqrt(np.sum((sim_u - theo[fluid]) ** 2) / np.sum(theo[fluid] ** 2)))
        hist.append((t, E))
        if abs(E - E_prev) <= 1e-6 * E:
            break
        E_prev = E
    rows = np.asarray(diag.values())
    Fw = abs(rows[-1, 1])
    Fb = f * fluid.sum()
    bal = abs(Fw - Fb) / Fb
    print(f"pipe R = {R}: E = {100 * E:.4f} % after {t} steps; wall force {Fw:.6e}, body force {Fb:.6e}, balance {100 * bal:.4f} %")
    write_csv(lb, "pipe_convergence", ["step", "E"], hist)
    mid = n // 2
    prof = np.column_stack([np.arange(n), np.sqrt((u_of(s)[0, :, mid] ** 2).sum(-1)), np.where(fluid[:, mid], theo[:, mid], 0.0)])
    write_csv(lb, "pipe_profile", ["j", "u_sim", "u_theory"], prof)
    plt = plt_mod()
    if plt:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        a1.plot(prof[:, 0], prof[:, 1], "o", ms=3, label="cumulant, f32")
        a1.plot(prof[:, 0], prof[:, 2], "-", label="analytic [MT eq. (175)]")
        a1.set_xlabel("y node index (z = 64)")
        a1.set_ylabel("|u|")
        a1.set_title(f"pipe R = 63: E = {100 * E:.3f} %, force balance {100 * bal:.3f} %")
        a1.legend(loc="lower center", framealpha=0.9)
        a1.grid(True, alpha=0.3)
        h = np.asarray(hist)
        a2.semilogy(h[:, 0], h[:, 1])
        a2.set_xlabel("step")
        a2.set_ylabel("E")
        a2.grid(True, alpha=0.3)
        save(lb, fig, "pipe")
    assert E <= 0.01, E
    assert bal <= 0.01, (Fw, Fb)

def wave_series(lb, device, nx, kind):
    nu = 0.2
    coll = lb.Cumulant(viscosity=nu) if kind == "CUMULANT" else lb.SRT(viscosity=nu)
    s = lb.Simulation(shape=(nx, 8, 1), lattice="D3Q27", collision=coll, storage="f32", devices=device)
    s.boundary("x-", lb.EquilibriumBoundary(1.0, (0.1, 0.0, 0.0)))
    s.boundary("x+", lb.CharacteristicBoundary(sigma=0.0))
    s.init("rho", "1 + 0.1*exp(-(x-110)**2/200)")
    s.init("u", "0.1, 0.1*exp(-(x-110)**2/20), 0")
    ts, rr = [], []
    for t in range(0, 331, 5):
        if t:
            s.run(5)
        ts.append(t)
        rr.append(rho_of(s)[:200].mean(axis=(1, 2)))
    return np.array(ts), np.array(rr)

def test_open_face_plane_wave_reflection(lb, device):
    out = {}
    for kind in ("CUMULANT", "SRT"):
        ts, ref = wave_series(lb, device, 800, kind)
        _, run = wave_series(lb, device, 200, kind)
        I = (ref[:, 190] - 1.0).max()
        assert I > 0.02, I
        series = np.abs(run[:, 100:195] - ref[:, 100:195]).max(axis=1) / I
        R = series[ts >= 140].max()
        out[kind] = (R, ts, series, run, ref)
        print(f"plane wave {kind} D3Q27: reflection {100 * R:.3f} % of the incident peak {I:.4f}")
    R, ts, series, run, ref = out["CUMULANT"]
    write_csv(lb, "open_plane_wave_series", ["t", "cumulant_diff_over_I", "srt_diff_over_I"], np.column_stack([ts, series, out["SRT"][2]]))
    sel = [list(ts).index(t) for t in (150, 250)]
    write_csv(lb, "open_plane_wave_profiles", ["x", "rho_t150", "rho_ref_t150", "rho_t250", "rho_ref_t250"],
              np.column_stack([np.arange(200), run[sel[0]], ref[sel[0]], run[sel[1]], ref[sel[1]]]))
    plt = plt_mod()
    if plt:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        for i, t in zip(sel, (150, 250)):
            line, = a1.plot(np.arange(200), run[i] - 1, label=f"t = {t}, box 200 (open x+)")
            a1.plot(np.arange(200), ref[i] - 1, ":", color=line.get_color(), label=f"t = {t}, reference box 800")
        a1.set_xlabel("x")
        a1.set_ylabel("mean rho - 1")
        a1.legend(loc="upper left", framealpha=0.9, fontsize=8)
        a1.grid(True, alpha=0.3)
        a2.plot(ts, 100 * series, label=f"cumulant: max over t >= 140 {100 * R:.3f} %")
        a2.plot(ts, 100 * out["SRT"][2], "--", label=f"SRT (D3Q27): {100 * out['SRT'][0]:.3f} %")
        a2.axvline(140, color="grey", lw=0.8)
        a2.axhline(1.5, color="red", lw=0.8, ls=":")
        a2.set_xlabel("t")
        a2.set_ylabel("max |rho - rho_ref| / I  over 100 <= x <= 194 (%)")
        a2.legend(loc="upper left", framealpha=0.9, fontsize=8)
        a2.grid(True, alpha=0.3)
        save(lb, fig, "open_plane_wave")
    assert R <= 0.015, R
