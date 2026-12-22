"""Figures of the validation cases: flow field from the snapshots (--frames, written by the case scripts) and comparison with the reference data."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import compare
from compare import RT_SOURCES, pick, ref, res, shifted_time
from look import SPEED, THERMAL, Levels, bar, diverging, field, marks, picture_on, rim, use

FRAMES = RENDERS = None

def snap(name):
    """Snapshot file, or a snapshot number of a case that streams one file per time, or None."""
    p = Path(FRAMES) / (name + ".npz") if FRAMES else None
    return np.load(p) if p and p.exists() else None

def psi(u):
    """Stream function of u[x, y, c] (cell units) that is 0 on the bottom wall."""
    s = np.cumsum(u[..., 0], axis=1)
    return s - 0.5 * u[..., 0]

def label(ax, x, y, text, color, **kw):
    ax.annotate(text, (x, y), color=color, **{**dict(xytext=(5, 0), textcoords="offset points", va="center", fontsize=matplotlib.rcParams["xtick.labelsize"]), **kw})

def tag(ax, text, t):
    ax.text(0.0, -0.035, text, transform=ax.transAxes, va="top", ha="left", color=t["soft"], fontsize=matplotlib.rcParams["xtick.labelsize"])

def cavity2d(t):
    fig = plt.figure(figsize=(13.2, 4.7), layout="constrained")
    g, images = fig.add_gridspec(2, 4, width_ratios=[1, 1, 2.05, 2.05]), []
    for k, Re in enumerate((100, 1000, 5000, 7500)):
        ax, z = fig.add_subplot(g[k // 2, k % 2]), snap(f"cavity2d_steady_re{Re}")
        if z is None:
            continue
        u = z["u"]
        N = u.shape[0]
        im = field(ax, np.hypot(u[..., 0], u[..., 1]), (0, 1, 0, 1), SPEED.reversed() if t["name"] == "light" else SPEED, 0, 0.7)
        images.append(ax)
        s, c = psi(u.astype(np.float64)) / N, (np.arange(N) + 0.5) / N
        ax.contour(c, c, s.T, levels=np.linspace(s.min() * 0.97, -0.004, 9), colors=t["ink"], linewidths=0.55, linestyles="solid", alpha=0.8)
        ax.contour(c, c, s.T, levels=[1e-5, 1e-4, 5e-4, 1.5e-3], colors=t["ink"], linewidths=0.55, alpha=0.8)
        ax.set_title(f"Re = {Re}", fontsize=10.5)
    if images:
        bar(fig, im, images, r"speed $/\,U$", t, location="bottom", shrink=0.6, pad=0.03)
    au, av = fig.add_subplot(g[:, 2]), fig.add_subplot(g[:, 3])
    gu, gv, eu, ev = ref("ghia1982_u"), ref("ghia1982_v"), ref("erturk2005_u"), ref("erturk2005_v")
    for k, Re in enumerate((100, 400, 1000, 3200, 5000, 7500)):
        d, c = res(f"cavity2d_re{Re}"), t["ramp"][k]
        ok = ~((Re == 3200) & (np.abs(gu["y"] - 0.4531) < 1e-3))
        au.plot(d["u_x_on_vertical_centreline"], d["s"], color=c, label=f"{Re}")
        au.plot(gu[f"Re{Re}"][ok], gu["y"][ok], **{**marks(t, 0, 4.2), "mec": c})
        ok = ~((Re == 400) & (np.abs(gv["x"] - 0.9063) < 1e-3))
        av.plot(d["s"], d["u_y_on_horizontal_centreline"], color=c)
        av.plot(gv["x"][ok], gv[f"Re{Re}"][ok], **{**marks(t, 0, 4.2), "mec": c})
        if f"Re{Re}" in eu:
            au.plot(eu[f"Re{Re}"], eu["y"], **{**marks(t, 2, 3.8), "mec": c})
            av.plot(ev["x"], ev[f"Re{Re}"], **{**marks(t, 2, 3.8), "mec": c})
    au.plot([], [], **marks(t, 0, 4.2), label="Ghia et al. 1982")
    au.plot([], [], **marks(t, 2, 3.8), label="Erturk et al. 2005")
    au.set(xlabel=r"$u\,/\,U$ on $x = L/2$", ylabel=r"$y\,/\,L$", title="Horizontal velocity", xlim=(-0.6, 1.05), ylim=(0, 1))
    av.set(xlabel=r"$x\,/\,L$", ylabel=r"$v\,/\,U$ on $y = L/2$", title="Vertical velocity", xlim=(0, 1), ylim=(-0.65, 0.55))
    au.legend(loc="lower right", title="Re (lines: TurboLBM)", title_fontsize=9.5, bbox_to_anchor=(1.0, 0.08))
    return fig

def step(t):
    fig = plt.figure(figsize=(13.2, 4.6), layout="constrained")
    g, images = fig.add_gridspec(3, 2, width_ratios=[1.75, 1]), []
    for k, Re in enumerate((100, 400, 800)):
        ax, z = fig.add_subplot(g[k, 0]), snap(f"step_steady_re{Re}")
        if z is None:
            continue
        h, inlet = int(z["h"]), int(z["inlet"])
        v = z["u"][inlet - 2 * h:inlet + 22 * h, 1:-1].astype(np.float64)
        v[:2 * h + 1, :h] = 0.0
        ext = (-2, 22, 0, 2)
        im = field(ax, np.hypot(v[..., 0], v[..., 1]), ext, SPEED.reversed() if t["name"] == "light" else SPEED, 0, 1.5)
        ax.set_aspect(1.35)
        images.append(ax)
        s = psi(v) / h
        x, y = np.linspace(ext[0], ext[1], v.shape[0]), (np.arange(v.shape[1]) + 0.5) / h
        ax.contour(x, y, s.T, levels=np.r_[np.linspace(-0.06, -0.004, 5), np.linspace(0.05, 0.95, 9), np.linspace(1.002, 1.05, 5)], colors=t["ink"], linewidths=0.5, linestyles="solid", alpha=0.75)
        ax.add_patch(plt.Rectangle((-2, 0), 2, 1, color=t["body"], lw=0))
        ax.set_title(f"Re = {Re}", fontsize=10.5)
        if k == 2:
            ax.set_xticks([0, 5, 10, 15, 20])
            ax.set_xlabel(r"$x\,/\,h$")
    if images:
        bar(fig, im, images, r"speed $/$ mean inflow speed", t, location="bottom", shrink=0.4)
    ax = fig.add_subplot(g[:, 1])
    d, e, m = res("step_lengths"), ref("erturk2008_bfs"), ref("armaly1983_x1")
    k = (np.array(e["expansion_ratio"]) == 2.0) & (e["Re"] <= 800)
    for i, (q, name) in enumerate((("X1", "lower wall: reattachment"), ("X2", "upper wall: separation"), ("X3", "upper wall: reattachment"))):
        ax.plot(d["Re"], d[q + "_over_h"], color=t["series"][i], label=name)
        ax.plot(e["Re"][k], e[q][k], **{**marks(t, 0), "mec": t["series"][i]})
    ax.plot([], [], **marks(t, 0), label="Erturk 2008")
    cols = [c for c in m if c != "Re"]
    ok = m["Re"] <= 800
    ax.plot(m["Re"][ok], m[cols[0]][ok], ls="none", marker="x", ms=5, color=t["soft"], label="Armaly et al. 1983, experiment (3D above Re 400)")
    ax.set(xlabel="Re", ylabel=r"distance from the step $/\,h$", title="Separation and reattachment", xlim=(50, 830), ylim=(0, 27))
    ax.legend(loc="upper left")
    return fig

def series(ax, t, x, y, k, name, **kw):
    ax.plot(x, y, color=t["series"][k], label=name, **kw)

def rising_bubble(t):
    fig = plt.figure(figsize=(13.2, 7.6), layout="constrained")
    g, images = fig.add_gridspec(2, 5, width_ratios=[1.0, 1.0, 1.0, 2.2, 2.2]), []
    for row, case in enumerate((1, 2)):
        z = snap(f"bubble_case{case}")
        for k, time in enumerate((1.0, 2.0, 3.0)):
            ax = fig.add_subplot(g[row, k])
            if z is None:
                continue
            i = int(np.argmin(np.abs(z["t"] - time)))
            p, u = z["phi"][i].astype(np.float32), z["u"][i].astype(np.float32)
            n = p.shape[0]
            im = field(ax, np.hypot(u[..., 0], u[..., 1])[:, : int(1.6 * n)], (0, 1, 0, 1.6), SPEED.reversed() if t["name"] == "light" else SPEED, 0, 0.45)
            c = (np.arange(n) + 0.5) / n
            ax.contour(c, (np.arange(int(1.6 * n)) + 0.5) / n, p[:, : int(1.6 * n)].T, levels=[0.5], colors=t["series"][1], linewidths=1.8)
            ax.set_title(f"case {case}, t = {time:g}", fontsize=10.5)
            images.append(ax)
        N = max(int(n) for c, n in zip(res("rising_bubble")["case"], res("rising_bubble")["N"]) if c == case)
        d = res(f"rising_bubble_case{case}_n{N}")
        for j, (q, r, yl, ti) in enumerate((("v_c", "Vc", "rise velocity", "Rise velocity"), ("circularity", "circularity", "circularity", "Circularity"))):
            ax = fig.add_subplot(g[row, 3 + j])
            for m, grp in enumerate(("TP2D", "FreeLIFE", "MooNMD")):
                h = ref(f"hysing2009_case{case}_group{m + 1}")
                ax.plot(h["t"], h[r], color=t["ink"], lw=1.1, ls=["-", "--", ":"][m], label=grp + " (Hysing et al. 2009)", zorder=4)
            ax.plot(d["t"], d[q], color=t["series"][0], lw=3.6, alpha=0.75, label=f"TurboLBM, {N} cells per width", zorder=3)
            ax.set(xlabel="time", ylabel=yl, title=f"{ti}, case {case}", xlim=(0, 3))
            if j == 0:
                ax.legend(loc="lower right")
    if images:
        bar(fig, im, images, "speed", t, location="bottom", shrink=0.5)
    return fig

def capillary_wave(t):
    fig = plt.figure(figsize=(13.2, 3.9), layout="constrained")
    axes = fig.subplots(1, 4, width_ratios=[1, 1, 1, 0.8])
    e = res("capillary_wave")
    N = int(max(e["N"]))
    for k, (ax, r) in enumerate(zip(axes, (1, 10, 1000))):
        d = res(f"capillary_wave_ratio{r}_n{N}")
        ax.axhline(0, color=t["soft"], lw=0.8)
        ax.plot(d["omega0_t"], d["a_over_a0"], color=t["series"][0], lw=2.4, label=f"TurboLBM, {N} cells")
        ax.plot(d["omega0_t"][::12], d["exact"][::12], **marks(t, 0, 4.2), label="exact, Prosperetti 1981")
        ax.set(xlabel=r"$\omega_0 t$", title=f"density ratio {r}", xlim=(0, 25), ylim=(-1, 1.25))
        o = e["density_ratio"] == r
        axes[3].loglog(e["N"][o], e["rms_error_over_a0"][o], "-", marker="osD"[k], ms=5, color=t["series"][k], label=f"ratio {r}")
    n = np.array([128.0, N])
    axes[3].loglog(n, 0.012 * (128 / n), color=t["soft"], lw=1, ls="--", label="first order")
    axes[3].set(xlabel="cells per wavelength", ylabel=r"rms difference $/\,a_0$", title="Grid refinement")
    axes[3].set_xticks([128, 256, 512], ["128", "256", "512"])
    axes[3].minorticks_off()
    axes[3].legend(loc="best", fontsize=8.5)
    axes[0].set_ylabel(r"amplitude $a\,/\,a_0$")
    axes[0].legend(loc="upper right")
    return fig

def cylinder_channel(t):
    fig = plt.figure(figsize=(13.2, 6.0), layout="constrained")
    g = fig.add_gridspec(2, 3, height_ratios=[1, 1.05])
    ax, z = fig.add_subplot(g[0, :]), snap("cylinder_2d2")
    if z is not None:
        D, w = float(z["D"]), z["w"][-1].astype(np.float32)
        ext = (-float(z["cx"]) / D, (w.shape[0] * 2 - float(z["cx"])) / D, -float(z["cy"]) / D, (w.shape[1] * 2 - float(z["cy"])) / D)
        im = field(ax, rim(w, ext), ext, diverging(t), -12, 12)
        ax.set_xlim(ext[0], ext[1] - 0.3)
        ax.add_patch(plt.Circle((0, 0), 0.5, color=t["body"], lw=0))
        bar(fig, im, ax, r"$\omega D\,/\,\bar U$", t, shrink=0.85)
        ax.set_title("Case 2D-2, Re = 100: vorticity")
    h, r, d = res("cylinder_2d2_history"), ref("schaefer1996_2d"), res("cylinder_channel")
    for k, (c, name, lab) in enumerate((("cD", "cDmax", "drag coefficient"), ("cL", "cLmax", "lift coefficient"))):
        ax = fig.add_subplot(g[1, k])
        x = h["t_U_over_D"] - h["t_U_over_D"][-1] + 12
        near = h[c][x > 0]
        lo, hi = (pick(r, q, case="2D-2", quantity=name, source="SchaeferTurek1996 bounds") for q in ("lower", "upper"))
        ax.axhspan(lo, hi, color=t["soft"], alpha=0.35, lw=0, label="reference interval of the maximum")
        ax.plot(x, h[c], color=t["series"][0], label="TurboLBM")
        ax.set(xlim=(0, 12), ylim=(near.min() - 0.4 * np.ptp(near), near.max() + 0.1 * np.ptp(near)), title=f"Case 2D-2: {lab}", xlabel=r"$t\,\bar U\,/\,D$")
        ax.legend(loc="lower left", ncol=2)
    Ds = sorted(set(d["D_cells"]))
    ax = fig.add_subplot(g[1, 2])
    exact = {"cD": 5.57953523384, "cL": 0.010618948146, "dP": 0.11752016697 / 0.04}
    for k, (q, lab) in enumerate((("cD", "drag"), ("cL", "lift"), ("dP", "pressure difference"))):
        e = [100 * abs(pick(d, "value", case="2D-1", quantity=q, D_cells=D) / exact[q] - 1) for D in Ds]
        ax.loglog(Ds, e, "o-", color=t["series"][k], ms=6, label=lab)
    ax.loglog(Ds, 1.6 * (Ds[0] / np.array(Ds)) ** 2, color=t["soft"], lw=1, ls="--", label="second order")
    ax.set(xlabel="cells per diameter", ylabel="difference from Nabh 1998 (%)", title="Case 2D-1, Re = 20: grid dependence")
    ax.set_xticks(Ds, [f"{int(D)}" for D in Ds])
    ax.xaxis.minorticks_off()
    ax.legend(loc="lower left")
    return fig

def cylinder_free(t):
    fig = plt.figure(figsize=(13.2, 5.6), layout="constrained")
    g = fig.add_gridspec(2, 3, height_ratios=[1, 1.05])
    ax, z = fig.add_subplot(g[0, :]), snap("cylinder_free_re100")
    if z is not None:
        D, w = float(z["D"]), z["w"][-1].astype(np.float32)
        im = field(ax, rim(w, (-4, 28, -9, 9)), (-4, 28, -9, 9), diverging(t), -2.2, 2.2)
        ax.set_ylim(-3.4, 3.4)
        ax.add_patch(plt.Circle((0, 0), 0.5, color=t["body"], lw=0))
        ax.set_title("Vortex street at Re = 100: vorticity")
        bar(fig, im, ax, r"$\omega D\,/\,U$", t, shrink=0.8)
    d, r = res("cylinder_free"), ref("cylinder_free")
    src, typ = np.array(r["source"]), np.array(r["type"])
    w, p = (src == "Williamson1989") & np.array(["table" in s for s in typ]), src == "Park1998"
    h = src == "Henderson1995"
    for k, (q, yl, ti) in enumerate((("St", r"$St = f D\,/\,U$", "Strouhal number"), ("cD_mean", r"mean $c_D$", "Drag"), ("cL_rms", r"rms $c_L$", "Lift fluctuation"))):
        ax = fig.add_subplot(g[1, k])
        if k == 0:
            ax.plot(r["Re"][w], r["St"][w], ls="none", marker="o", ms=3.6, mfc=t["surface"], mec=t["soft"], mew=1, label="Williamson 1989, experiment")
            ax.plot(r["Re"][p], r["St"][p], **marks(t, 1), label="Park et al. 1998")
        else:
            c = "Cd_mean" if k == 1 else "Cl_rms_derived"
            ax.plot(r["Re"][p], r[c][p], **marks(t, 1), label="Park et al. 1998")
            if k == 1:
                ax.plot(r["Re"][h], r[c][h], color=t["ink"], lw=1.1, ls="--", label="Henderson 1995, fit")
        ok = np.isfinite(d[q])
        ax.plot(d["Re"][ok], d[q][ok], "-", color=t["series"][0], marker="o", ms=5, label="TurboLBM", zorder=3)
        ax.set(xlabel="Re", ylabel=yl, title=ti, xlim=(15 if k == 1 else 45, 190))
        if k == 1:
            ax.set_ylim(1.2, 2.2)
        ax.legend(loc="upper right" if k == 1 else "lower right")
    return fig

def cylinder_oscillating(t):
    fig = plt.figure(figsize=(13.2, 6.4), layout="constrained")
    g = fig.add_gridspec(2, 5, width_ratios=[1.35, 1, 1, 1, 1])
    z, p, m = snap("cylinder_oscillating"), compare.oscillating_profiles(), ref("dutsch1998_profiles_measured")
    ax = fig.add_subplot(g[0, 0])
    if z is not None:
        i, D = int(np.argmin(np.abs(z["t"] % 1 - 0.5))), float(z["D"])
        x = -float(z["A"]) / D * np.sin(2 * np.pi * float(z["t"][i]))
        im = field(ax, rim(z["w"][i], (-4, 4, -3, 3), (x, 0)), (-4, 4, -3, 3), diverging(t), -14, 14)
        ax.set(xlim=(-2.6, 2.6), ylim=(-1.9, 1.9))
        ax.add_patch(plt.Circle((x, 0), 0.5, color=t["body"], lw=0))
        ax.set_title("Vorticity, phase 180°")
    ax = fig.add_subplot(g[1, 0])
    f, r = res("cylinder_oscillating_force"), ref("dutsch1998_force")
    ax.plot(f["t_over_T"], 2 * f["Fx_over_rho_D_Um2"], color=t["series"][0], label="TurboLBM")
    ax.plot(r["t_over_T"][::2], r["CF_setC"][::2], **marks(t, 0, 4.2), label="Dütsch et al., computed")
    ax.set(xlabel=r"$t\,/\,T$", ylabel=r"$2F\,/\,(\rho U_m^2 D)$", title="In-line force", xlim=(0, 1), ylim=(-5, 6.6))
    ax.legend(loc="upper right")
    for k, x in enumerate((-0.6, 0.0, 0.6, 1.2)):
        for row, c in enumerate(("u", "v")):
            ax = fig.add_subplot(g[row, 1 + k])
            for j, ph in enumerate((180, 210, 330)):
                a, b = ((q["phase_deg"] == ph) & (np.abs(q["x_over_D"] - x) < 1e-3) for q in (p, m))
                ax.plot(p[f"{c}_over_Um"][a], p["y_over_D"][a], color=t["series"][j], label=f"{ph}°")
                ax.plot(m[f"{c}_over_Umax"][b], m["y_over_D"][b], **{**marks(t, j, 3.8), "mec": t["series"][j]})
            ax.set(ylim=(-1.4, 1.4), title=f"x = {x:g} D".replace("-", "−") if row == 0 else "", xlabel=rf"${c}\,/\,U_m$", xlim=(-1.35, 1.35) if c == "u" else (-1, 1))
            if k:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(r"$y\,/\,D$")
            if k == 3 and row == 0:
                ax.legend(loc="lower right", title="phase", title_fontsize=9)
    return fig

def dipole_wall(t):
    fig = plt.figure(figsize=(13.2, 7.4), layout="constrained")
    top, low = fig.subfigures(2, 1, height_ratios=[1.05, 1])
    images = top.subplots(1, 4)
    a, b, c = low.subplots(1, 3)
    z = snap("dipole_re2500")
    for k, time in enumerate((0.0, 0.34, 0.6, 1.0)):
        ax = images[k]
        if z is not None:
            i = int(np.argmin(np.abs(z["t"] - time)))
            im = field(ax, z["w"][i].astype(np.float32), (-1, 1, -1, 1), diverging(t), -200, 200)
            ax.set(xlim=(0.0, 1.0) if k else (-0.5, 0.5), ylim=(-0.5, 0.5))
            ax.set_title(f"Re = 2500, t = {z['t'][i]:.2f}", fontsize=10.5)
    if z is not None:
        bar(top, im, images, r"$\omega$", t, shrink=0.8)
    r, gl = ref("clercx2006_maxima"), ref("clercx2006_global")
    for k, Re in enumerate((625, 1250, 2500, 5000)):
        h, col = res(f"dipole_wall_re{Re}"), t["ramp"][k + 1]
        if h is None:
            continue
        a.plot(h["t"], h["E"], color=col)
        b.semilogy(h["t"], h["Omega"], color=col, label=f"Re {Re}")
        s = gl["Re"] == Re
        a.plot(gl["t"][s], gl["E_SM"][s], **{**marks(t), "mec": col})
        b.plot(gl["t"][s], gl["Omega_SM"][s], **{**marks(t), "mec": col})
        for q in ("1", "2"):
            b.plot(pick(r, f"t{q}_Omega", Re=Re, method="SM"), pick(r, f"Omega{q}", Re=Re, method="SM"), **{**marks(t), "mec": col})
        label(a, 0.97, float(np.interp(0.97, h["t"], h["E"])), f"Re {Re}", col, xytext=(0, 10))
    d = res("dipole_wall")
    for k, q in enumerate(("1", "2")):
        c.loglog(d["Re"], d[f"Omega{q}"], color=t["series"][k], marker=".", label=["first collision", "second collision"][k])
        s = np.array([m == "SM" for m in r["method"]])
        c.plot(r["Re"][s], r[f"Omega{q}"][s], **{**marks(t), "mec": t["series"][k]})
    a.set(xlabel=r"$t\,U\,/\,W$", ylabel=r"$E$", title="Kinetic energy", xlim=(0, 1.1), ylim=(0.5, 2.05))
    b.set(xlabel=r"$t\,U\,/\,W$", ylabel=r"$\Omega$", title="Enstrophy", xlim=(0, 1.0), ylim=(120, 9000))
    b.set_yticks([200, 500, 1000, 2000, 5000], ["200", "500", "1000", "2000", "5000"])
    b.minorticks_off()
    c.set(xlabel="Re", ylabel=r"maximum of $\Omega$", title="Enstrophy peaks")
    c.set_xticks([625, 1250, 2500, 5000], ["625", "1250", "2500", "5000"])
    c.set_yticks([300, 1000, 3000], ["300", "1000", "3000"])
    c.minorticks_off()
    c.plot([], [], **marks(t), label="Clercx and Bruneau 2006")
    b.legend(loc="upper right")
    c.legend(loc="upper left")
    return fig

def natural_convection(t):
    fig = plt.figure(figsize=(13.2, 5.6), layout="constrained")
    g = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1.75, 1.75])
    d, r = res("natural_convection"), ref("natconv")
    for k, Ra in enumerate((1e3, 1e4, 1e5, 1e6, 1e7, 1e8)):
        ax, z = fig.add_subplot(g[k // 3, k % 3]), snap(f"natconv_steady_ra{Ra:.0e}")
        if z is None:
            continue
        T = z["T"]
        im = field(ax, T, (0, 1, 0, 1), THERMAL, -0.5, 0.5)
        c = (np.arange(T.shape[0]) + 0.5) / T.shape[0]
        ax.contour(c, c, T.T, levels=np.arange(-0.45, 0.46, 0.1), colors="white", linewidths=0.6, linestyles="solid", alpha=0.85)
        ax.set_title(rf"Ra = $10^{int(np.log10(Ra))}$", fontsize=10.5)
    dv, lq = (np.array([s == n for s in r["source"]]) for n in ("deVahlDavis1983", "LeQuere1991"))
    for j, (qs, ti) in enumerate(((("Nu_mean",), "Mean Nusselt number"), (("u_max", "v_max"), "Peak velocities"))):
        ax = fig.add_subplot(g[:, 3 + j])
        for k, q in enumerate(qs):
            c = {"Nu_mean": "Nu_half"}.get(q, q)
            ax.loglog(d["Ra"], d[q], color=t["series"][k], marker=".", label="TurboLBM" if j == 0 else ["TurboLBM, u on the vertical mid-line", "TurboLBM, v on the horizontal mid-line"][k])
            ax.plot(r["Ra"][dv], r[c][dv], **marks(t, 0, 7), label="de Vahl Davis 1983" if k == 0 else None)
            ax.plot(r["Ra"][lq], r[c][lq], **marks(t, 1, 7), label="Le Quéré 1991" if k == 0 else None)
        ax.set(xlabel="Ra", title=ti, ylabel="Nu" if j == 0 else r"velocity $/\,(\alpha/L)$")
        ax.legend(loc="lower right")
    return fig

def rayleigh_benard(t):
    fig = plt.figure(figsize=(13.2, 7.4), layout="constrained")
    g = fig.add_gridspec(2, 3, height_ratios=[1.25, 1])
    ax, z = fig.add_subplot(g[0, :2]), snap("rb_turb_ra1e+08")
    if z is not None:
        im = field(ax, z["T"][-1].astype(np.float32), (0, 2, 0, 1), THERMAL, -0.35, 0.35)
        ax.set_title(r"Temperature at Ra = $10^8$, Pr = 1")
        bar(fig, im, ax, r"$(T - T_m)\,/\,\Delta T$", t, location="bottom", shrink=0.5)
    d, r, o, c = res("rayleigh_benard"), ref("clever1974_nu"), res("rayleigh_benard_onset"), res("rayleigh_benard_critical")
    a = fig.add_subplot(g[1, 0])
    a.axhline(0, color=t["soft"], lw=0.8)
    a.plot(o["Ra"], o["linear_theory"], color=t["ink"], lw=1.2, ls="--", label="linear theory, zero at 1707.76")
    a.plot(o["Ra"], o["growth_rate"], "o", color=t["series"][0], ms=6, label=f"TurboLBM, zero at {float(c['value'][0]):.2f}")
    a.set(xlabel="Ra", ylabel=r"growth rate $\sigma H^2/\alpha$", title="Growth of a small roll, Pr = 0.71")
    a.legend(loc="lower right")
    a = fig.add_subplot(g[1, 1])
    k = d["Ra"] >= 1500
    a.semilogx(d["Ra"][k], d["Nu"][k], ".-", color=t["series"][0], label="TurboLBM")
    a.plot(r["Ra"], r["a3.117_Pr0.71"], **marks(t), label="Clever and Busse 1974")
    a.set(xlabel="Ra", ylabel="Nu", title="Steady rolls, Pr = 0.71")
    a.set_xticks([2e3, 5e3, 1e4, 2e4, 5e4], ["2000", "5000", "10 000", "20 000", "50 000"])
    a.xaxis.minorticks_off()
    a.legend(loc="upper left")
    a, q = fig.add_subplot(g[0, 2]), res("rayleigh_benard_turbulent")
    j = ref("johnston2009")
    k = np.array([s == "fixed_temperature marker" for s in j["type"]]) & (j["Ra"] > 1e6) & (j["Ra"] < 1e9)
    a.loglog(j["Ra"][k], j["Nu"][k], **marks(t), label="Johnston and Doering 2009")
    n = np.stack([q["Nu_volume"], q["Nu_bottom"], q["Nu_top"]])
    a.errorbar(q["Ra"], n.mean(0), yerr=[n.mean(0) - n.min(0), n.max(0) - n.mean(0)], fmt="o", ms=7, color=t["series"][0], capsize=4, label="TurboLBM (bar: volume, bottom, top)")
    a.set(xlabel="Ra", ylabel="Nu", title="Turbulent convection, Pr = 1", xlim=(8e5, 1.2e9), ylim=(7, 70))
    a.set_yticks([10, 20, 50], ["10", "20", "50"])
    a.yaxis.minorticks_off()
    a.legend(loc="upper left")
    a, h = fig.add_subplot(g[1, 2]), res("rayleigh_benard_ra1e+08_history")
    for i, (c, name) in enumerate((("Nu_bottom", "bottom plate"), ("Nu_top", "top plate"))):
        a.plot(h["t_free_fall"][10:], h[c][10:], color=t["series"][i], lw=1.3, label=name)
    a.axhline(pick(j, "Nu", type="fixed_temperature interpolated", Ra=1e8), color=t["ink"], ls="--", lw=1.2, label="Johnston and Doering 2009, mean")
    a.set(xlabel="free-fall times", ylabel="Nu", title=r"Heat flux at Ra = $10^8$", xlim=(0, h["t_free_fall"][-1]), ylim=(0, 60))
    a.legend(loc="upper right")
    return fig

def rayleigh_taylor(t):
    fig = plt.figure(figsize=(13.2, 5.6), layout="constrained")
    g = fig.add_gridspec(1, 9, width_ratios=[1] * 7 + [0.2, 4.4])
    z = snap("rayleigh_taylor_gq1000")
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("rt", [t["surface"], "#9dc8f7", "#1b64be", "#08264f"]) if t["name"] == "light" else matplotlib.colors.LinearSegmentedColormap.from_list("rt", ["#0d1117", "#1b4f95", "#6aabf1", "#eef6ff"])
    for k, time in enumerate((0, 1, 1.5, 2, 2.5, 3, 3.5)):
        ax = fig.add_subplot(g[0, k])
        if z is not None:
            i = int(np.argmin(np.abs(z["t"] - time * np.sqrt(2.0))))
            field(ax, z["phi"][i].astype(np.float32), (0, 1, 0, 4), cmap, 0, 1)
            ax.set_title(f"{time:g}", fontsize=10.5, loc="center")
            if k == 3:
                ax.set_xlabel(r"Re = 1000 at the times $t\,\sqrt{A\,g/W}$ above the images")
    ax = fig.add_subplot(g[0, 8])
    r = ref("rt_fronts")
    for k, (case, name) in enumerate((("he256", "Re = 256"), ("he2048", "Re = 2048"), ("gq1000", "Re = 1000"))):
        d = res(f"rayleigh_taylor_{case}")
        for j, c in enumerate(("y_front_at_crest", "y_front_at_trough")):
            ax.plot(d["t_sqrt_At_g_over_W"], d[c] - 2, color=t["series"][k], label=f"TurboLBM, {name}" if j == 0 else None)
        for m, (c, src, paper) in enumerate(RT_SOURCES):
            q = np.array([a == src for a in r["source"]])
            if c == case:
                i = np.where(q)[0][:: 1 if q.sum() < 20 else 2]
                ax.plot(r["t_sqrt_At_g_over_d"][i], r["position"][i], **{**marks(t, {"He": 0, "Gu": 1, "Di": 2}[paper[:2]], 4.4), "mec": t["series"][k]}, label=paper + (f", {name}" if paper[:2] == "He" else ""))
    ax.set(xlabel=r"$t\,\sqrt{A\,g/W}$", ylabel=r"front position $(y - 2W)\,/\,W$", title="Bubble and spike fronts")
    ax.legend(loc="lower left")
    return fig

def dam_break(t):
    fig = plt.figure(figsize=(13.2, 6.2), layout="constrained")
    g = fig.add_gridspec(4, 2, width_ratios=[0.62, 1])
    z = snap("dam_break_n2")
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("w", [t["surface"], t["series"][0]])
    for k, tau in enumerate((0.0, 1.0, 2.0, 3.0)):
        ax = fig.add_subplot(g[k, 0])
        if z is None:
            continue
        i, A = int(np.argmin(np.abs(z["t"] - tau))), float(z["A"])
        f = z["fill"][i].astype(np.float32)
        field(ax, f, (0, f.shape[0] / A, 0, f.shape[1] / A), cmap, 0, 1)
        ax.set(xlim=(0, 7), ylim=(-0.02, 2.05))
        ax.axhline(0, color=t["body"], lw=2)
        ax.set_title(rf"$t\,\sqrt{{g/a}}$ = {z['t'][i]:.1f}", fontsize=10.5)
    a, b = fig.add_subplot(g[:2, 1]), fig.add_subplot(g[2:, 1])
    h = ref("martin1952_height")
    for k, (n2, t0, cols) in enumerate(((1, 0.80, ("T_a2p25in_mean", "T_a4p5in_mean")), (2, 1.19, ("T_a1p125in_mean", "T_a2p25in_mean")))):
        d, r = res(f"dam_break_n{n2}"), ref(f"martin1952_front_n2_{n2}")
        if d is None:
            continue
        T, c = shifted_time(d["Z"], d["T"], 1.44, t0), t["series"][k]
        a.plot(T, d["Z"], color=c, label=f"TurboLBM, height = {'' if n2 == 1 else '2 × '}width")
        for m, q in enumerate(cols):
            a.plot(r[q], r["Z"], **{**marks(t, m, 4.6), "mec": c}, label=f"Martin and Moyce, a = {q[3:-7].replace('p', '.')} in")
        b.plot(d["tau"], d["H"], color=c)
        b.plot(h[f"tau_n2_{n2}_mean"], h["H"], **{**marks(t, 0, 4.6), "mec": c})
    a.set(xlabel=r"$T = n\,t\sqrt{g/a}$", ylabel=r"front $Z = z/a$", title="Front position", xlim=(0, 5.5), ylim=(1, 8.9))
    b.set(xlabel=r"$t\sqrt{g/a}$", ylabel=r"height $H$", title="Column height", xlim=(0, 4.5), ylim=(0, 1.05))
    a.legend(loc="upper left")
    return fig

def cavity3d(t):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), layout="constrained", width_ratios=[1, 1.15, 1.15])
    d, ru, rv = res("cavity3d"), ref("albensoeder2005_u_along_y"), ref("albensoeder2005_v_along_x")
    z = snap("cavity3d_steady")
    if z is not None:
        u = z["u"]
        N = u.shape[0]
        m = u[:, :, N // 2 - 1:N // 2 + 1].mean(2)
        field(axes[0], np.hypot(m[..., 0], m[..., 1]), (-0.5, 0.5, -0.5, 0.5), SPEED.reversed() if t["name"] == "light" else SPEED, 0, 0.6)
        c = (np.arange(N) + 0.5) / N - 0.5
        X, Y = np.meshgrid(c, c)
        axes[0].streamplot(X, Y, m[..., 0].T, m[..., 1].T, color=t["ink"], linewidth=0.55, density=1.5, arrowsize=0.6)
        axes[0].set(xlim=(-0.5, 0.5), ylim=(-0.5, 0.5), title="Mid-plane z = 0: speed")
    axes[1].plot(d["u_x_on_y_line"], d["s"], color=t["series"][0], label="TurboLBM")
    axes[1].plot(rv["v"], -rv["x"], **marks(t), label="Albensoeder and Kuhlmann 2005")
    axes[1].set(xlabel=r"$u\,/\,U$", ylabel=r"$y\,/\,L$", title="Vertical centre line", ylim=(-0.5, 0.5))
    axes[2].plot(d["s"], d["u_y_on_x_line"], color=t["series"][0], label="TurboLBM")
    axes[2].plot(ru["y"], -ru["u"], **marks(t), label="Albensoeder and Kuhlmann 2005")
    axes[2].set(xlabel=r"$x\,/\,L$", ylabel=r"$v\,/\,U$", title="Horizontal centre line", xlim=(-0.5, 0.5))
    axes[1].legend(loc="lower right")
    return fig

def taylor_green3d(t):
    images = [(k, f) for k in (80, 140, 180) for f in [Path(RENDERS or ".") / "taylor_green3d" / f"{k:04d}.png"] if RENDERS and f.exists()]
    fig = plt.figure(figsize=(13.2, 9.0 if images else 4.4), layout="constrained")
    top, low = fig.subfigures(2, 1, height_ratios=[1.08, 1]) if images else (None, fig)
    for ax, (k, f) in zip(top.subplots(1, 3) if images else (), images):
        ax.imshow(picture_on(f, "white"))
        ax.set_axis_off()
        ax.set_title(rf"Q-criterion, 256³, $t\,U\,/\,L$ = {15 * k / 299:.0f}")
    axes = low.subplots(1, 3)
    r = ref("tgv1600_dissipation")
    for k, N in enumerate((128, 256, 384)):
        d = res(f"taylor_green3d_n{N}")
        if d is None:
            continue
        c = t["ramp"][[0, 2, 4][k]]
        axes[0].plot(d["t"], d["E"], color=c, label=f"TurboLBM, {N}³")
        axes[1].plot(d["t"][5:], 1e3 * d["dissipation"][5:], color=c)
        ok = np.isfinite(d["enstrophy"])
        axes[2].plot(d["t"][ok], d["enstrophy"][ok], color=c)
    s = slice(None, None, 50)
    for ax, q, f in zip(axes, ("kinetic_energy", "dissipation_minus_dEdt", "enstrophy"), (1, 1e3, 1)):
        ax.plot(r["t"][s], f * r[q][s], **marks(t, 0, 4.0), label="pseudo-spectral, 512³")
        ax.set(xlabel=r"$t\,U\,/\,L$", xlim=(0, 20))
    axes[0].set(ylabel=r"$E\,/\,U^2$", title="Kinetic energy", ylim=(0, 0.16))
    axes[1].set(ylabel=r"$-dE/dt\;\times 10^3\;(U^3/L)$", title="Dissipation rate")
    axes[2].set(ylabel=r"$\frac{1}{2}\langle\omega^2\rangle\;(U^2/L^2)$", title="Enstrophy")
    axes[0].legend(loc="upper right")
    return fig

def sphere_drag(t):
    wake = Path(RENDERS or ".") / "sphere_drag" / "0240.png"
    wake = wake if RENDERS and wake.exists() else None
    whole = plt.figure(figsize=(13.2, 9.0 if wake else 5.4), layout="constrained")
    top, fig = whole.subfigures(2, 1, height_ratios=[0.62, 1]) if wake else (None, whole)
    if wake:
        ax = top.subplots()
        ax.imshow(picture_on(wake, "white"))
        ax.set_axis_off()
        ax.set_title("Re = 300: Q-criterion, coloured by the streamwise vorticity")
    g, images = fig.add_gridspec(2, 3, height_ratios=[1, 1.25]), []
    for k, Re in enumerate((50, 200, 300)):
        ax, z = fig.add_subplot(g[0, k]), snap(f"sphere_plane_re{Re}")
        if z is None:
            continue
        D, cx, c, u = float(z["D"]), float(z["cx"]), float(z["c"]), z["u"]
        ext = (-cx / D, (u.shape[0] - cx) / D, -c / D, (u.shape[1] - c) / D)
        im = field(ax, np.sqrt((u ** 2).sum(-1)), ext, SPEED.reversed() if t["name"] == "light" else SPEED, 0, 1.15)
        ax.set(xlim=(-1.5, 7.5), ylim=(-1.6, 1.6))
        x, y = (np.arange(u.shape[0]) - cx) / D, (np.arange(u.shape[1]) - c) / D
        ax.contour(x, y, u[..., 0].T, levels=[0], colors=t["series"][1], linewidths=1.4)
        ax.add_patch(plt.Circle((0, 0), 0.5, color=t["body"], lw=0))
        ax.set_title(f"Re = {Re}", fontsize=10.5)
        images.append(ax)
    if images:
        bar(fig, im, images, r"speed $/\,U$", t, shrink=0.8)
    d, r = res("sphere_drag"), ref("johnson1999_sphere")
    points = lambda name: np.array([(a, v) for a, q, v in zip(r["Re"], r["quantity"], r["value"]) if q == name]).T
    for k, (q, yl, ti) in enumerate((("cD", r"$c_D$", "Drag"), ("bubble_length_over_D", r"$L\,/\,D$", "Length of the recirculation"), ("cy", r"$c_L$", "Side force at Re = 300"))):
        ax = fig.add_subplot(g[1, k])
        if k == 2:
            h = res("sphere_re300_history")
            ax.plot(h["t_U_over_D"][5:-5], np.convolve(np.hypot(h["cy"], h["cz"]), np.ones(11) / 11, "valid"), color=t["series"][0], label="TurboLBM, averaged over 1 D/U")
            if r:
                m, w = -pick(r, "value", quantity="CL_mean", Re=300), pick(r, "value", quantity="CL_oscillation_amplitude", Re=300)
                ax.axhspan(m - w, m + w, color=t["soft"], alpha=0.3, lw=0, label="Johnson and Patel 1999, range of the oscillation")
            ax.set(xlabel=r"$t\,U\,/\,D$", ylabel=yl, title=ti, xlim=(25, h["t_U_over_D"][-1]), ylim=(0, 0.14))
        else:
            ax.plot(d["Re"], d[q], "o-", ms=5, color=t["series"][0], label="TurboLBM")
            for name in (("Cd", "Cd_mean") if k == 0 else ("separation_length_xs_over_D",)):
                ax.plot(*points(name), **marks(t, 1), label="Johnson and Patel 1999" if name != "Cd_mean" else None)
            if k == 0:
                x = np.linspace(20, 300, 100)
                ax.plot(x, 24 / x * (1 + 0.15 * x ** 0.687), color=t["soft"], ls="--", lw=1.2, label="Schiller and Naumann 1933")
            ax.set(xlabel="Re", ylabel=yl, title=ti)
        ax.legend(loc="upper right" if k == 0 else "lower right")
    return whole

def channel180(t):
    z = snap("channel180")
    fig = plt.figure(figsize=(13.2, 7.6 if z is not None else 4.2), layout="constrained")
    top, low = fig.subfigures(2, 1, height_ratios=[1, 1.12]) if z is not None else (None, fig)
    if z is not None:
        h, axes = float(z["h"]), top.subplots(1, 2)
        for ax, q, height, title in ((axes[0], "side", 2.0, "Streamwise velocity between the walls"), (axes[1], "wall", np.pi, r"Streamwise velocity in the plane $y^+$ = 15")):
            s = z[q][-1].astype(np.float32)
            im = field(ax, s, (0, s.shape[0] / h, 0, height), SPEED if t["name"] == "dark" else SPEED.reversed(), 0, 21)
            ax.set_title(title)
        bar(top, im, list(axes), r"$u\,/\,u_\tau$", t, shrink=0.8)
    d, r = res("channel180"), ref("channel180_dns")
    a, b, c = low.subplots(1, 3)
    s = np.unique(np.searchsorted(r["yplus"], np.geomspace(0.8, 178, 26)).clip(0, len(r["yplus"]) - 1))
    a.semilogx(d["y_plus"], d["U_plus"], color=t["series"][0], label="TurboLBM")
    a.plot(r["yplus"][s], r["Uplus"][s], **marks(t, 0, 4.4), label="Moser, Kim and Mansour 1999")
    a.set(xlabel=r"$y^+$", ylabel=r"$U^+$", title="Mean velocity", xlim=(0.7, 200), ylim=(0, 21))
    s = slice(2, None, 4)
    for k, (q, n) in enumerate((("u_rms", "u"), ("v_rms", "v"), ("w_rms", "w"))):
        b.plot(d["y_plus"], d[q], color=t["series"][k], label=rf"${n}$")
        b.plot(r["yplus"][s], r[q][s], **{**marks(t, 0, 4.0), "mec": t["series"][k]})
    c.plot(d["y_plus"], -d["uv"], color=t["series"][0])
    c.plot(r["yplus"][s], -r["uv"][s], **marks(t, 0, 4.0))
    b.set(xlabel=r"$y^+$", ylabel="rms velocity (wall units)", title="Velocity fluctuations", xlim=(0, 178), ylim=(0, 3.1))
    c.set(xlabel=r"$y^+$", ylabel=r"$-\overline{uv}^+$", title="Reynolds shear stress", xlim=(0, 178), ylim=(0, 0.85))
    a.legend(loc="upper left")
    b.legend(loc="upper right")
    return fig

def cylinder_refined(t):
    fig = plt.figure(figsize=(13.2, 8.6), layout="constrained")
    top, low = fig.subfigures(2, 1, height_ratios=[1, 0.62])
    z, d = snap("cylinder_refined"), res("cylinder_refined")
    a, b = top.subplots(1, 2, gridspec_kw=dict(width_ratios=[1.62, 1]))
    if z is not None:
        for ax, every, x, y, title in ((a, 10, (-4.5, 17.5), (-6.8, 6.8), "Vorticity and grid, every tenth line drawn"), (b, 1, (-3.6, 0.8), (-2.2, 2.2), "The three levels at the cylinder, every cell drawn")):
            g = Levels(ax, z, diverging(t), -2.2, 2.2, every, t["ink"], alpha=0.28, lw=0.4, frame=1.4)
            g.show(z, -1)
            ax.add_patch(plt.Circle((0, 0), 0.5, color=t["body"], lw=0, zorder=9))
            ax.set(xlim=x, ylim=y, title=title)
        bar(top, g.im[0], [a, b], r"$\omega D\,/\,U$", t, shrink=0.8)
    axes = low.subplots(1, 3)
    grids = (("uniform coarse", "uniform, 10 cells per diameter"), ("uniform fine", "uniform, 40 cells"), ("refined", "refined, 10 to 40 cells"))
    style = (dict(color=t["series"][1], lw=1.6), dict(color=t["ink"], lw=1.2, ls="--", zorder=5), dict(color=t["series"][0], lw=2.6))
    for q, ax, title in (("cL", axes[0], "Lift coefficient"), ("cD", axes[1], "Drag coefficient")):
        for (g, n), s in zip(grids, style):
            h = res(f"cylinder_refined_{g.replace(' ', '_')}_history")
            k = h["t_U_over_D"] < 20
            ax.plot(h["t_U_over_D"][k], h[q][k], label=n, **s)
        ax.set(xlabel=r"$t\,U\,/\,D$", title=title, xlim=(0, 20))
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(lo, hi + 0.42 * (hi - lo))
    axes[0].legend(loc="upper left")
    ax, n = axes[2], [pick(d, "updates_per_coarse_step", grid=g) / 1e6 for g in ("uniform coarse", "refined", "uniform fine")]
    ax.barh(range(3), n, color=[t["series"][1], t["series"][0], t["soft"]], height=0.55)
    ax.invert_yaxis()
    for k, v in enumerate(n):
        ax.text(v + 0.4, k, f"{v:.2g} million" if v < 10 else f"{v:.0f} million", va="center", color=t["ink"])
    ax.set_yticks(range(3), ["uniform\ncoarse", "refined", "uniform\nfine"])
    ax.set(xlim=(0, 25), xticks=(0, 5, 10, 15, 20), xlabel="million", title="Cell updates per time step of the coarse grid")
    ax.grid(axis="y", visible=False)
    return fig

CASES = (cavity2d, step, cylinder_channel, cylinder_free, cylinder_oscillating, dipole_wall, natural_convection, rayleigh_benard, cavity3d, sphere_drag, taylor_green3d, channel180,
         rising_bubble, rayleigh_taylor, dam_break, capillary_wave, cylinder_refined)

def main():
    global FRAMES, RENDERS
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default=str(compare.RESULTS))
    ap.add_argument("--reference", default=str(compare.REFERENCE))
    ap.add_argument("--frames", default=None)
    ap.add_argument("--renders", default=None, help="folder of images from render3d.py on a white background")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "docs" / "images" / "validation"))
    ap.add_argument("--only", default="")
    ap.add_argument("--dpi", type=int, default=130)
    a = ap.parse_args()
    compare.RESULTS, compare.REFERENCE, FRAMES, RENDERS = Path(a.results), Path(a.reference), a.frames, a.renders
    Path(a.out).mkdir(parents=True, exist_ok=True)
    t = use("light", 10.5)
    for case in CASES:
        if a.only and case.__name__ not in a.only.split(","):
            continue
        try:
            fig = case(t)
        except (TypeError, KeyError) as e:
            print(f"{case.__name__}: skipped, data missing ({e})")
            continue
        fig.savefig(Path(a.out) / f"{case.__name__}.png", dpi=a.dpi, bbox_inches="tight", pil_kwargs={"optimize": True})
        plt.close(fig)
        print(case.__name__)

if __name__ == "__main__":
    main()
