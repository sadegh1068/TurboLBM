"""Run a validation case and check the result against the published data and against the stored result of the same run.

python validate.py                   list the cases
python validate.py cavity2d          short run, table, plot, PASS or FAIL
python validate.py all               all short runs, one after the other
python validate.py dam_break --full  the parameters of the validation page, no verdict (up to hours)

The short runs use small grids, so their differences from the reference are larger than those on the validation page. PASS means that no difference
has moved by more than the tolerance of the case from the one stored in short_runs.csv. If a change moves them on purpose, store the new ones with --update.
"""
import argparse
import csv
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np

import compare
from compare import pick, ref, res

HERE = Path(__file__).resolve().parent
STORED = HERE / "short_runs.csv"
COLORS = ("#257de0", "#f47230", "#00a07f", "#b98200", "#d6458a", "#6a4ce2")

def run(ax, x, y, label=None, k=0, points=False):
    ax.plot(x, y, color=COLORS[k], label=label, **(dict(ls="none", marker="o", ms=5.5, zorder=6) if points else dict(lw=2)))

def paper(ax, x, y, label=None, k=None, marker="o", size=4.5):
    """Reference data: open symbols; size 10 for rings around the points of a run."""
    ax.plot(x, y, ls="none", marker=marker, ms=size, mfc="white", mec="#191919" if k is None else COLORS[k], mew=1.1, label=label, zorder=5)

def cavity2d(a, b):
    for k, Re in enumerate(n for n in (100, 400, 1000, 3200, 5000, 7500) if res(f"cavity2d_re{n}")):
        d = res(f"cavity2d_re{Re}")
        run(a, d["s"], d["u_x_on_vertical_centreline"], f"Re = {Re}", k)
        run(b, d["s"], d["u_y_on_horizontal_centreline"], None, k)
        for ax, r, c, misprint in ((a, ref("ghia1982_u"), "y", (3200, 0.4531)), (b, ref("ghia1982_v"), "x", (400, 0.9063))):
            ok = np.array([(Re, round(float(x), 4)) != misprint for x in r[c]])
            paper(ax, r[c][ok], r[f"Re{Re}"][ok], "Ghia et al. 1982" if k == 0 else None, k)
    a.set(title="Horizontal velocity, x = L/2", xlabel="y / L", ylabel="u / U")
    b.set(title="Vertical velocity, y = L/2", xlabel="x / L", ylabel="v / U")

def cavity3d(a, b):
    d, u, v = res("cavity3d"), ref("albensoeder2005_u_along_y"), ref("albensoeder2005_v_along_x")
    run(a, d["s"], d["u_x_on_y_line"], "TurboLBM")
    run(b, d["s"], d["u_y_on_x_line"])
    paper(a, -v["x"], v["v"], "Albensoeder and Kuhlmann 2005")
    paper(b, u["y"], -u["u"])
    a.set(title="Vertical centre line", xlabel="y / L", ylabel="u / U")
    b.set(title="Horizontal centre line", xlabel="x / L", ylabel="v / U")

def step(a, b):
    d, e = res("step_lengths"), ref("erturk2008_bfs")
    k = (np.array(e["expansion_ratio"]) == 2.0) & (e["Re"] <= 800)
    for ax, qs in ((a, ("X1",)), (b, ("X2", "X3"))):
        for i, q in enumerate(qs):
            paper(ax, e["Re"][k], e[q][k], "Erturk 2008" if i == 0 else None, i, "o", 10)
            run(ax, d["Re"], d[q + "_over_h"], {"X1": "TurboLBM", "X2": "TurboLBM, separation", "X3": "TurboLBM, reattachment"}[q], i, True)
    a.set(title="Lower wall: reattachment", xlabel="Re", ylabel="distance from the step / h")
    b.set(title="Upper wall", xlabel="Re", ylabel="distance from the step / h")

def cylinder_channel(a, b):
    h, r = res("cylinder_2d2_history"), ref("schaefer1996_2d")
    s = h["t_U_over_D"] > h["t_U_over_D"][-1] - 12
    for ax, q, name, title in ((a, "cD", "cDmax", "Drag coefficient, case 2D-2"), (b, "cL", "cLmax", "Lift coefficient, case 2D-2")):
        lo, hi = (pick(r, c, case="2D-2", quantity=name, source="SchaeferTurek1996 bounds") for c in ("lower", "upper"))
        ax.axhspan(lo, hi, color="#bbbbbb", lw=0, label="Schaefer and Turek 1996: interval of the maximum")
        y = h[q][s]
        run(ax, h["t_U_over_D"][s], y, "TurboLBM")
        ax.set(title=title, xlabel="t U / D", ylabel=q, ylim=(y.min() - 0.05 * np.ptp(y), max(y.max(), hi) + 0.4 * np.ptp(y)))

def cylinder_free(a, b):
    d, r = res("cylinder_free"), ref("cylinder_free")
    p = np.array([s == "Park1998" for s in r["source"]])
    paper(a, *compare.williamson(r), "Williamson 1989, experiment")
    paper(b, r["Re"][p], r["Cd_mean"][p], "Park et al. 1998", None, "o", 10)
    run(a, d["Re"], d["St"], "TurboLBM", 0, True)
    run(b, d["Re"], d["cD_mean"], "TurboLBM", 0, True)
    a.set(title="Strouhal number", xlabel="Re", ylabel="St")
    b.set(title="Mean drag coefficient", xlabel="Re", ylabel="cD", xlim=(30, 170), ylim=(1.2, 1.7))

def cylinder_oscillating(a, b):
    f, r, p, m = res("cylinder_oscillating_force"), ref("dutsch1998_force"), compare.oscillating_profiles(), ref("dutsch1998_profiles_measured")
    run(a, f["t_over_T"], 2 * f["Fx_over_rho_D_Um2"], "TurboLBM")
    paper(a, r["t_over_T"][::2], r["CF_setC"][::2], "Dütsch et al. 1998, computed")
    for k, ph in enumerate((180, 210, 330)):
        i, j = ((q["phase_deg"] == ph) & (np.abs(q["x_over_D"] + 0.6) < 1e-3) for q in (p, m))
        run(b, p["y_over_D"][i], p["u_over_Um"][i], f"phase {ph}°", k)
        paper(b, m["y_over_D"][j], m["u_over_Umax"][j], "measured" if k == 2 else None, k)
    a.set(title="In-line force over one period", xlabel="t / T", ylabel="2F / (ρ U² D)")
    b.set(title="Velocity at x = -0.6 D", xlabel="y / D", ylabel="u / U")

def sphere_drag(a, b):
    d, r = res("sphere_drag"), ref("johnson1999_sphere")
    for ax, q, names in ((a, "cD", ("Cd", "Cd_mean")), (b, "bubble_length_over_D", ("separation_length_xs_over_D",))):
        paper(ax, *np.array([(x, v) for x, n, v in zip(r["Re"], r["quantity"], r["value"]) if n in names]).T, "Johnson and Patel 1999", None, "o", 10)
        run(ax, d["Re"], d[q], "TurboLBM", 0, True)
    a.set(title="Drag coefficient", xlabel="Re", ylabel="cD")
    b.set(title="Length of the recirculation", xlabel="Re", ylabel="L / D")

def dipole_wall(a, b):
    g = ref("clercx2006_global")
    for k, Re in enumerate(res("dipole_wall")["Re"]):
        h, s = res(f"dipole_wall_re{Re:g}"), g["Re"] == Re
        run(a, h["t"], h["E"], f"TurboLBM, Re = {Re:g}", k)
        run(b, h["t"], h["Omega"], None, k)
        paper(a, g["t"][s], g["E_SM"][s], "Clercx and Bruneau 2006" if k == 0 else None, k)
        paper(b, g["t"][s], g["Omega_SM"][s], None, k)
    a.set(title="Kinetic energy", xlabel="t U / W", ylabel="E")
    b.set(title="Enstrophy", xlabel="t U / W", ylabel="Ω")

def natural_convection(a, b):
    d, r = res("natural_convection"), ref("natconv")
    for ax, qs in ((a, (("Nu_mean", "Nu_half"),)), (b, (("u_max", "u_max"), ("v_max", "v_max")))):
        for k, (q, c) in enumerate(qs):
            for source, name, marker in (("deVahlDavis1983", "de Vahl Davis 1983", "o"), ("LeQuere1991", "Le Quéré 1991", "s")):
                s = np.array([x == source for x in r["source"]])
                paper(ax, r["Ra"][s], r[c][s], name if k == 0 else None, k, marker, 10)
            run(ax, d["Ra"], d[q], "TurboLBM" if ax is a else f"TurboLBM, {q[0]}", k, True)
        ax.set(xscale="log", yscale="log", xlabel="Ra")
    a.set(title="Mean Nusselt number", ylabel="Nu")
    b.set(title="Peak velocities", ylabel="velocity / (α / L)")

def rayleigh_benard(a, b):
    o, d, r = res("rayleigh_benard_onset"), res("rayleigh_benard"), ref("clever1974_nu")
    a.plot(o["Ra"], o["linear_theory"], color="#191919", ls="--", lw=1.2, label="linear theory")
    run(a, o["Ra"], o["growth_rate"], "TurboLBM", 0, True)
    paper(b, r["Ra"], r["a3.117_Pr0.71"], "Clever and Busse 1974", None, "o", 10)
    run(b, d["Ra"], d["Nu"], "TurboLBM", 0, True)
    a.set(title="Growth rate of a small roll", xlabel="Ra", ylabel="σ H² / α")
    b.set(title="Nusselt number of steady rolls", xlabel="Ra", ylabel="Nu", xscale="log")

def taylor_green3d(a, b):
    r, s = ref("tgv1600_dissipation"), slice(None, None, 50)
    for k, n in enumerate(n for n in (128, 256, 384) if res(f"taylor_green3d_n{n}")):
        d = res(f"taylor_green3d_n{n}")
        ok = np.isfinite(d["enstrophy"])
        run(a, d["t"][5:], 1e3 * d["dissipation"][5:], f"TurboLBM, {n}³", k)
        run(b, d["t"][ok], d["enstrophy"][ok], None, k)
    paper(a, r["t"][s], 1e3 * r["dissipation_minus_dEdt"][s], "pseudo-spectral, 512³")
    paper(b, r["t"][s], r["enstrophy"][s])
    a.set(title="Dissipation rate", xlabel="t U / L", ylabel="-dE/dt × 10³")
    b.set(title="Enstrophy", xlabel="t U / L", ylabel="enstrophy")

def channel180(a, b):
    d, r = res("channel180"), ref("channel180_dns")
    s = np.unique(np.searchsorted(r["yplus"], np.geomspace(0.8, 178, 26)).clip(0, len(r["yplus"]) - 1))
    run(a, d["y_plus"], d["U_plus"], "TurboLBM")
    paper(a, r["yplus"][s], r["Uplus"][s], "Moser et al. 1999")
    for k, q in enumerate(("u_rms", "v_rms", "w_rms")):
        run(b, d["y_plus"], d[q], q[0], k)
        paper(b, r["yplus"][2::4], r[q][2::4], None, k)
    a.set(title="Mean velocity", xlabel="y+", ylabel="U+", xscale="log")
    b.set(title="Velocity fluctuations (rms)", xlabel="y+", ylabel="wall units")

def rising_bubble(a, b):
    n = int(max(res("rising_bubble")["N"]))
    for k, case in enumerate((1, 2)):
        d = res(f"rising_bubble_case{case}_n{n}")
        run(a, d["t"], d["v_c"], f"TurboLBM, case {case}", k)
        run(b, d["t"], d["circularity"], None, k)
        for m in range(3):
            h = ref(f"hysing2009_case{case}_group{m + 1}")
            for ax, q in ((a, "Vc"), (b, "circularity")):
                ax.plot(h["t"], h[q], color="#191919", lw=1, ls=("-", "--", ":")[m], label=("TP2D", "FreeLIFE", "MooNMD")[m] + " (Hysing et al. 2009)" if ax is a and k == 0 else None, zorder=5)
    a.set(title="Rise velocity", xlabel="time", ylabel="velocity", ylim=(0, 0.27))
    b.set(title="Circularity", xlabel="time", ylabel="circularity")

def rayleigh_taylor(a, b):
    r = ref("rt_fronts")
    for ax, case, title in ((a, "he256", "Fronts, Re = 256"), (b, "gq1000", "Fronts, Re = 1000")):
        d = res(f"rayleigh_taylor_{case}")
        for k, (c, name) in enumerate((("y_front_at_crest", "bubble"), ("y_front_at_trough", "spike"))):
            run(ax, d["t_sqrt_At_g_over_W"], d[c] - 2, f"TurboLBM, {name}", k)
        for m, (_, source, name) in enumerate(s for s in compare.RT_SOURCES if s[0] == case):
            s = np.array([x == source for x in r["source"]])
            paper(ax, r["t_sqrt_At_g_over_d"][s], r["position"][s], name, None, "sD"[m])
        ax.set(title=title, xlabel="t (A g / W)^½", ylabel="position / W")

def capillary_wave(a, b):
    n = int(max(res("capillary_wave")["N"]))
    for ax, ratio in ((a, 1), (b, 1000)):
        d = res(f"capillary_wave_ratio{ratio}_n{n}")
        run(ax, d["omega0_t"], d["a_over_a0"], f"TurboLBM, {n} cells")
        paper(ax, d["omega0_t"][::12], d["exact"][::12], "exact, Prosperetti 1981")
        ax.set(title=f"Amplitude, density ratio {ratio}", xlabel="ω₀ t", ylabel="a / a₀")

def dam_break(a, b):
    h = ref("martin1952_height")
    for k, (n2, t0, cols) in enumerate(compare.DAM):
        d, r = res(f"dam_break_n{n2}"), ref(f"martin1952_front_n2_{n2}")
        run(a, compare.shifted_time(d["Z"], d["T"], 1.44, t0), d["Z"], f"TurboLBM, height = {'' if n2 == 1 else '2 × '}width", k)
        run(b, d["tau"], d["H"], None, k)
        for m, q in enumerate(cols):
            paper(a, r[q], r["Z"], "Martin and Moyce 1952" if k + m == 0 else None, k, "os"[m])
        paper(b, h[f"tau_n2_{n2}_mean"], h["H"], None, k)
    a.set(title="Front position", xlabel="T = n t (g / a)^½", ylabel="Z", xlim=(0, 5.5), ylim=(1, 9))
    b.set(title="Column height", xlabel="t (g / a)^½", ylabel="H", xlim=(0, 4.5))

def cylinder_refined(a, b):
    r = ref("cylinder_free")
    for ax, q, c, title in ((a, "cL", "Cl_rms_derived", "Lift coefficient"), (b, "cD", "Cd_mean", "Drag coefficient")):
        for k, grid in ((1, "uniform coarse"), (0, "refined")):
            h = res(f"cylinder_refined_{grid.replace(' ', '_')}_history")
            s = h["t_U_over_D"] < 24
            run(ax, h["t_U_over_D"][s], h[q][s], {"refined": "TurboLBM, refined grid", "uniform coarse": "TurboLBM, coarse grid without refinement"}[grid], k)
        v = pick(r, c, source="Park1998", Re=100.0)
        for s in ((-1, 1) if q == "cL" else (1,)):
            ax.axhline(s * v * (2 ** 0.5 if q == "cL" else 1), color="#191919", ls="--", lw=1.2, label="Park et al. 1998" + (", amplitude" if q == "cL" else ", mean") if s == 1 else None)
        ax.set(title=title, xlabel="t U / D", ylabel=q, ylim=(-0.36, 0.62) if q == "cL" else (1.29, 1.45))

# case: (plot, parameters of the short run, tolerance in percentage points, seconds on an RTX 5050)
CASES = {
    "cavity2d": (cavity2d, "--re 100,1000", 0.1, 37),
    "cavity3d": (cavity3d, "--n 96", 0.1, 54),
    "step": (step, "--re 200,400", 0.2, 180),
    "cylinder_channel": (cylinder_channel, "--d 20,40", 0.2, 80),
    "cylinder_free": (cylinder_free, "--re 100 --d 20", 0.2, 55),
    "cylinder_oscillating": (cylinder_oscillating, "--d 40", 0.2, 128),
    "sphere_drag": (sphere_drag, "--re 100 --d 16", 0.2, 68),
    "dipole_wall": (dipole_wall, "--re 1250 --n 1024", 0.2, 121),
    "natural_convection": (natural_convection, "--ra 1e4,1e5,1e6", 0.2, 57),
    "rayleigh_benard": (rayleigh_benard, "--ra-onset 1600,1700,1800 --ra 5000,10000 --ra-turb=", 0.1, 121),
    "taylor_green3d": (taylor_green3d, "--n 128", 0.1, 33),
    "channel180": (channel180, "--h 32 --time 20", 8, 174),
    "rising_bubble": (rising_bubble, "--n 256", 0.1, 27),
    "rayleigh_taylor": (rayleigh_taylor, "--n 256 --cases he256,gq1000", 0.1, 20),
    "capillary_wave": (capillary_wave, "--n 256", 0.1, 37),
    "dam_break": (dam_break, "", 1.5, 36),
    "cylinder_refined": (cylinder_refined, "--grids", 0.2, 88),
}
EXTRA = {"cylinder_refined": ["uniform coarse,refined"]}
# settings of the validation page where they differ from the defaults of the script, one entry per run
FULL = {
    "cylinder_free": ["--re 20,40,60,80,100,140,180"],
    "sphere_drag": ["--re 20,50,100,150,200 --d 24", "--re 300 --time-unsteady 150"],
    "taylor_green3d": ["--n 128,256", "--n 384 --storage f16s_sr"],
    "channel180": ["--storage f16s_sr --time 22"],
}
LOOSE = {"n^2 = 1: column height H where it differs most": 10, "n^2 = 2: column height H where it differs most": 10}  # the largest of a few points: rounding alone moves it by 6

def stored(path, case):
    """Differences in percent of one case, given by its script or its title: {(quantity, source): value}."""
    if not Path(path).exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {(r["quantity"], r["source"]): float(r["difference_percent"]) for r in csv.DictReader(f) if case in (r.get("script"), r.get("case"))}

def store(path, case, rows):
    old = [r for name in CASES if name != case for r in ([name, q, s, e] for (q, s), e in stored(path, name).items())]
    new = old + [[case, r[1], r[5], r[4]] for r in rows]
    order = list(CASES)
    with open(path, "w", newline="\n", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["script", "quantity", "source", "difference_percent"])
        w.writerows([a, b, c, f"{e:.4f}"] for a, b, c, e in sorted(new, key=lambda r: order.index(r[0])))

def plot(case, rows, before, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return print("no plot: matplotlib is not installed")
    matplotlib.rcParams.update({"font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e4e4",
                                "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8.5})
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, min(8.0, max(4.2, 0.36 * len(rows) + 1.3))), layout="constrained", width_ratios=[1, 1, 0.95])
    CASES[case][0](a, b)
    for ax in (a, b):
        if ax.get_legend_handles_labels()[1]:
            ax.legend(loc="best")
    y, names = np.arange(len(rows)), [r[1] for r in rows]
    old = [before.get((r[1], r[5]), np.nan) for r in rows]
    c.axvline(0, color="#191919", lw=1)
    if np.isfinite(old).any():
        c.plot(old, y, ls="none", marker="o", ms=11, mfc="none", mec="#666666", mew=1.2, label="stored run")
    c.plot([r[4] for r in rows], y, ls="none", marker="o", ms=5.5, color=COLORS[0], label="this run")
    c.set_yticks(y, [textwrap.fill(n + (f" ({r[5].split(' (')[0]})" if names.count(n) > 1 else ""), 40) for n, r in zip(names, rows)], fontsize=8.5)
    c.set(title="Difference (%)", xlabel="difference from the reference (%)", ylim=(len(rows) - 0.4, -0.6))
    c.margins(x=0.12)
    c.legend(loc="lower right", bbox_to_anchor=(1.0, 0.985), ncol=2, borderaxespad=0.2, handletextpad=0.2, columnspacing=1.0)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"plot: {path}")

def run_script(case, parameters, a, out):
    """Run the script of a case; rows for a file that an earlier run of the same case has written are added to it. Returns the exit code."""
    print(f"\n== {case} {' '.join(parameters)}", flush=True)
    old = {f: f.read_text().splitlines(keepends=True) for f in out.glob("*.csv")}
    code = subprocess.run([sys.executable, str(HERE / f"{case}.py"), *parameters, "--device", a.device, *(["--build-dir", a.build_dir] if a.build_dir else []), "--out", str(out)]).returncode
    for f, lines in old.items():
        new = f.read_text().splitlines(keepends=True)
        if new != lines:
            with open(f, "w", newline="\n") as g:
                g.writelines(lines + [x for x in new if x not in lines[:2]])
    return code

def check(case, a):
    """Run one case and print its table; True, False, or None without a verdict."""
    _, short, tolerance, _ = CASES[case]
    out = Path(a.out) / case / ("full" if a.full else "short")
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.csv"):
        f.unlink()
    runs = [p.split() for p in FULL.get(case, [""])] if a.full else [short.split() + EXTRA.get(case, [])]
    t0 = time.perf_counter()
    if any(run_script(case, p, a, out) for p in runs):
        print(f"{case}: FAIL, the run stopped with an error")
        return False
    seconds, compare.RESULTS, t = time.perf_counter() - t0, out, compare.Table()
    getattr(compare, case)(t)
    before = stored(HERE / "results" / "summary.csv", t.rows[0][0]) if a.full else stored(a.stored, case)
    print(f"\n{'quantity':64s} {'TurboLBM':>11s} {'reference':>11s} {'difference':>11s} {'stored':>10s}")
    bad = [q for q, s in before if (q, s) not in {(r[1], r[5]) for r in t.rows}] if not a.full else []
    for r in t.rows:
        e0 = before.get((r[1], r[5]), np.nan)
        moved = bool(before) and not a.full and not abs(r[4] - e0) <= LOOSE.get(r[1], tolerance)
        bad += [r[1]] * moved
        reference = f"{r[3]:11.5g}" if np.isfinite(r[3]) else f"{'':11s}"
        print(f"{r[1]:64s} {r[2]:11.5g} {reference} {r[4]:+9.2f} % {f'{e0:+8.2f} %' if np.isfinite(e0) else '':>10s}{'  <-- moved' if moved else ''}")
    plot(case, t.rows, before, out.parent / f"{case}{'_full' if a.full else ''}.png")
    if a.update and not a.full:
        store(a.stored, case, t.rows)
        print(f"{case}: stored in {a.stored} ({seconds:.0f} s)")
        return None
    if a.full or not before:
        print(f"{case}: no verdict, {'full run' if a.full else 'no stored run'} ({seconds:.0f} s)")
        return None
    print(f"{case}: {'FAIL, moved or missing: ' + '; '.join(bad) if bad else 'PASS'} (tolerance {tolerance:g} percentage points, {seconds:.0f} s)", flush=True)
    return not bad

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", nargs="*", help='names of the cases, or "all"')
    ap.add_argument("--full", action="store_true", help="parameters of the validation page (grid, storage, run time) instead of the short run; up to hours, no verdict")
    ap.add_argument("--update", action="store_true", help="store the differences of these short runs as the new expected ones")
    ap.add_argument("--device", default="gpu", help='OpenCL device selector: "gpu" (default), "cpu" or "<platform>:<device>"')
    ap.add_argument("--build-dir", default=None, help="build tree holding python/turbolbm (default: the first preset build found)")
    ap.add_argument("--out", default=str(HERE.parents[1] / "build" / "validation"), help="folder of the CSV files and plots")
    ap.add_argument("--stored", default=str(STORED), help=argparse.SUPPRESS)
    a = ap.parse_args()
    if not a.cases:
        print(__doc__)
        for name, (_, _, tolerance, seconds) in CASES.items():
            print(f"  {name:22s} short run {seconds:4d} s, tolerance {tolerance:g} percentage points")
        return 0
    names = list(CASES) if a.cases == ["all"] else a.cases
    if unknown := [n for n in names if n not in CASES]:
        ap.error(f"unknown case: {', '.join(unknown)}; known: {', '.join(CASES)}")
    verdict = {n: check(n, a) for n in names}
    if len(names) > 1:
        print("\n" + "\n".join(f"{n:22s} {({True: 'PASS', False: 'FAIL', None: 'no verdict'})[v]}" for n, v in verdict.items()))
    return int(any(v is False for v in verdict.values()))

if __name__ == "__main__":
    sys.exit(main())
