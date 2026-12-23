"""Compare the results of the validation cases with the published reference data and write results/summary.csv.

Each row: case, quantity, TurboLBM value, reference value, difference in percent of the reference (or of the stated scale), source.
"""
import argparse
import csv
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS, REFERENCE = HERE / "results", HERE / "reference"

def table(path):
    """Columns of a CSV file with # comment lines: numbers as float arrays (blank = nan), text as lists; None if the file is missing."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        rows = list(csv.reader(line for line in f if not line.startswith("#")))
    out = {}
    for i, name in enumerate(rows[0]):
        col = [r[i] if i < len(r) else "" for r in rows[1:]]
        try:
            out[name] = np.array([float(v) if v.strip() else np.nan for v in col])
        except ValueError:
            out[name] = col
    return out

def res(name):
    return table(RESULTS / (name + ".csv"))

def ref(name):
    return table(REFERENCE / (name + ".csv"))

def pick(table, column, **where):
    """Value of a column in the row where the other columns have the given values."""
    n = len(next(iter(table.values())))
    k = [i for i in range(n) if all(table[c][i] == v if isinstance(v, str) else abs(table[c][i] - v) < 1e-6 * max(1.0, abs(v)) for c, v in where.items())]
    return table[column][k[0]] if k else np.nan

def rms(t, v, tr, vr):
    """Root mean square of v - vr at the reference points inside the range of t."""
    ok = np.isfinite(tr) & np.isfinite(vr) & (tr >= np.min(t)) & (tr <= np.max(t))
    return float(np.sqrt(np.mean((np.interp(tr[ok], t, v) - vr[ok]) ** 2)))

def shifted_time(Z, T, z0, t0):
    """Time scale of Martin and Moyce: shifted so that the front passes z0 at t0."""
    return T - np.interp(z0, Z, T) + t0

class Table:
    def __init__(self):
        self.rows = []

    def add(self, case, quantity, value, reference, source, scale=None):
        if np.isfinite(value) and np.isfinite(reference):
            self.rows.append([case, quantity, value, reference, 100 * (value - reference) / (scale or reference), source])

    def rms(self, case, quantity, error, scale, source):
        """An rms difference, given as a percentage of a scale; there is no reference value."""
        self.rows.append([case, quantity, error, np.nan, 100 * error / scale, source])

def cavity2d(t):
    for Re in (100, 400, 1000, 3200, 5000, 7500):
        d = res(f"cavity2d_re{Re}")
        if d is None:
            continue
        s, u, v = d["s"], d["u_x_on_vertical_centreline"], d["u_y_on_horizontal_centreline"]
        gu, gv = ref("ghia1982_u"), ref("ghia1982_v")
        for q, vals, g, c, bad in (("u(y)", u, gu, "y", {(3200, 0.4531), (5000, 0.5)}), ("v(x)", v, gv, "x", {(400, 0.9063)})):
            ok = np.array([0 < y < 1 and (Re, round(float(y), 4)) not in bad for y in g[c]])
            t.rms("Lid-driven cavity 2D", f"Re {Re}: rms of {q}", rms(s, vals, g[c][ok], g[f"Re{Re}"][ok]), 1.0, "Ghia et al. 1982")
        e = ref("erturk2005_u"), ref("erturk2005_v")
        if f"Re{Re}" in e[0]:
            for q, vals, g, c in (("u(y)", u, e[0], "y"), ("v(x)", v, e[1], "x")):
                t.rms("Lid-driven cavity 2D", f"Re {Re}: rms of {q}", rms(s, vals, g[c], g[f"Re{Re}"]), 1.0, "Erturk et al. 2005")
        b = ref("botella1998_extrema")
        if Re == 1000:
            for q, val in (("u_min_on_x_0.5", u.min()), ("v_max_on_y_0.5", v.max()), ("v_min_on_y_0.5", v.min())):
                t.add("Lid-driven cavity 2D", f"Re 1000: {q}", val, pick(b, "value", quantity=q), "Botella and Peyret 1998")

def cavity3d_rms():
    """rms differences of the two centre-line profiles, in lid velocities; the paper moves the wall x = -0.5 along y."""
    d, ru, rv = res("cavity3d"), ref("albensoeder2005_u_along_y"), ref("albensoeder2005_v_along_x")
    lines = {"u on the vertical centre line": (-rv["x"], rv["v"], "u_x_on_y_line"), "v on the horizontal centre line": (ru["y"], -ru["u"], "u_y_on_x_line")}
    return {n: float(np.sqrt(np.mean((np.interp(x, d["s"], d[q]) - y)[np.abs(x) < 0.499] ** 2))) for n, (x, y, q) in lines.items()}

def cavity3d(t):
    d, r = res("cavity3d"), ref("albensoeder2005_extrema")
    if d is None:
        return
    for q, val, name, sign in (("u_min", d["u_x_on_y_line"].min(), "min_v_on_x_axis", 1), ("v_max", d["u_y_on_x_line"].max(), "min_u_on_y_axis", -1), ("v_min", d["u_y_on_x_line"].min(), "max_u_on_y_axis", -1)):
        t.add("Lid-driven cavity 3D", f"Re 1000: {q}", val, sign * pick(r, "value_over_V", quantity=name), "Albensoeder and Kuhlmann 2005")
    for q, e in cavity3d_rms().items():
        t.rms("Lid-driven cavity 3D", f"Re 1000: rms of {q}", e, 1.0, "Albensoeder and Kuhlmann 2005")

def step(t):
    d, r = res("step_lengths"), ref("erturk2008_bfs")
    if d is None:
        return
    for i, Re in enumerate(d["Re"]):
        for q in ("X1", "X2", "X3"):
            t.add("Backward-facing step", f"Re {Re:g}: {q}/h", d[q + "_over_h"][i], pick(r, q, expansion_ratio=2.0, Re=Re), "Erturk 2008")

def cylinder_channel(t):
    d, r = res("cylinder_channel"), ref("schaefer1996_2d")
    if d is None:
        return
    D = max(d["D_cells"])
    get = lambda case, q: pick(d, "value", case=case, quantity=q, D_cells=D)
    for q, name, f in (("cD", "cD", 1), ("cL", "cL", 1), ("dP", "dP", 1 / 0.04)):
        t.add("Cylinder in a channel", f"2D-1: {q}", get("2D-1", q), f * pick(r, "value", case="2D-1", quantity=name, source="Nabh1998"), "Schaefer and Turek 1996; Nabh 1998")
    for q, name in (("cD_max", "cDmax"), ("cL_max", "cLmax"), ("St", "St"), ("dP", "dP")):
        lo, hi = (pick(r, c, case="2D-2", quantity=name, source="SchaeferTurek1996 bounds") for c in ("lower", "upper"))
        t.add("Cylinder in a channel", f"2D-2: {q}", get("2D-2", q), 0.5 * (lo + hi), f"Schaefer and Turek 1996 (interval {lo:g} to {hi:g})")

def williamson(r):
    """Reynolds and Strouhal numbers of Williamson's table of measurements."""
    w = np.array([s.startswith("Williamson") and "table" in k for s, k in zip(r["source"], r["type"])])
    return r["Re"][w], r["St"][w]

def cylinder_free(t):
    d, r = res("cylinder_free"), ref("cylinder_free")
    if d is None:
        return
    w = williamson(r)
    p = np.array([s == "Park1998" for s in r["source"]])
    for i, Re in enumerate(d["Re"]):
        k = np.where(p & (np.abs(r["Re"] - Re) < 0.1))[0]
        if len(k):
            t.add("Free cylinder", f"Re {Re:g}: cD", d["cD_mean"][i], r["Cd_mean"][k[0]], "Park et al. 1998")
            t.add("Free cylinder", f"Re {Re:g}: cL rms", d["cL_rms"][i], r["Cl_rms_derived"][k[0]], "Park et al. 1998")
        if np.isfinite(d["St"][i]):
            t.add("Free cylinder", f"Re {Re:g}: St", d["St"][i], float(np.interp(Re, *w)), "Williamson 1989 (experiment)")

def cylinder_refined(t):
    d, r = res("cylinder_refined"), ref("cylinder_free")
    if d is None:
        return
    p = {q: pick(r, c, source="Park1998", Re=100.0) for q, c in (("cD_mean", "Cd_mean"), ("cL_rms", "Cl_rms_derived"))}
    p["St"] = float(np.interp(100.0, *williamson(r)))
    for q, n in (("cD_mean", "cD"), ("cL_rms", "cL rms"), ("St", "St")):
        v = pick(d, q, grid="refined")
        t.add("Grid refinement", f"refined grid: {n}", v, p[q], "Williamson 1989 (experiment)" if q == "St" else "Park et al. 1998")
        t.add("Grid refinement", f"refined against uniform fine: {n}", v, pick(d, q, grid="uniform fine"), "uniform fine grid")
        t.add("Grid refinement", f"uniform coarse against uniform fine: {n}", pick(d, q, grid="uniform coarse"), pick(d, q, grid="uniform fine"), "uniform fine grid")

def oscillating_profiles():
    """Velocity profiles of the oscillating cylinder without the cells inside the body."""
    p = res("cylinder_oscillating_profiles")
    if p is None:
        return None
    ph, r = np.radians(p["phase_deg"]), 0.5 + 1.0 / pick(res("cylinder_oscillating"), "value", quantity="D_cells")
    inside = (p["x_over_D"] + 5.0 / (2 * np.pi) * np.sin(ph)) ** 2 + p["y_over_D"] ** 2 < r * r
    return {**p, "u_over_Um": np.where(inside, np.nan, p["u_over_Um"]), "v_over_Um": np.where(inside, np.nan, p["v_over_Um"])}

def oscillating_rms(c="u"):
    """rms difference of the 12 velocity profiles from the measured ones, for this solver and for the computation in the paper (in units of U_m)."""
    m, out = ref("dutsch1998_profiles_measured"), []
    for p, name in ((oscillating_profiles(), f"{c}_over_Um"), (ref("dutsch1998_profiles_computed"), f"{c}_over_Umax")):
        e = []
        for ph in (180, 210, 330):
            for x in (-0.6, 0.0, 0.6, 1.2):
                a, b = ((q["phase_deg"] == ph) & (np.abs(q["x_over_D"] - x) < 1e-3) for q in (p, m))
                k = np.argsort(p["y_over_D"][a])
                e.append(np.interp(m["y_over_D"][b], p["y_over_D"][a][k], p[name][a][k], left=np.nan, right=np.nan) - m[f"{c}_over_Umax"][b])
        out.append(float(np.sqrt(np.nanmean(np.concatenate(e) ** 2))))
    return out

def cylinder_oscillating(t):
    d, r = res("cylinder_oscillating"), ref("dutsch1998_coeffs")
    if d is None:
        return
    t.add("Oscillating cylinder", "drag coefficient cd", pick(d, "value", quantity="cd"), pick(r, "cd", set="C"), "Duetsch et al. 1998")
    t.add("Oscillating cylinder", "added-mass coefficient ci", pick(d, "value", quantity="cm"), pick(r, "ci", set="C"), "Duetsch et al. 1998")
    for c in ("u", "v"):
        for e, name in zip(oscillating_rms(c), ("", ", computation of the paper")):
            t.rms("Oscillating cylinder", f"rms of {c} in 12 profiles{name}", e, 1.0, "Duetsch et al. 1998 (experiment)")

def dipole_wall(t):
    d, r, g = res("dipole_wall"), ref("clercx2006_maxima"), ref("clercx2006_global")
    if d is None:
        return
    for i, Re in enumerate(d["Re"]):
        for q, name in (("Omega1", "Omega1"), ("t1", "t1_Omega"), ("Omega2", "Omega2"), ("t2", "t2_Omega")):
            t.add("Dipole-wall collision", f"Re {Re:g}: {q}", d[q][i], pick(r, name, Re=Re, method="SM"), "Clercx and Bruneau 2006")
        h = res(f"dipole_wall_re{Re:g}")
        decay = -0.5 * Re * np.gradient(h["E"], h["t"], edge_order=2)
        t.add("Dipole-wall collision", f"Re {Re:g}: Omega1 from the energy decay, -Re/2 dE/dt", decay[(h["t"] > 0.25) & (h["t"] < 0.45)].max(), pick(r, "Omega1", Re=Re, method="SM"), "Clercx and Bruneau 2006")
        t.add("Dipole-wall collision", f"Re {Re:g}: E(0.5)", float(np.interp(0.5, h["t"], h["E"])), pick(g, "E_SM", Re=Re, t=0.5), "Clercx and Bruneau 2006")
        s = g["Re"] == Re
        e = np.interp(g["t"][s], h["t"], h["E"])
        k = int(np.argmax(np.abs(e / g["E_SM"][s] - 1)))
        t.add("Dipole-wall collision", f"Re {Re:g}: E where it differs most", e[k], g["E_SM"][s][k], "Clercx and Bruneau 2006")

def natural_convection(t):
    d, r = res("natural_convection"), ref("natconv")
    if d is None:
        return
    for i, Ra in enumerate(d["Ra"]):
        src = "LeQuere1991" if Ra > 5e5 else "deVahlDavis1983"
        name = "Le Quere 1991" if Ra > 5e5 else "de Vahl Davis 1983"
        for q, c in (("Nu_mean", "Nu_half"), ("u_max", "u_max"), ("v_max", "v_max")):
            t.add("Natural convection", f"Ra {Ra:.0e}: {q}", d[q][i], pick(r, c, source=src, Ra=Ra), name)

def rayleigh_benard(t):
    d, r = res("rayleigh_benard"), ref("clever1974_nu")
    if d is not None:
        c, o = res("rayleigh_benard_critical"), res("rayleigh_benard_onset")
        if c:
            t.add("Rayleigh-Benard", "critical Rayleigh number", float(c["value"][0]), 1707.762, "linear theory (Chandrasekhar 1961)")
            for Ra in (1500, 1600, 1800, 1900, 2000):
                t.add("Rayleigh-Benard", f"Ra {Ra}: growth rate", pick(o, "growth_rate", Ra=Ra), pick(o, "linear_theory", Ra=Ra), "linear theory, eigenvalue solver in rayleigh_benard.py")
        for i, Ra in enumerate(d["Ra"]):
            t.add("Rayleigh-Benard", f"Ra {Ra:g}: Nu", d["Nu"][i], pick(r, "a3.117_Pr0.71", Ra=Ra), "Clever and Busse 1974")
    d = res("rayleigh_benard_turbulent")
    if d is not None:
        for i, Ra in enumerate(d["Ra"]):
            t.add("Rayleigh-Benard", f"Ra {Ra:.0e}: Nu (turbulent)", (d["Nu_volume"][i] + d["Nu_bottom"][i] + d["Nu_top"][i]) / 3, pick(ref("johnston2009"), "Nu", type="fixed_temperature interpolated", Ra=Ra), "Johnston and Doering 2009 (digitised, interpolated)")

def taylor_green3d(t):
    r = ref("tgv1600_dissipation")
    for N in (128, 256, 384, 512):
        d = res(f"taylor_green3d_n{N}")
        if d is None:
            continue
        k, m = int(np.argmax(d["dissipation"])), int(np.argmax(r["dissipation_minus_dEdt"]))
        t.add("Taylor-Green vortex 3D", f"{N}^3: peak dissipation", d["dissipation"][k], r["dissipation_minus_dEdt"][m], "pseudo-spectral 512^3 (HiOCFD workshop C3.5)")
        t.add("Taylor-Green vortex 3D", f"{N}^3: time of the peak", d["t"][k], r["t"][m], "pseudo-spectral 512^3 (HiOCFD workshop C3.5)")
        ok = np.isfinite(d["enstrophy"])
        t.add("Taylor-Green vortex 3D", f"{N}^3: peak enstrophy", float(d["enstrophy"][ok].max()), float(r["enstrophy"].max()), "pseudo-spectral 512^3 (HiOCFD workshop C3.5)")
        t.rms("Taylor-Green vortex 3D", f"{N}^3: rms of the dissipation rate", rms(d["t"], d["dissipation"], r["t"], r["dissipation_minus_dEdt"]), r["dissipation_minus_dEdt"][m], "pseudo-spectral 512^3 (HiOCFD workshop C3.5)")

def sphere_drag(t):
    d, r = res("sphere_drag"), ref("johnson1999_sphere")
    if d is None:
        return
    for i, Re in enumerate(d["Re"]):
        for q, name in (("cD", "Cd" if Re < 300 else "Cd_mean"), ("bubble_length_over_D", "separation_length_xs_over_D"), ("St", "Strouhal")):
            if name != "separation_length_xs_over_D" or Re > 20:
                t.add("Sphere", f"Re {Re:g}: {q}", d[q][i], pick(r, "value", quantity=name, Re=Re), "Johnson and Patel 1999")
        if Re == 300:
            t.add("Sphere", "Re 300: mean_lift", d["mean_lift"][i], -pick(r, "value", quantity="CL_mean", Re=Re), "Johnson and Patel 1999")

def channel180(t):
    d, r = res("channel180"), ref("channel180_dns")
    if d is None:
        return
    y, yr = d["y_plus"], r["yplus"]
    t.add("Turbulent channel", "centre-line velocity U+", d["U_plus"][-1], r["Uplus"][-1], "Moser et al. 1999")
    for q, c in (("u_rms", "u_rms"), ("v_rms", "v_rms"), ("w_rms", "w_rms")):
        t.add("Turbulent channel", f"peak {q}+", d[q].max(), r[c].max(), "Moser et al. 1999")
    t.add("Turbulent channel", "peak -uv+", -d["uv"].min(), -r["uv"].min(), "Moser et al. 1999")
    t.rms("Turbulent channel", "rms of U+(y+)", rms(y, d["U_plus"], yr, r["Uplus"]), r["Uplus"][-1], "Moser et al. 1999")

def rising_bubble(t):
    d, r = res("rising_bubble"), ref("hysing2009_benchmark_quantities")
    if d is None:
        return
    for case in (1, 2):
        N = max(n for c, n in zip(d["case"], d["N"]) if c == case)
        for q, name in (("v_max", "Vc_max" if case == 1 else "Vc_max1"), ("y_c_at_3", "yc_t3"), ("min_circularity", "circularity_min")):
            g = [pick(r, c, case=case, quantity=name) for c in ("group1_TP2D", "group2_FreeLIFE", "group3_MooNMD")]
            t.add("Rising bubble", f"case {case}: {q}", pick(d, q, case=case, N=N), float(np.mean(g)), f"Hysing et al. 2009 (codes: {min(g):g} to {max(g):g})")

DAM = ((1, 0.80, ("T_a2p25in_mean", "T_a4p5in_mean")), (2, 1.19, ("T_a1p125in_mean", "T_a2p25in_mean")))

def dam_arrival(n2, t0, column):
    """Relative differences of the arrival times of the front from one measured series."""
    d, r = res(f"dam_break_n{n2}"), ref(f"martin1952_front_n2_{n2}")
    ok = np.isfinite(r[column]) & (r["Z"] > 1.44) & (r["Z"] <= d["Z"].max())
    return np.interp(r["Z"][ok], np.maximum.accumulate(d["Z"]), shifted_time(d["Z"], d["T"], 1.44, t0)) / r[column][ok] - 1

def dam_height(n2):
    """Measured column heights, computed heights at the same times."""
    d, r = res(f"dam_break_n{n2}"), ref("martin1952_height")
    x = r[f"tau_n2_{n2}_mean"]
    ok = np.isfinite(x) & (x > 0) & (x <= d["tau"].max())
    return r["H"][ok], np.interp(x[ok], d["tau"], d["H"])

def dam_deviation():
    """rms relative differences of the arrival times of the four experiments, largest relative difference of the column height."""
    return [float(np.sqrt(np.mean(dam_arrival(n2, t0, c) ** 2))) for n2, t0, cols in DAM for c in cols], max(float((h / m - 1).max()) for m, h in (dam_height(n2) for n2, _, _ in DAM))

def dam_break(t):
    for n2, t0, cols in DAM:
        if res(f"dam_break_n{n2}") is None:
            continue
        for c in cols:
            t.rms("Dam break", f"n^2 = {n2}: relative rms of the arrival time T(Z), a = {c[3:-7].replace('p', '.')} in", float(np.sqrt(np.mean(dam_arrival(n2, t0, c) ** 2))), 1.0, "Martin and Moyce 1952 (experiment)")
        m, h = dam_height(n2)
        t.rms("Dam break", f"n^2 = {n2}: rms of the column height H(t), in initial heights", float(np.sqrt(np.mean((h - m) ** 2))), 1.0, "Martin and Moyce 1952 (experiment)")
        k = int(np.argmax(np.abs(h / m - 1)))
        t.add("Dam break", f"n^2 = {n2}: column height H where it differs most", h[k], m[k], "Martin and Moyce 1952 (experiment)")

def capillary_wave(t):
    d = res("capillary_wave")
    if d is None:
        return
    for i, q in enumerate(d["density_ratio"]):
        t.rms("Capillary wave", f"density ratio {q:g}, {d['N'][i]:g} cells: rms of the amplitude", d["rms_error_over_a0"][i], 1.0, "Prosperetti 1981 (exact)")

RT_SOURCES = (("he256", "He1999_Re256", "He et al. 1999"), ("he2048", "He1999_Re2048", "He et al. 1999"), ("gq1000", "GQ2000_Re1000", "Guermond and Quartapelle 2000"), ("gq1000", "Ding2007_Re3000heavy", "Ding et al. 2007"))

def rayleigh_taylor(t):
    r = ref("rt_fronts")
    for case, src, name in RT_SOURCES:
        d = res(f"rayleigh_taylor_{case}")
        for front, col in (("bubble", "y_front_at_crest"), ("spike", "y_front_at_trough")):
            k = np.array([a == src and b == front for a, b in zip(r["source"], r["front"])])
            if d is not None and k.any():
                t.rms("Rayleigh-Taylor", f"{case}: rms of the {front} front (in W)", rms(d["t_sqrt_At_g_over_W"], d[col] - 2, r["t_sqrt_At_g_over_d"][k], r["position"][k]), 1.0, name)

CASES = (cavity2d, cavity3d, step, cylinder_channel, cylinder_free, cylinder_oscillating, sphere_drag, dipole_wall, natural_convection, rayleigh_benard,
         taylor_green3d, channel180, rising_bubble, rayleigh_taylor, dam_break, capillary_wave, cylinder_refined)

COARSE = ("128^3", "256^3", ", 128 cells", ", 256 cells", "computation of the paper", "uniform coarse")

def finest(rows, case):
    """Rows of one case without those of the coarser grids and of other computations."""
    return [r for r in rows if r[0] == case and not any(k in r[1] for k in COARSE)]

WHERE = {"2D-1: cL": "lift at Re = 20", "Re 20: cD": "drag at Re = 20", "rms of u in 12 profiles": "velocity profiles, rms", "Re 300: cD": "drag at Re = 300", "Re 5000: Omega1": "first enstrophy peak at Re = 5000", "Ra 1e+08: u_max": "peak horizontal velocity at Ra = 10^8",
         "Ra 50000: Nu": "Nusselt number at Ra = 50000", "384^3: peak enstrophy": "peak enstrophy", "peak u_rms+": "peak streamwise fluctuation", "case 2: min_circularity": "lowest circularity at density ratio 1000", "gq1000: rms of the bubble front (in W)": "bubble front at Re = 1000, rms",
         "n^2 = 1: column height H where it differs most": "height of the column at late times", "density ratio 1000, 512 cells: rms of the amplitude": "amplitude at density ratio 1000, rms", "refined grid: cL rms": "lift fluctuation", "Re 3200: rms of v(x)": "vertical velocity at Re = 3200, rms",
         "Re 1000: u_min": "lowest velocity on the centre line", "Re 100: X1/h": "reattachment length at Re = 100"}

def overview(rows):
    """Table with one line per case: number of comparisons, median and largest difference."""
    cases = list(dict.fromkeys(r[0] for r in rows))
    out = ["| Case | Comparisons | Median difference | Largest difference | Quantity with the largest difference | Its reference |", "|---|---|---|---|---|---|"]
    for case in cases:
        e = finest(rows, case)
        worst = max(e, key=lambda r: abs(r[4]))
        out.append(f"| {case} | {len(e)} | {np.median([abs(r[4]) for r in e]):.1f} % | {worst[4]:{'+' if np.isfinite(worst[3]) else ''}.1f} % | {WHERE.get(worst[1], worst[1])} | {worst[5]} |")
    return out

def fill_page(path, rows):
    """Writes the comparison tables into a Markdown page."""
    def table(m):
        if m.group(1) == "all cases":
            return "<!-- table: all cases -->\n" + "\n".join(overview(rows)) + "\n<!-- end -->"
        out = ["| Quantity | TurboLBM | Reference | Difference | Source |", "|---|---|---|---|---|"]
        for case, quantity, value, reference, e, source in rows:
            if case == m.group(1):
                out.append(f"| {quantity} | {value:.4g} | {reference:.4g} | {e:+.2f} % | {source} |" if np.isfinite(reference) else f"| {quantity} | | | {e:.2f} % | {source} |")
        return f"<!-- table: {m.group(1)} -->\n" + "\n".join(out) + "\n<!-- end -->"
    text = Path(path).read_text(encoding="utf-8")
    Path(path).write_text(re.sub(r"<!-- table: (.*?) -->\n.*?<!-- end -->", table, text, flags=re.S), encoding="utf-8", newline="\n")

def main():
    global RESULTS, REFERENCE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--reference", default=str(REFERENCE))
    ap.add_argument("--page", nargs="*", default=[], help="Markdown pages whose blocks <!-- table: CASE --> ... <!-- end --> are filled with the comparison (CASE = all cases: one line per case)")
    a = ap.parse_args()
    RESULTS, REFERENCE = Path(a.results), Path(a.reference)
    t = Table()
    for case in CASES:
        case(t)
    for r in t.rows:
        value = f"{r[2]:12.5g} {r[3]:12.5g} {r[4]:+8.2f} %" if np.isfinite(r[3]) else f"{r[2]:12.5g} {'':12s} {r[4]:8.2f} % rms"
        print(f"{r[0]:24s} {r[1]:58s} {value:44s} {r[5]}")
    with open(RESULTS / "summary.csv", "w", newline="\n", encoding="ascii") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["case", "quantity", "TurboLBM", "reference", "difference_percent", "source"])
        for r in t.rows:
            w.writerow([r[0], r[1], f"{r[2]:.6g}", f"{r[3]:.6g}" if np.isfinite(r[3]) else "", f"{r[4]:.3g}", r[5]])
    for page in a.page:
        fill_page(page, t.rows)

if __name__ == "__main__":
    main()
