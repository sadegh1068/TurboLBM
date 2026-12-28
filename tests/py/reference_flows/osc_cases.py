import functools
import math
import shutil
import time
import tomllib
from pathlib import Path

import numpy as np

import cases

KC = 5.0
U_MAX = 0.05
RE = 100.0
PERIODS = 3
FORCE_EVERY = 1
ACCEPT = 0.02
RESOLUTIONS = (20, 40)
REDUCED_D = 10

def period(D):
    return int(round(KC * D / U_MAX))

def amplitude(D):
    return U_MAX * period(D) / (2.0 * math.pi)

def viscosity(D):
    return U_MAX * D / RE

def shape_of(D):
    return (10 * D, 6 * D, 1)

def morison_fit(t, F, D, T, first, last, rho0=1.0):
    t = np.asarray(t, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)
    w = 2.0 * math.pi / T
    U = U_MAX * np.sin(w * t)
    dU = U_MAX * w * np.cos(w * t)
    sel = (t >= first * T) & (t < (last + 1) * T)
    if sel.sum() < 10:
        raise ValueError("fewer than 10 force samples in the fit window")
    G = np.stack([-U[sel] * np.abs(U[sel]), -dU[sel]], axis=1)
    (a, b), *_ = np.linalg.lstsq(G, F[sel], rcond=None)
    fit = G @ np.array([a, b])
    resid = F[sel] - fit
    cd = 2.0 * a / (rho0 * D)
    cm = b / (rho0 * math.pi * D * D / 4.0)
    info = {"t": t[sel], "F": F[sel], "fit": fit, "U": U[sel], "dU": dU[sel], "a": float(a), "b": float(b),
            "rms_resid": float(np.sqrt(np.mean(resid ** 2))), "rms_force": float(np.sqrt(np.mean(F[sel] ** 2)))}
    return float(cd), float(cm), info

def run_oscillating(lb, device, D, periods=PERIODS, streaming=None, every=FORCE_EVERY):
    T, A, nu = period(D), amplitude(D), viscosity(D)
    nx, ny, nz = shape_of(D)
    kw = {} if streaming is None else {"streaming": streaming}
    sim = lb.Simulation(shape=(nx, ny, nz), lattice="D2Q9", collision=lb.TRT(viscosity=nu), storage="f32", devices=device, **kw)
    cx, cy = nx / 2.0 - 0.5, ny / 2.0 - 0.5

    x0 = cx - A

    def osc_x(t):
        return (A * (1.0 - math.cos(2.0 * math.pi * t / T)), 0.0, 0.0)

    body = sim.geometry.add(lb.Cylinder((x0, cy, 0.0), D / 2.0, axis="z"), kind="moving_wall", motion=lb.Motion(position=osc_x, point=(x0, cy, 0.0)), force=True)
    sim.diagnostics.add(lb.BodyForce(body, every=every, flush=500, name="osc_force"))
    mdir, _ = cases.declare_manifest(lb, sim, None)
    sim.finalize()
    device_info = cases.read_device(mdir, False)

    def mean_rho():
        ct = np.asarray(sim.fields["celltype"].host())[:, :, 0]
        rho = np.asarray(sim.fields["rho"].host())[:, :, 0]
        return float(np.mean(rho[(ct & 7) == 0].astype(np.float64))) - 1.0

    ct0 = np.asarray(sim.fields["celltype"].host())[:, :, 0]
    mask0 = (ct0 & 7) != 0
    means = [mean_rho()]
    walls = []
    t0 = time.time()
    cases._advance(sim, T // 4)
    ct1 = np.asarray(sim.fields["celltype"].host())[:, :, 0]
    moved = int(np.count_nonzero(((ct1 & 7) != 0) != mask0))
    cases._advance(sim, T - T // 4)
    walls.append(time.time() - t0)
    means.append(mean_rho())
    for _ in range(1, periods):
        t0 = time.time()
        cases._advance(sim, T)
        walls.append(time.time() - t0)
        means.append(mean_rho())
    rho = np.asarray(sim.fields["rho"].host())[:, :, 0]
    u = np.asarray(sim.fields["u"].host())[:, :, 0, :]
    ct = np.asarray(sim.fields["celltype"].host())[:, :, 0]
    rows = np.asarray(sim.diagnostics["osc_force"].values(), dtype=np.float64)
    warnings = sim.warnings()
    with open(Path(mdir) / "run_manifest.toml", "rb") as f:
        manifest = tomllib.load(f)
    empty = int(manifest.get("run", {}).get("empty_activation_count", -1))
    shutil.rmtree(mdir, ignore_errors=True)
    t_force = rows[:, 0]
    first, last = 1, periods - 1
    cd, cm, fit = morison_fit(t_force, rows[:, 1], D, T, first, last)
    drift = [means[k] - means[k - 1] for k in range(1, len(means))]
    return {"D": D, "T": T, "A": A, "nu": nu, "periods": periods, "cd": cd, "cm": cm, "fit": fit, "rows": rows, "t_force": t_force, "means": means, "drift": drift,
            "drift_baseline": float(np.mean(drift[1:])) if len(drift) > 1 else float(drift[0]), "moved": moved, "body_cells": int(mask0.sum()), "wall_s": walls,
            "steps": sim.time, "rho": rho, "u": u, "celltype": ct, "warnings": warnings, "empty_activation_count": empty, "device": device_info, "streaming": streaming}

@functools.lru_cache(maxsize=None)
def oscillating_cached(lb, device, D, streaming=None):
    return run_oscillating(lb, device, D, streaming=streaming)

def agreement(r_coarse, r_fine):
    return abs(r_coarse["cd"] - r_fine["cd"]) / abs(r_fine["cd"]), abs(r_coarse["cm"] - r_fine["cm"]) / abs(r_fine["cm"])

def write_oscillating(runs, name="val_osc"):
    d = cases.output_dir(name)
    summary = {"D": [], "T": [], "A": [], "nu": [], "C_d": [], "C_m": [], "drift_1": [], "drift_2": [], "drift_3": [], "drift_baseline": [], "moved_cells": [], "empty_activation_count": [], "wall_s": []}
    for D, r in sorted(runs.items()):
        f = r["fit"]
        cases._csv(d / f"osc_D{D}_series.csv", ["t", "t_over_T", "F_x", "fit", "U", "dUdt"], [f["t"], f["t"] / r["T"], f["F"], f["fit"], f["U"], f["dU"]])
        cases._csv(d / f"osc_D{D}_force_all.csv", ["t_driver", "F_x", "F_y"], [r["rows"][:, 0], r["rows"][:, 1], r["rows"][:, 2]])
        cases._csv(d / f"osc_D{D}_density.csv", ["period", "mean_rho_minus_1", "drift"], [np.arange(len(r["means"])), r["means"], [float("nan")] + list(r["drift"])])
        np.savez(d / f"osc_D{D}_fields.npz", rho=r["rho"], u=r["u"], celltype=r["celltype"], steps=r["steps"], cd=r["cd"], cm=r["cm"])
        for key, val in (("D", D), ("T", r["T"]), ("A", r["A"]), ("nu", r["nu"]), ("C_d", r["cd"]), ("C_m", r["cm"]), ("drift_baseline", r["drift_baseline"]), ("moved_cells", r["moved"]),
                         ("empty_activation_count", r["empty_activation_count"]), ("wall_s", sum(r["wall_s"]))):
            summary[key].append(val)
        for k in range(3):
            summary[f"drift_{k + 1}"].append(r["drift"][k] if k < len(r["drift"]) else float("nan"))
    cases._csv(d / "osc_summary.csv", list(summary), [summary[k] for k in summary])
    if len(runs) == 2:
        (_, rc), (_, rf) = sorted(runs.items())
        ecd, ecm = agreement(rc, rf)
        cases._csv(d / "osc_agreement.csv", ["quantity", "coarse", "fine", "rel_difference", "limit"], [[0, 1], [rc["cd"], rc["cm"]], [rf["cd"], rf["cm"]], [ecd, ecm], [ACCEPT, ACCEPT]])
    return d
