"""Figures of the benchmark CSVs.

Usage:
    python benchmarks/plot.py [--results benchmarks/results] [--out docs/images]

Reads speed*.csv, cavity_*.csv, tgv2d.csv, duct*.csv and abc3d.csv and writes speed_gpus.png (one speed*.csv per GPU), speed.png, cavity_ghia.png, convergence.png and duct_profile.png.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import RESULTS, ROOT

STORAGE_COLOURS = {"f32": "#4c78a8", "f16s": "#f58518", "f16c": "#54a24b"}
DPI = 150

def save(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path} ({Path(path).stat().st_size / 1024:.0f} KB)")

def device_line(df):
    return f"{df['device'].iloc[0]}, driver {df['driver'].iloc[0]}"

def plot_speed(res, out):
    df = pd.read_csv(res / "speed.csv")
    trt = df[df["collision"] == "trt"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, lattice in zip(axes.flat[:3], ("D2Q9", "D3Q19", "D3Q27")):
        d = trt[trt["lattice"] == lattice]
        sizes = sorted(d["nx"].unique())
        w = 0.27
        for k, st in enumerate(("f32", "f16s", "f16c")):
            vals = [d[(d["nx"] == n) & (d["storage"] == st)] for n in sizes]
            x = np.arange(len(sizes)) + (k - 1) * w
            y = [v["mlups_median"].iloc[0] if len(v) and v["status"].iloc[0] == "ok" else 0 for v in vals]
            err = [v["mlups_max"].iloc[0] - v["mlups_min"].iloc[0] if len(v) and v["status"].iloc[0] == "ok" else 0 for v in vals]
            ax.bar(x, y, w, color=STORAGE_COLOURS[st], label=st, yerr=np.array(err) / 2, error_kw={"lw": 0.8, "capsize": 2})
            for xi, v in zip(x, vals):
                if len(v) and v["status"].iloc[0] != "ok":
                    ax.text(xi, 0.01, "n/a", transform=ax.get_xaxis_transform(), rotation=90, ha="center", va="bottom", fontsize=8)
        ax.set_xticks(np.arange(len(sizes)))
        ax.set_xticklabels([f"{n}$^{2 if lattice == 'D2Q9' else 3}$" for n in sizes])
        ax.set_title(f"{lattice}, TRT")
        ax.set_ylabel("MLUPS")
        ax.set_xlabel("grid")
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
        ax.legend(title="storage", loc="upper left", ncol=3, framealpha=0.9)
    ax = axes.flat[3]
    ex = df[(df["nx"] == df[df["collision"] != "trt"]["nx"].iloc[0]) & (df["storage"] == "f32") & (df["lattice"].isin(["D3Q19", "D3Q27"]))]
    labels, vals, cols = [], [], []
    for lattice, colls in (("D3Q19", ["trt", "mrt"]), ("D3Q27", ["trt", "cumulant"])):
        for c in colls:
            r = ex[(ex["lattice"] == lattice) & (ex["collision"] == c)]
            if len(r):
                labels.append(f"{lattice}\n{c.upper() if c != 'cumulant' else 'cumulant'}")
                vals.append(r["mlups_median"].iloc[0])
                cols.append("#4c78a8" if c == "trt" else "#b279a2")
    ax.bar(range(len(vals)), vals, 0.6, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("MLUPS")
    ax.set_title(f"collision models, {int(ex['nx'].iloc[0])}$^3$, f32")
    ax.set_ylim(0, max(vals) * 1.15)
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"Throughput, periodic box ({device_line(df)})", fontsize=12)
    save(fig, out / "speed.png")

def plot_speed_gpus(res, out, n=256):
    df = pd.concat([pd.read_csv(f) for f in sorted(res.glob("speed*.csv"))])
    df = df[(df["nx"] == n) & (df["nz"] == n) & (df["collision"] == "trt") & (df["status"] == "ok")].drop_duplicates(["device", "lattice", "storage"])
    gpus = list(df[(df["lattice"] == "D3Q19") & (df["storage"] == "f32")].sort_values("mlups_median")["device"])
    if len(gpus) < 2:
        print("skipped plot_speed_gpus: it needs the results of two or more GPUs")
        return
    names = [g.replace("NVIDIA ", "").replace("GeForce ", "").replace(" Blackwell Server Edition", "\nServer Edition").replace("-SXM2-16GB", "") for g in gpus]
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.65 * len(gpus) + 1.6), sharex=True, sharey=True, constrained_layout=True)
    h = 0.36
    for ax, lattice in zip(axes, ("D3Q19", "D3Q27")):
        for k, st in enumerate(("f32", "f16s")):
            d = df[(df["lattice"] == lattice) & (df["storage"] == st)].set_index("device")["mlups_median"].reindex(gpus)
            bars = ax.barh(np.arange(len(gpus)) + (k - 0.5) * h, d, h, color=STORAGE_COLOURS[st], edgecolor="white", linewidth=1.5, label=st)
            ax.bar_label(bars, labels=["" if np.isnan(v) else str(int(v + 0.5)) for v in d], padding=3, fontsize=9)
        ax.set_yticks(range(len(gpus)), names)
        ax.set_title(f"{lattice}, {n}$^3$ cells")
        ax.set_xlabel("MLUPS")
        ax.grid(axis="x", alpha=0.3)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].invert_yaxis()
    axes[0].locator_params(axis="x", nbins=5)
    axes[0].set_xlim(0, df[df["storage"] != "f16c"]["mlups_median"].max() * 1.12)
    axes[1].legend(title="storage", loc="upper right", framealpha=0.9)
    save(fig, out / "speed_gpus.png")

def plot_cavity(res, out):
    s = pd.read_csv(res / "cavity_summary.csv")
    g = pd.read_csv(res / "cavity_ghia.csv")
    c = pd.read_csv(res / "cavity_centrelines.csv")
    fig, axes = plt.subplots(2, 2, figsize=(9, 8), constrained_layout=True)
    for j, Re in enumerate((100, 1000)):
        ss = s[(s["Re"] == Re) & s["converged"]]
        N = int(ss["N"].max())
        row = ss[ss["N"] == N].iloc[0]
        for i, (kind, col) in enumerate((("u(y)", "u_line"), ("v(x)", "v_line"))):
            ax = axes[i, j]
            cc = c[(c["Re"] == Re) & (c["N"] == N)]
            gg = g[(g["Re"] == Re) & (g["N"] == N) & (g["kind"] == kind)]
            ax.plot(cc["coord"], cc[col], color="#4c78a8", lw=1.8, label=f"TurboLBM, {N}$^2$")
            ax.plot(gg["coord"], gg["ghia"], "o", mfc="none", mec="#d62728", ms=6, label="Ghia et al. (1982)")
            ax.set_xlabel("y" if i == 0 else "x")
            ax.set_ylabel("u / U$_{lid}$" if i == 0 else "v / U$_{lid}$")
            dev = float(row["max_dev_u"] if i == 0 else row["max_dev_v"])
            ax.set_title(f"Re = {Re}: {'u' if i == 0 else 'v'} on the centre line, max deviation {dev:.4f}")
            ax.title.set_fontsize(9)
            ax.grid(alpha=0.3)
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, hi + 0.2 * (hi - lo))
            ax.legend(loc="upper center" if i == 0 else "upper left", framealpha=0.9, fontsize=8)
    fig.suptitle(f"Lid-driven cavity ({device_line(s)})", fontsize=12)
    save(fig, out / "cavity_ghia.png")

def guide(ax, ns, errs):
    ns = np.asarray(ns, float)
    n0, e0 = ns[0], errs[0]
    x = np.array([ns[0], ns[-1]])
    ax.plot(x, e0 * (x / n0) ** -2 * 0.55, "k--", lw=1, label="slope $-2$")

def plot_convergence(res, out):
    tgv = pd.read_csv(res / "tgv2d.csv")
    duct = pd.read_csv(res / "duct.csv")
    abc = pd.read_csv(res / "abc3d.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), constrained_layout=True)
    for ax, df, title, col in ((axes[0], tgv, "2D Taylor-Green vortex", "#4c78a8"), (axes[1], abc, "3D ABC (Beltrami) flow", "#f58518"), (axes[2], duct, "Square duct (body force)", "#54a24b")):
        ax.loglog(df["N"], df["error_l2"], "o-", color=col, lw=1.8, label=f"TurboLBM, fitted order {df['order_fit'].iloc[0]:.2f}")
        guide(ax, df["N"], df["error_l2"].to_numpy())
        ax.set_xticks(df["N"])
        ax.set_xticklabels([str(n) for n in df["N"]])
        ax.minorticks_off()
        ax.set_xlabel("N (cells per side)")
        ax.set_ylabel("relative L$_2$ error of velocity")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3, which="both")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo * 0.7, hi * 3)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    fig.suptitle(f"Spatial convergence ({device_line(tgv)}, TRT, f32)", fontsize=12)
    save(fig, out / "convergence.png")

def plot_duct(res, out):
    p = pd.read_csv(res / "duct_profiles.csv")
    a = pd.read_csv(res / "duct_analytic.csv")
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    ax.plot(a["y_over_a"], a["u_exact"], "k-", lw=1.5, label="analytic (Fourier series)")
    for N, col in zip(sorted(p["N"].unique()), ("#c6dbef", "#9ecae1", "#4c78a8", "#08306b")):
        d = p[p["N"] == N]
        ax.plot(d["y_over_a"], d["u_num"], "o", ms=3 if N > 16 else 5, color=col, label=f"TurboLBM, N = {N}")
    ax.set_xlabel("y / a")
    ax.set_ylabel("u / u$_{max}$ (exact, cell centres)")
    ax.set_title("Square duct: profile through the centre", fontsize=10)
    ax.grid(alpha=0.3)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.3 * (hi - lo))
    ax.legend(loc="upper center", ncol=2, fontsize=8, framealpha=0.9)
    save(fig, out / "duct_profile.png")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(RESULTS), help="directory with the CSV files")
    ap.add_argument("--out", default=str(ROOT / "docs" / "images"), help="directory for the PNG files")
    args = ap.parse_args()
    res, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in (("speed.csv", plot_speed), ("speed.csv", plot_speed_gpus), ("cavity_summary.csv", plot_cavity), ("tgv2d.csv", plot_convergence), ("duct_profiles.csv", plot_duct)):
        if (res / name).exists():
            fn(res, out)
        else:
            print(f"skipped {fn.__name__}: {name} not found")
    return 0

if __name__ == "__main__":
    sys.exit(main())
