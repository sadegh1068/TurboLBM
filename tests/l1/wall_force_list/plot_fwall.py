import csv
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main(folder: pathlib.Path) -> None:
    files = sorted(folder.glob("*.csv"))
    if not files:
        raise SystemExit(f"no CSV in {folder}")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    names, maxrel, nbits, ntotal = [], [], 0, 0
    for f in files:
        new, old, rel = [], [], []
        with f.open() as fh:
            for row in csv.DictReader(fh):
                new.append(float(row["new"]))
                old.append(float(row["old"]))
                rel.append(float(row["rel_diff"]))
                nbits += int(row["bit_identical"])
                ntotal += 1
        if not new:
            continue
        ax1.scatter(old, new, s=4, alpha=0.5, rasterized=True)
        names.append(f.stem)
        maxrel.append(max(rel))
    lim = max(abs(v) for v in ax1.get_xlim() + ax1.get_ylim())
    ax1.plot([-lim, lim], [-lim, lim], "k--", lw=0.8, label="identity")
    ax1.set_xlabel("force_f (full pass), lattice units")
    ax1.set_ylabel("fwall_f (wall pass), lattice units")
    ax1.set_title(f"{ntotal} components of {len(names)} cases; bit-identical: {nbits}")
    ax1.legend(loc="upper left", framealpha=0.9)
    ax1.grid(True, alpha=0.3)
    ax2.barh(range(len(names)), maxrel, color="steelblue")
    ax2.axvline(1e-5, color="r", ls="--", label="gate 1e-5")
    ax2.set_yticks(range(len(names)))
    ax2.set_yticklabels(names, fontsize=6)
    ax2.set_xlim(0, 2e-5)
    ax2.set_xlabel("largest relative difference per case")
    ax2.legend(loc="lower right", framealpha=0.9)
    out = folder / "perf_fwall_new_vs_old.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print(out)

if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "build/dev/test-output/perf_fwall"))
