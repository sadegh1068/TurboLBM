"""Plot of the heat drift of the adiabatic body run from Python (tests/py/thermal_particles/test_t5_from_python.py); the data file is the source of truth.

usage: python m4_10_t5_python.py <t5d_python.csv> <out.png>
Columns of the CSV: step, drift, reference, threshold.  Draws the drift against the step with the reference (-1.29e-3) and the band of the threshold (+-1.94e-3).
"""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main(src, dst):
    steps, drift, ref, thr = [], [], None, None
    with open(src, newline="") as fh:
        for row in csv.DictReader(fh):
            steps.append(float(row["step"]))
            drift.append(float(row["drift"]))
            ref, thr = float(row["reference"]), float(row["threshold"])
    fig, ax = plt.subplots(figsize=(6.0, 3.6), dpi=150)
    ax.axhspan(-thr, thr, color="0.9", label="threshold of the table (1.94e-3)")
    ax.axhline(ref, color="tab:red", lw=1.0, ls="--", label="spec reference (-1.29e-3)")
    ax.plot(steps, drift, "o-", ms=3, color="tab:blue", label="Python run")
    ax.set_xlabel("step")
    ax.set_ylabel(r"$(H_t - H_0)\,/\,\sum |T_0 - 1|$")
    ax.set_title("Heat drift of the adiabatic body, D2Q5 slab, through the front end")
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(dst)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
