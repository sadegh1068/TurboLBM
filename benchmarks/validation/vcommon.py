"""Shared helpers of the validation cases: command line, solver import, CSV output, frame recorder."""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import import_lb  # noqa: E402

def setup(doc, **extra):
    """Parse the common options (and the extra ones) and import the solver: (lb, args)."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="gpu", help='OpenCL device selector: "gpu" (default), "cpu" or "<platform>:<device>"')
    ap.add_argument("--build-dir", default=None, help="build tree holding python/turbolbm (default: build/dev)")
    ap.add_argument("--out", default=str(HERE / "results"), help="directory of the CSV results")
    ap.add_argument("--frames", default=None, help="directory for field snapshots (large; none by default)")
    ap.add_argument("--quick", action="store_true", help="tiny sizes for a smoke test; the numbers are not benchmark results")
    for k, v in extra.items():
        ap.add_argument("--" + k.replace("_", "-"), default=v, type=type(v) if v is not None else str)
    a = ap.parse_args()
    a.out = Path(a.out)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.frames:
        a.frames = Path(a.frames)
        a.frames.mkdir(parents=True, exist_ok=True)
    return import_lb(a.build_dir), a

def numbers(text, kind=float):
    return [kind(v) for v in str(text).split(",") if v.strip()]

def write(path, header, rows, note=None):
    with open(path, "w", newline="\n") as f:
        for line in (note or "").splitlines():
            f.write("# " + line + "\n")
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow([f"{v:.8g}" if isinstance(v, (float, np.floating)) else v for v in r])

def host(sim, name):
    """A field as float64 without the depth axis of 2D runs."""
    a = np.asarray(sim.fields[name].host(), dtype=np.float64)
    return a[:, :, 0] if a.shape[2] == 1 else a

def curl2d(u):
    """Vorticity dv/dx - du/dy of a 2D velocity array by central differences (per cell)."""
    return np.gradient(u[..., 1], axis=0) - np.gradient(u[..., 0], axis=1)

class Frames:
    """Collect 16-bit snapshots of named arrays; save() writes one .npz per case. stream=True writes one .npz per snapshot instead (large 3D fields)."""

    def __init__(self, folder, name, stream=False, **meta):
        self.path = Path(folder) / (name + ".npz") if folder else None
        self.stream = Path(folder) / name if folder and stream else None
        if self.stream:
            self.stream.mkdir(parents=True, exist_ok=True)
        self.meta, self.data, self.t = meta, {}, []

    def add(self, t, **arrays):
        if self.path is None:
            return
        self.t.append(float(t))
        if self.stream:
            np.savez(self.stream / f"{len(self.t) - 1:04d}.npz", t=float(t), **{k: np.asarray(a, dtype=np.float16) for k, a in arrays.items()}, **self.meta)
            return
        for k, a in arrays.items():
            self.data.setdefault(k, []).append(np.asarray(a, dtype=np.float16))

    def save(self):
        if self.path is not None and self.data:
            np.savez(self.path, t=np.array(self.t), **{k: np.stack(v) for k, v in self.data.items()}, **self.meta)

def film_steps(end, unit, count=300, power=2.5):
    """Time steps of a film of a flow that settles: dense at the start, sparse towards `end` (in units of `unit` steps), closed by infinity."""
    return sorted({int(round(end * unit * (k / count) ** power)) for k in range(count + 1)}) + [float("inf")]

class Clock:
    def __init__(self):
        self.t0 = time.perf_counter()

    def __str__(self):
        return f"{time.perf_counter() - self.t0:.0f} s"
