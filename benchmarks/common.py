"""Shared helpers of the benchmark scripts: package import, device identification, CSV output."""
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(__file__).resolve().parent / "results"

def import_lb(build_dir=None):
    """Import turbolbm from build_dir/python, $TURBOLBM_BUILD_DIR/python or a preset's build tree when it is not importable already."""
    try:
        import turbolbm
        return turbolbm
    except ImportError:
        pass
    given = build_dir or os.environ.get("TURBOLBM_BUILD_DIR")
    bases = [Path(given)] if given else [ROOT / "build" / p for p in ("dev", "release", "linux-gcc", "linux-release")]
    sys.path[:0] = [str(b / "python") for b in bases if (b / "python" / "turbolbm").is_dir()]
    import turbolbm
    return turbolbm

def add_common_args(ap, out=True):
    ap.add_argument("--device", default="gpu", help='OpenCL device selector: "gpu" (default), "cpu" or "<platform>:<device>"')
    ap.add_argument("--build-dir", default=None, help="build tree holding python/turbolbm (default: the first of build/dev, release, linux-gcc and linux-release)")
    if out:
        ap.add_argument("--out", default=None, help="CSV output path (default: benchmarks/results/<script>.csv)")
    ap.add_argument("--quick", action="store_true", help="tiny sizes for a smoke test; the numbers are not benchmark results")

def nvidia_smi_driver():
    exe = shutil.which("nvidia-smi") or r"C:\Windows\System32\nvidia-smi.exe"
    try:
        out = subprocess.run([exe, "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout
        return out.strip().splitlines()[0].strip()
    except Exception:
        return ""

def device_info(lb, device):
    """Device identity from the run manifest of a tiny simulation: dict with name, driver, platform."""
    tmp = tempfile.mkdtemp(prefix="turbolbm_bench_")
    try:
        sim = lb.Simulation(shape=(8, 8, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), devices=device)
        sim.output.add(lb.Fields(tmp, fields=["rho"], every=10 ** 9, formats=("vtkhdf",)))
        sim.finalize()
        with open(Path(tmp) / "run_manifest.toml", "rb") as f:
            dev = tomllib.load(f)["device"]
        dev = dict(dev[0] if isinstance(dev, list) else dev)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"name": dev.get("name", ""), "driver": dev.get("driver", ""), "platform": dev.get("platform", "")}

def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

def default_out(script, args):
    return Path(args.out) if args.out else RESULTS / (Path(script).stem + ".csv")

def load_ghia():
    """Ghia, Ghia and Shin (1982) centre-line tables, read from tests/py/reference_flows/references.py."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("turbolbm_gate_references", ROOT / "tests" / "py" / "reference_flows" / "references.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def observed_orders(ns, errs):
    """Pairwise orders log(e_i / e_{i+1}) / log(n_{i+1} / n_i) (first entry None) and the least-squares slope of log e against log n."""
    import numpy as np
    ns, errs = np.asarray(ns, float), np.asarray(errs, float)
    pair = [None] + [float(np.log(errs[i] / errs[i + 1]) / np.log(ns[i + 1] / ns[i])) for i in range(len(ns) - 1)]
    fit = float(-np.polyfit(np.log(ns), np.log(errs), 1)[0]) if len(ns) > 1 else None
    return pair, fit
