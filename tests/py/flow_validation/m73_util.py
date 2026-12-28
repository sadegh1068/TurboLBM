import os
import shutil
import tempfile
import tomllib
from pathlib import Path

from pyhelpers import build_output_dir, save_png, savetxt_csv

DATA = Path(__file__).resolve().parents[2] / "data" / "m7_3"

def l3_device():
    return os.environ.get("TURBOLBM_DEVICE", "gpu")

def out_dir(lb):
    return build_output_dir(lb, "m7_3", env=True)

def write_csv(lb, name, header, rows):
    savetxt_csv(out_dir(lb) / f"{name}.csv", header, rows, fmt="%.9g")

def plt_mod():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt

def save(lb, fig, name):
    save_png(out_dir(lb) / f"{name}.png", fig)

def declare_manifest(lb, sim):
    tmp = tempfile.mkdtemp(prefix="turbolbm_m73_manifest_")
    sim.output.add(lb.Fields(tmp, fields=["rho"], every=10 ** 9, formats=("vtkhdf",)))
    return tmp

def read_device(tmp):
    with open(Path(tmp) / "run_manifest.toml", "rb") as f:
        m = tomllib.load(f)
    shutil.rmtree(tmp, ignore_errors=True)
    dev = m["device"]
    dev = dev[0] if isinstance(dev, list) else dev
    return str(dev.get("name", "?"))
