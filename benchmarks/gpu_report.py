"""Check TurboLBM on a GPU: one flow with a known result and the speed with two storage formats. Takes about a minute.

    python gpu_report.py          the first GPU, or the CPU if there is none
    python gpu_report.py 1:0      the first device of the second OpenCL platform

Paste the output into a GPU report: https://github.com/sadegh1068/TurboLBM/issues/new?template=gpu_report.yml
"""
import platform
import sys
import tempfile
import time
import tomllib
from pathlib import Path

import turbolbm as lb

DEVICE = sys.argv[1] if len(sys.argv) > 1 else "auto"

def cavity(folder):
    n, u_lid = 128, 0.1
    sim = lb.Simulation(shape=(n, n, 1), lattice="D2Q9", collision=lb.TRT(viscosity=u_lid * n / 100), devices=DEVICE)
    for face in ("x-", "x+", "y-"):
        sim.boundary(face, lb.Wall())
    sim.boundary("y+", lb.MovingWall((u_lid, 0.0, 0.0)))
    sim.output.add(lb.Fields(folder, fields=["u"], every=20000))
    sim.run(20000)
    return sim.fields["u"].host()[n // 2, :, 0, 0].min() / u_lid

def speed(storage, n):
    sim = lb.Simulation(shape=(n, n, n), lattice="D3Q19", collision=lb.TRT(viscosity=0.05), storage=storage, devices=DEVICE)
    sim.run(200)
    start = time.perf_counter()
    sim.run(1000)
    return n**3 * 1000 / (time.perf_counter() - start) / 1e6

print(f"TurboLBM {lb.__version__}, Python {platform.python_version()}, {platform.platform()}")
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
    result = cavity(folder)
    print("device:", tomllib.loads((Path(folder) / "run_manifest.toml").read_text("utf-8"))["device"])
print(f"cavity: {result:.4f}, {'as expected' if abs(result + 0.2146) < 0.0005 else 'WRONG, expected -0.2146'}")
for storage in ("f32", "f16s"):
    for n in (256, 128):
        try:
            print(f"speed {storage}, {n}^3 cells: {speed(storage, n):.0f} MLUPS")
            break
        except lb.DeviceError as error:
            print(f"speed {storage}, {n}^3 cells: {error}")
