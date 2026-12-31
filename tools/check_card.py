"""Check adaptive refinement (sim.amr) on your graphics card and write turbolbm_card_report.txt, a small text file to send back.

Needs only the installed turbolbm package and numpy, and takes a few minutes. Usage: python check_card.py [--device 1:0] [--out FILE]
Without --device it takes the first graphics card that TurboLBM accepts, AMD and Intel cards before others; it never falls back to a processor.
The report holds no user name, computer name or path. Every group of checks runs in a process of its own, so a crash of the driver ends only that group.
--break viscosity runs every flow with 5 % too much viscosity, to show that the checks can fail.
"""
import argparse
import ctypes
import getpass
import json
import os
import platform
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

U = 0.04            # speed scale of every flow, in cells per step
TIMEOUT = 900       # seconds for one group of checks

# Limits, f32 then f16s. "Seen" is the largest value on a processor (Intel OpenCL runtime) over eight runs: one as it is, five with an
# initial speed changed by 1e-6 to 1e-4 of itself, and two with other compiler options (-cl-fast-relaxed-math changes the rounding).
RATE = {"f32": 0.03, "f16s": 0.1}           # decay rate against theory, relative. Seen 0.010 and 0.039; --break viscosity adds 0.05
SHAPE = {"f32": 0.02, "f16s": 0.02}         # decaying flows, largest difference from no tiles, divided by U. Seen 0.0023 and 0.0075
MOVING = {"f32": 0.25, "f16s": 0.5}         # the same for the moving vortex, which the coarse grid resolves badly. Seen 0.10 and 0.19
MASS = {"f32": 1e-4, "f16s": 5e-4}          # relative change of the mass, which tile edges do not conserve exactly. Seen 1.9e-5 and 5.4e-5
RESTART = 1e-5                              # a run against itself with a restart, divided by U: the same programs on the same device. Seen 0
FORMS = {"f32": 1e-3, "f16s": 0.4}          # one form of storage against the other, divided by U: two programs. Seen 5.7e-5 and 0.14
REFERENCE = {"f32": 1e-3, "f16s": 0.02}     # difference from the numbers below, divided by U. Seen 8.9e-5 and 0.0023
REFERENCE_MOVING_F16 = 0.2                  # the same for the moving vortex with f16s, where rounding grows. Seen 0.016 at the eight points, 0.17 anywhere

# Results of a processor: u_x / U at eight points, for each run with tiles.
NUMBERS = {
    "periodic 2D, TRT, f32": (-0.124836, -0.302890, 0.730919, -0.324176, -0.125477, -0.303064, 0.730765, -0.302431),
    "periodic 2D, Regularised, f32": (-0.124982, -0.302810, 0.730771, -0.323907, -0.125140, -0.303306, 0.730378, -0.302312),
    "periodic 2D, TRT, f16s": (-0.125075, -0.302989, 0.730748, -0.324791, -0.125432, -0.303535, 0.730707, -0.302314),
    "walls 2D, TRT, f32": (0.661482, 0.623606, 0.125691, 0.792460, 0.364327, 0.437061, 0.775149, 0.041981),
    "walls 2D, Regularised, f32": (0.661206, 0.623458, 0.125521, 0.792448, 0.364190, 0.436970, 0.774931, 0.041983),
    "walls 2D, TRT, f16s": (0.662095, 0.621316, 0.125638, 0.789747, 0.363323, 0.437308, 0.771723, 0.041932),
    "walls 3D, TRT, f32": (0.661499, 0.623606, 0.104753, 0.788989, 0.364299, 0.437151, 0.775163, 0.041995),
    "walls 3D, Regularised, f32": (0.661299, 0.623474, 0.104728, 0.788967, 0.364198, 0.437026, 0.774992, 0.041988),
    "walls 3D, TRT, f16s": (0.660944, 0.621784, 0.104972, 0.785984, 0.363398, 0.437240, 0.772250, 0.041832),
    "moving 2D, TRT, f32": (0.999411, 1.001131, 1.001115, 0.832088, 0.999762, 0.996962, 1.001024, 0.997876),
    "moving 2D, Regularised, f32": (0.999879, 1.000046, 1.000476, 0.825087, 0.999932, 0.999434, 0.999553, 0.997582),
    "moving 2D, TRT, f16s": (1.000148, 1.001164, 1.001010, 0.832526, 1.000841, 0.997090, 1.000674, 0.997909),
    "moving 3D, TRT, f32": (0.995879, 1.000472, 0.999582, 1.019923, 1.000296, 1.003456, 0.993166, 0.998639),
    "moving 3D, Regularised, f32": (1.000510, 0.999654, 0.999804, 1.007083, 0.999498, 1.000880, 0.935703, 1.000084),
    "moving 3D, TRT, f16s": (0.995528, 1.001214, 0.999183, 1.013376, 1.000421, 1.002370, 0.992383, 0.998023),
}


def collision(lb, name, viscosity):
    return lb.TRT(viscosity=viscosity) if name == "TRT" else lb.Regularised(viscosity=viscosity, sigma=0.9)


VARIANTS = (("TRT", "f32"), ("Regularised", "f32"), ("TRT", "f16s"))   # the package refuses Regularised with f16s


def velocity(sim):
    return np.asarray(sim.amr_composite("u"), dtype=float) / U


def points(u):
    """u_x at eight points spread over the domain."""
    n = u.shape[:3]
    return [float(u[(2 * i + 1) * n[0] // 16, (6 * i + 5) % 16 * n[1] // 16, i % 2 * (n[2] // 2), 0]) for i in range(8)]


class Checks:
    def __init__(self, args):
        import turbolbm as lb
        self.lb, self.device, self.nu = lb, args.device, 1.05 if args.break_ == "viscosity" else 1.0

    def sim(self, shape, name, storage, viscosity):
        lattice = "D2Q9" if len(shape) == 2 else "D3Q19"
        return self.lb.Simulation(shape=shape, lattice=lattice, collision=collision(self.lb, name, viscosity * self.nu), storage=storage, devices=self.device, script=False)

    def say(self, name, value, limit):
        ok = bool(np.isfinite(value) and abs(value) <= limit)
        print(json.dumps({"check": name, "value": float(value), "limit": limit, "ok": ok}), flush=True)

    def note(self, text):
        print(json.dumps({"note": text}), flush=True)

    def common(self, what, sim, u, before, storage):
        rho = np.asarray(sim.field("rho"), dtype=float)
        self.say(f"{what}: values that are not finite", np.count_nonzero(~np.isfinite(u)) + np.count_nonzero(~np.isfinite(rho)), 0)
        self.say(f"{what}: change of mass", rho.sum() / before - 1, MASS[storage])
        now, want = points(u), NUMBERS.get(what)
        print(json.dumps({"numbers": [what, now]}), flush=True)
        if want is not None:
            self.say(f"{what}: against a processor", np.abs(np.subtract(now, want)).max(), REFERENCE_MOVING_F16 if storage == "f16s" and what.startswith("moving") else REFERENCE[storage])

    def decay(self, label, shape, init, mode, viscosity, rate, steps, block, tiles):
        """A flow that keeps its shape `mode` and decays as exp(-rate viscosity t), with fixed tiles over a part of the domain and without tiles."""
        for name, storage in VARIANTS:
            what = f"{label}, {name}, {storage}"
            with self.guard(what):
                end = []
                for refined in (False, True):
                    sim = self.sim(shape, name, storage, viscosity)
                    if label.startswith("walls"):
                        sim.boundary("y-", self.lb.Wall())
                        sim.boundary("y+", self.lb.Wall())
                    for field, expression in init.items():
                        sim.init(field, expression)
                    if refined:
                        sim.amr(levels=len(tiles), block=block, every=0, u_ref=U, refine=1e9, fill=False)
                        sim.amr_regrid(tiles=tiles)
                    before = np.asarray(sim.field("rho"), dtype=float).sum()
                    sim.run(steps)
                    u = np.asarray(sim.field("u"), dtype=float) / U
                    amplitude = (u * mode).sum() / (mode * mode).sum()
                    self.say(f"{what}, {'tiles' if refined else 'no tiles'}: decay rate against theory", -np.log(max(amplitude, 1e-30)) / (rate * viscosity * steps) - 1, RATE[storage])
                    end.append(u)
                self.say(f"{what}: against no tiles", np.abs(end[1] - end[0]).max(), SHAPE[storage])
                self.common(what, sim, velocity(sim), before, storage)

    def periodic(self):
        """Taylor-Green vortices in 2D, two levels of tiles."""
        n, q = 64, 2 * np.pi / 64
        x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        mode = np.stack([np.sin(q * x) * np.cos(q * y), -np.cos(q * x) * np.sin(q * y)], -1)[:, :, None]
        init = {"u": f"{U}*sin({q}*x)*cos({q}*y), -{U}*cos({q}*x)*sin({q}*y)", "rho": f"1 + {0.75 * U * U}*(cos({2 * q}*x) + cos({2 * q}*y))"}
        tiles = {1: [(i, j) for i in range(2, 6) for j in range(2, 5)], 2: [(i, j) for i in range(6, 10) for j in range(6, 9)]}
        self.decay("periodic 2D", (n, n), init, mode, 0.02, 2 * q * q, 400, 8, tiles)

    def walls(self):
        """The flow between two walls comes to rest; tiles at one wall, in 2D and in 3D. The outer layers of cells are the walls."""
        n, q = 32, np.pi / 30
        for dim in (2, 3):
            shape = (32, n) if dim == 2 else (16, n, 16)
            mode = np.zeros((shape + (1,))[:3] + (dim,))
            mode[:, 1:-1, :, 0] = np.sin(q * (np.arange(1, n - 1) - 0.5))[None, :, None]
            init = {"u": f"where(y < 0.5, 0, where(y > {n - 1.5}, 0, {U}*sin({q}*(y - 0.5))))" + ", 0" * (dim - 1)}
            tiles = {1: [(0, j) for j in (0, 1)] if dim == 2 else [(0, j, k) for j in (0, 1) for k in (0, 1)]}
            self.decay(f"walls {dim}D", shape, init, mode, 0.05, q * q, 400, 8, tiles)

    def vortex(self, shape, name, storage, levels, stored=None, folder=None):
        """A vortex that a uniform stream carries through a periodic domain."""
        os.environ.pop("TURBOLBM_AMR_TILES", None)
        if stored:
            os.environ["TURBOLBM_AMR_TILES"] = stored
        sim = self.sim(shape, name, storage, 0.005)
        g = "exp(-0.5*(((x - 16)/3)**2 + ((y - 16)/3)**2))"
        sim.init("u", f"{U} - {U}*((y - 16)/3)*{g}, {U / 2} + {U}*((x - 16)/3)*{g}" + (f", {U / 4}*{g}" if len(shape) == 3 else ""))
        if levels:
            sim.amr(levels=levels, block=4, u_ref=U, refine=0.12, every=20, buffer=3, fill=False)
        if folder:
            sim.checkpoint(folder, 10**9)
        return sim

    def moving(self, shape, levels):
        """Tiles that follow the vortex, a restart in the middle, and the two forms of storage (one grid per level, or tile by tile)."""
        half = 200
        for name, storage in VARIANTS:
            what = f"moving {len(shape)}D, {name}, {storage}"
            with self.guard(what), tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
                plain = self.vortex(shape, name, storage, 0)
                plain.run(2 * half)
                last = {}
                for stored in ("whole", "slots"):
                    sim = self.vortex(shape, name, storage, levels, stored, os.path.join(folder, stored))
                    before = np.asarray(sim.field("rho"), dtype=float).sum()
                    sim.run(half)
                    sim.write_checkpoint()
                    sim.run(half)
                    last[stored] = velocity(sim)
                    info = sim.amr_info()
                    if [level["whole"] for level in info["levels"]] != [stored == "whole"] * levels:
                        self.note(f"{what}: the levels are not stored as asked ({stored})")
                    self.say(f"{what}, {stored}: tiles moved (0 = yes)", 0 if info["added"] > 0 and info["removed"] > 0 else 1, 0)
                    if stored == "whole":
                        coarse = np.asarray(sim.field("u"), dtype=float) / U
                        self.say(f"{what}: against no tiles", np.abs(coarse - np.asarray(plain.field("u"), dtype=float) / U).max(), MOVING[storage])
                        self.common(what, sim, last[stored], before, storage)
                    del sim
                    again = self.lb.Simulation.restart(os.path.join(folder, stored), script=False)
                    if again.time != half:
                        raise RuntimeError(f"the restart began at step {again.time}, not {half}")
                    again.run(half)
                    self.say(f"{what}, {stored}: after a restart", np.abs(velocity(again) - last[stored]).max(), RESTART)
                    del again
                self.say(f"{what}: one form of storage against the other", np.abs(last["whole"] - last["slots"]).max(), FORMS[storage])

    def guard(self, what):
        return Guard(self, what)

    def opened(self):
        """Opens the device and says which one it is, as the package records it."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            sim = self.lb.Simulation(shape=(16, 16), lattice="D2Q9", devices=self.device, script=False)
            sim.checkpoint(folder, 10**9)
            sim.run(1)
            sim.write_checkpoint()
            text = (Path(folder) / "run_manifest.toml").read_text(encoding="utf-8")
        device = text[text.index("[[device]]"):]
        found = {k: re.search(rf'^{k} = "?(.*?)"?$', device, re.M).group(1) for k in ("platform_index", "device_index", "name", "driver", "is_cpu")}
        accessor = re.search(r"f16s accessor (\w+)", sim.describe())
        found["f16s"] = accessor.group(1) if accessor else "?"
        print(json.dumps({"opened": found}), flush=True)


class Guard:
    """An error inside becomes a FAIL and does not stop the other checks."""

    def __init__(self, checks, what):
        self.checks, self.what = checks, what

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        if kind is None or not issubclass(kind, Exception):
            return False
        print(json.dumps({"check": f"{self.what}: ran to its end", "ok": False, "error": f"{kind.__name__}: {error}"}), flush=True)
        return True


# What the package does not tell: the limits of every device, asked from the OpenCL library itself.
TEXT = {"name": 0x102B, "board": 0x4038, "driver": 0x102D, "version": 0x102F, "language": 0x103D, "extensions": 0x1030}
NUMBER = {"type": 0x1000, "compute units": 0x1002, "largest work group": 0x1004, "memory": 0x101F, "largest buffer": 0x1010, "local memory": 0x1023, "constant buffer": 0x1020,
          "bytes of kernel arguments": 0x1017, "shares the memory of the computer": 0x1035, "float modes": 0x101B, "double modes": 0x1032, "alignment in bits": 0x1019}


def list_devices():
    import turbolbm as lb
    print(json.dumps({"turbolbm": lb.__version__, "amr": hasattr(lb.Simulation, "amr")}), flush=True)
    try:   # makes the package look at the devices without opening one, so that both see the same list
        lb.Simulation(shape=(16, 16), lattice="D2Q9", devices="9999:9999", script=False).finalize()
    except Exception:
        pass
    cl = ctypes.WinDLL("OpenCL.dll") if os.name == "nt" else ctypes.CDLL("libOpenCL.so.1")
    pointer, size = ctypes.c_void_p, ctypes.c_size_t
    cl.clGetPlatformIDs.argtypes = [ctypes.c_uint, pointer, pointer]
    cl.clGetDeviceIDs.argtypes = [pointer, ctypes.c_uint64, ctypes.c_uint, pointer, pointer]
    cl.clGetDeviceInfo.argtypes = [pointer, ctypes.c_uint, size, pointer, pointer]
    count = ctypes.c_uint(0)
    cl.clGetPlatformIDs(0, None, ctypes.byref(count))
    platforms = (pointer * count.value)()
    cl.clGetPlatformIDs(count, platforms, None)
    for p, at in enumerate(platforms):
        n = ctypes.c_uint(0)
        if cl.clGetDeviceIDs(at, 0xFFFFFFFF, 0, None, ctypes.byref(n)) != 0:
            continue
        devices = (pointer * n.value)()
        cl.clGetDeviceIDs(at, 0xFFFFFFFF, n, devices, None)
        for d, device in enumerate(devices):
            info = {"id": f"{p}:{d}"}
            for key, code in TEXT.items():
                need = size(0)
                if cl.clGetDeviceInfo(device, code, 0, None, ctypes.byref(need)) == 0 and need.value:
                    text = ctypes.create_string_buffer(need.value)
                    cl.clGetDeviceInfo(device, code, need, text, None)
                    info[key] = text.value.decode("ascii", "replace").strip()
            for key, code in NUMBER.items():
                value = ctypes.c_uint64(0)
                if cl.clGetDeviceInfo(device, code, 8, ctypes.byref(value), None) == 0:
                    info[key] = value.value
            print(json.dumps({"device": info}), flush=True)


def describe(info):
    gib = 1 << 30
    has = info.get("extensions", "").split()
    lines = [f"{info['id']}  {info.get('name', '?')}" + (f" ({info['board']})" if info.get("board") else "") + ("  [processor]" if info.get("type", 0) & 2 else ""),
             f"     driver {info.get('driver', '?')}; {info.get('version', '?')}; {info.get('language', '?')}",
             f"     memory {info.get('memory', 0) / gib:.2f} GiB, largest buffer {info.get('largest buffer', 0) / gib:.2f} GiB, shares the memory of the computer: {'yes' if info.get('shares the memory of the computer') else 'no'}",
             "     " + ", ".join(f"{k} {info.get(k, '?')}" for k in ("largest work group", "local memory", "constant buffer", "bytes of kernel arguments", "compute units", "alignment in bits")),
             f"     float: denormals {'yes' if info.get('float modes', 0) & 1 else 'no'}, exact divide and root {'yes' if info.get('float modes', 0) & 128 else 'no'}; double {'yes' if info.get('double modes') else 'no'}; "
             + "; ".join(f"{e} {'yes' if e in has else 'no'}" for e in ("cl_khr_fp16", "cl_khr_int64_base_atomics", "cl_khr_subgroups"))]
    return lines


def cleaner():
    """A function that takes paths and names out of a text."""
    words = {str(p) for p in (Path.home(), Path(tempfile.gettempdir()), Path.cwd(), Path(__file__).resolve().parent, sys.prefix, sys.base_prefix)}
    words |= {os.environ[k] for k in ("USERPROFILE", "LOCALAPPDATA", "TEMP", "TMP", "HOME", "TURBOLBM_BUILD_DIR", "PYTHONPATH") if os.environ.get(k)}
    paths = sorted({v for w in words for v in (w, w.replace("\\", "/"), w.replace("/", "\\")) if len(w) > 3}, key=len, reverse=True)
    names = {socket.gethostname(), Path.home().name}
    try:
        names.add(getpass.getuser())
    except Exception:
        pass

    def clean(text):
        for p in paths:
            text = re.sub(re.escape(p), "<path>", text, flags=re.I)
        text = re.sub(r"(?:[A-Za-z]:[\\/]|\\\\|/(?:home|Users|tmp|var|opt|mnt|media|root|usr|run)/)[^'\"\n;,)]*", "<path>", text)
        text = re.sub(r"<path>(?:[^'\"\n;,)]*[\\/])?[^\s'\";,)]*", "<path>", text)
        for n in names:
            if len(n) > 1:
                text = re.sub(rf"(?<!\w){re.escape(n)}(?!\w)", "<name>", text, flags=re.I)
        return text.encode("ascii", "replace").decode()
    return clean


GROUPS = {"periodic": Checks.periodic, "walls": Checks.walls, "moving2d": lambda c: c.moving((64, 64), 2), "moving3d": lambda c: c.moving((48, 48, 8), 1)}


def child(group, device, broken, on_line, timeout=TIMEOUT):
    """Runs one group in a new process and gives every line of its results to on_line. Returns what went wrong, or an empty text."""
    command = [sys.executable, os.path.abspath(__file__), "--group", group] + (["--device", device] if device else []) + (["--break", broken] if broken else [])
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    late = threading.Event()
    timer = threading.Timer(timeout, lambda: (late.set(), process.kill()))
    timer.start()
    rest = []
    try:
        for line in process.stdout:
            try:
                result = json.loads(line)
            except ValueError:
                result = None
            if isinstance(result, dict):
                on_line(result)
            elif line.strip():
                rest.append(line.strip())
        code = process.wait()
    finally:
        timer.cancel()
        if process.poll() is None:
            process.kill()
    if late.is_set():
        return f"stopped after {timeout} s without an end"
    return "" if code == 0 else f"ended with code {code}: " + " | ".join(rest[-2:])


def choose(devices, wanted, write):
    """The device to test: the wanted one, or the first graphics card that opens."""
    cards = [d for d in devices if d.get("type", 0) & 4] or [{"id": "gpu"}]
    cards.sort(key=lambda d: "nvidia" in (d.get("name", "") + d.get("version", "")).lower())
    for device in [wanted] if wanted else [d["id"] for d in cards]:
        opened = []
        problem = child("open", device, None, lambda r: opened.append(r["opened"]) if "opened" in r else None)
        if opened and not problem:
            o = opened[0]
            write(f"Tested device: {o['name']}, driver {o['driver']} ({o['platform_index']}:{o['device_index']}{', a processor' if o['is_cpu'] == 'true' else ''}), 16-bit storage in {o['f16s']}")
            return f"{o['platform_index']}:{o['device_index']}"
        write(f"TurboLBM did not open {device}: {problem}")
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", help='"<platform>:<device>" from the list that the script prints, or "cpu"')
    parser.add_argument("--out", default="turbolbm_card_report.txt")
    parser.add_argument("--break", dest="break_", choices=("viscosity",), help="run with a wrong viscosity, to see the checks fail")
    parser.add_argument("--group", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.group == "list":
        return list_devices()
    if args.group == "open":
        return Checks(args).opened()
    if args.group:
        return GROUPS[args.group](Checks(args))

    clean, start = cleaner(), time.time()
    with open(args.out, "w", encoding="ascii", newline="\n") as report:
        def write(text, screen=True):
            report.write(clean(text) + "\n")
            report.flush()
            if screen:
                print(clean(text), flush=True)

        devices, package = [], {}
        problem = child("list", None, None, lambda r: devices.append(r["device"]) if "device" in r else package.update(r))
        write(f"TurboLBM {package.get('turbolbm', '?')}, Python {platform.python_version()}, numpy {np.__version__}, {platform.system()} {platform.release()} {platform.machine()}")
        if args.break_:
            write("BROKEN ON PURPOSE: the viscosity is 5 % too large, so checks have to fail.")
        for device in devices:
            for line in describe(device):
                write(line)
        if problem:
            write(f"The list of devices is not complete: {problem}")
        if not package.get("amr"):
            write("VERDICT: NOT TESTED, this turbolbm has no sim.amr or cannot be imported")
            return 2
        device = choose(devices, args.device, write)
        if device is None:
            write("VERDICT: NOT TESTED, no device was opened")
            return 2

        count = {True: 0, False: 0}

        def result(r):
            if "note" in r:
                write("note  " + r["note"])
            elif "numbers" in r:
                write(f"      {r['numbers'][0]}: " + " ".join(f"{v:.6f}" for v in r["numbers"][1]), screen=False)
            elif "check" in r:
                count[r["ok"]] += 1
                write(("PASS  " if r["ok"] else "FAIL  ") + r["check"] + (f"  {r['value']:.3g} (limit {r['limit']:g})" if "value" in r else f"  {r['error']}"))

        for group in GROUPS:
            t = time.time()
            problem = child(group, device, args.break_, result)
            if problem:
                result({"check": f"{group}: ran to its end", "ok": False, "error": problem})
            write(f"      {group}: {time.time() - t:.0f} s")
        write(f"VERDICT: {'PASS' if count[False] == 0 else 'FAIL'}, {count[True]} checks passed, {count[False]} failed, {time.time() - start:.0f} s")
    print(f"Please send back {args.out}")
    return 0 if count[False] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
