import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]

def build_dir():
    env = os.environ.get("TURBOLBM_BUILD_DIR")
    if env:
        return Path(env)
    for c in (ROOT / "build" / "dev", ROOT / "build" / "clang"):
        if c.is_dir():
            return c
    return ROOT / "build" / "dev"

def out_dir(name):
    d = build_dir() / "test-output" / "m4_10_py" / name
    d.mkdir(parents=True, exist_ok=True)
    return d

def counter(c, name):
    return c[name] if isinstance(c, dict) else getattr(c, name)

def thermal_sim(lb, device, shape=(16, 12, 1), tau=0.8, T_hot=1.5, blocks=(1, 1, 1), **thermal):
    sim = lb.Simulation(shape=shape, lattice="D2Q9", collision=lb.SRT(viscosity=0.1), storage="f32", devices=device, blocks=blocks, health=False,
                        modules=[lb.Thermal(tau=tau, **thermal)])
    sim.boundary("y-", lb.Wall(temperature=T_hot))
    sim.boundary("y+", lb.Wall())
    sim.init("T", "1.0")
    return sim

def slab_t5(lb, device, kind, steps_hint=800, W=20, N=128, U=0.05, tau=0.8, T_w=1.3, blocks=(1, 1, 1)):
    sim = lb.Simulation(shape=(N, 1, 1), lattice="D2Q9", collision=lb.SRT(viscosity=0.1), storage="f32", devices=device, blocks=blocks, health=False,
                        modules=[lb.Thermal(tau=tau, beta=0.0, T0=1.0, T_ref=1.0)])
    sim.init("rho", "1.0")
    sim.init("u", f"{U}, 0")
    sim.init("T", "1.0+0.1*sin(2*pi*x/Nx)" if kind == "heat" else f"{T_w}")
    body = lb.Box((0.0, 0.0, 0.0), (W - 0.01, 0.99, 0.99))
    times = (-1.0, float(steps_hint) + 1.0)
    positions = ((10.5 - U, 0.0, 0.0), (10.5 + U * (steps_hint + 1), 0.0, 0.0))
    motion = lb.Motion(position=(times, positions), threshold=0.01)
    temperature = T_w if kind == "fixed" else None
    sim.geometry.add(body, kind="moving_wall", motion=motion, temperature=temperature)
    return sim

def slab_mask(t, N=128, W=20, U=0.05):
    x = np.arange(N, dtype=np.float64)
    d = (x - (10.5 + U * t)) % N
    return d < W

def counters_tuple(c):
    return (tuple(int(v) for v in counter(c, "lost_count")), tuple(float(v) for v in counter(c, "lost_force")), int(counter(c, "next_id")))
