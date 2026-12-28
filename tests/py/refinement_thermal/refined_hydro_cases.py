import hashlib

import numpy as np

VX = dict(Nx=64, Ny=64, nu=0.04, U0=0.05, beta=0.02, rc=6.0, xc=18.0, yc=32.0, lo=(24, 16), hi=(48, 48))
STEPS = 64

def digest_of(sim):
    out = {}
    for name in ("rho", "u"):
        h = hashlib.sha256()
        for info in sim.patches:
            a = np.ascontiguousarray(np.asarray(sim.field(name, patch=info["index"]), dtype="<f4"))
            h.update(a.tobytes())
        out[name] = h.hexdigest()
    return out

def run_vortex(lb, dev):
    dx_ = "((x - xc) / rc)"
    dy_ = "((y - yc) / rc)"
    g = f"exp(-0.5 * ({dx_} * {dx_} + {dy_} * {dy_}))"
    u = f"U0 - beta * {dy_} * {g}, beta * {dx_} * {g}"
    rho = f"1.0 - 1.5 * beta * beta * exp(-({dx_} * {dx_} + {dy_} * {dy_}))"
    consts = {k: VX[k] for k in ("U0", "beta", "rc", "xc", "yc")}
    sim = lb.Simulation(shape=(VX["Nx"], VX["Ny"]), lattice="D2Q9", collision=lb.Regularised(viscosity=VX["nu"], sigma=0.9), storage="f32", devices=dev)
    sim.init("u", u, **consts)
    sim.init("rho", rho, **consts)
    sim.add_refinement(VX["lo"], VX["hi"])
    sim.run(STEPS)
    return digest_of(sim)

def run_channel(lb, dev):
    nu, u_max, H = 0.1, 0.03, 14
    fx = 8.0 * nu * u_max / (H * H)
    sim = lb.Simulation(shape=(24, 16, 16), lattice="D3Q19", collision=lb.TRT(viscosity=nu), storage="f32", devices=dev)
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.add(lb.BodyForce((fx, 0.0, 0.0)))
    sim.add_refinement((6, 3, 4), (18, 13, 12))
    sim.run(STEPS)
    return digest_of(sim)

CASES = {"vortex": run_vortex, "channel": run_channel}

def run_all(lb, dev):
    return {name: fn(lb, dev) for name, fn in CASES.items()}
