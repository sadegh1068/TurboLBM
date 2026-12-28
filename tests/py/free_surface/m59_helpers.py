import numpy as np
import pytest

def refused(fn):
    try:
        fn()
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    return None

def world(lb, device, shape=(16, 12, 12), blocks=(1, 1, 1), gravity=True, sigma=0.01, curvature=False, fill=True, modules=None, centre=(7.5, 5.5, 5.0), radius=3.5, all_periodic=False, **kw):
    if modules is None:
        modules = [lb.FreeSurface(sigma=sigma, curvature=curvature)]
    sim = lb.Simulation(shape=shape, lattice="D3Q19", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device, blocks=blocks, modules=modules, **kw)
    for f in ("x-", "x+", "y-", "y+"):
        sim.boundary(f, lb.Periodic())
    for f in ("z-", "z+"):
        sim.boundary(f, lb.Periodic() if all_periodic else lb.Wall())
    if gravity:
        sim.add(lb.BodyForce((0.0, 0.0, -1e-4) if gravity is True else gravity))
    if fill:
        sim.fill(lb.Sphere(centre, radius))
    return sim

def state(sim):
    return {n: sim.fields[n].host() for n in ("fill_level", "mass", "excess_mass")}

def same_state(a, b):
    return all(np.array_equal(a[k], b[k]) for k in a)

def phase_of(sim):
    return np.asarray(sim.fields["phase"].host())

def inv1_holds(phase):
    F, G = phase == 1, phase == 3
    nz = phase.shape[2]
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                a = abs(dx) + abs(dy) + abs(dz)
                if a in (0, 3):
                    continue
                g = np.roll(np.roll(G, -dx, axis=0), -dy, axis=1)
                if dz == 1:
                    g = np.concatenate([g[:, :, 1:], np.zeros_like(g[:, :, :1])], axis=2)
                elif dz == -1:
                    g = np.concatenate([np.zeros_like(g[:, :, :1]), g[:, :, :-1]], axis=2)
                if np.any(F & g):
                    return False
    return True

def plane_volume_reference(d, n):
    a = np.sort(np.abs(np.asarray(n, dtype=float)))
    S = a.sum()
    al = d + S / 2.0
    if al <= 0:
        return 0.0
    if al >= S:
        return 1.0
    a1, a2, a3 = a
    if a1 > 1e-7:
        tot = 0.0
        for v in np.ndindex(2, 2, 2):
            t = al - (a1 * v[0] + a2 * v[1] + a3 * v[2])
            tot += (-1) ** sum(v) * max(t, 0.0) ** 3
        return tot / (6 * a1 * a2 * a3)
    if a2 > 1e-7:
        tot = 0.0
        for v in np.ndindex(2, 2):
            t = al - (a2 * v[0] + a3 * v[1])
            tot += (-1) ** sum(v) * max(t, 0.0) ** 2
        return tot / (2 * a2 * a3)
    return min(max(al / a3, 0.0), 1.0)

def snap(f):
    g = np.array(f, dtype=float)
    g[g >= 1 - 1e-6] = 1.0
    g[g <= 1e-6] = 0.0
    return g

def sphere_phi_reference(shape, centre, radius, kmin=1, kmax=None):
    kmax = shape[2] - 1 if kmax is None else kmax
    out = np.zeros(shape)
    c = np.asarray(centre, dtype=float)
    for i in range(shape[0]):
        for j in range(shape[1]):
            for k in range(kmin, kmax):
                p = np.array([i, j, k], dtype=float) - c
                r = np.linalg.norm(p)
                s = r - radius
                out[i, j, k] = 1.0 if s <= -1.5 else 0.0 if s >= 1.5 else plane_volume_reference(-s, p / r)
    return snap(out)

def cylinder_z_phi_reference(shape, centre_xy, radius):
    out = np.zeros(shape)
    for i in range(shape[0]):
        for j in range(shape[1]):
            p = np.array([i - centre_xy[0], j - centre_xy[1]], dtype=float)
            r = np.linalg.norm(p)
            s = r - radius
            out[i, j, :] = 1.0 if s <= -1.5 else 0.0 if s >= 1.5 else plane_volume_reference(-s, (p[0] / r, p[1] / r, 0.0))
    return snap(out)

def box_phi_reference(shape, lo, hi):
    ax = []
    for a in range(3):
        x = np.arange(shape[a], dtype=float)
        ax.append(np.clip(np.minimum(hi[a], x + 0.5) - np.maximum(lo[a], x - 0.5), 0.0, 1.0))
    return ax[0][:, None, None] * ax[1][None, :, None] * ax[2][None, None, :]

def require(lb, name):
    if not hasattr(lb, name):
        pytest.skip(f"lb.{name} does not exist in this tree (thermal flow and particles)")
    return getattr(lb, name)
