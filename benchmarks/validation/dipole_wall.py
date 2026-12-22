"""Normal collision of a vortex dipole with a no-slip wall, Re = 625 to 5000.

Reference: H. J. H. Clercx, C.-H. Bruneau, Computers & Fluids 35, 245-279 (2006), doi 10.1016/j.compfluid.2004.11.009.
Square box of half-width W = 1 with no-slip walls. Two shielded monopoles w = +-w_e (1 - (r/r0)^2) exp(-(r/r0)^2), r0 = 0.1, at (0, +-0.1), w_e = 299.528385375226 (total kinetic energy E = 2). Re = U W / nu with U = 1.
E = 1/2 integral of u^2, Omega = 1/2 integral of w^2. D2Q9, TRT; --scale is the lattice velocity of U = 1 (the dipole moves at about 11 U). The initial pressure solves the Poisson equation of the initial velocity (fitted by Gaussians, because initial values are given as expressions).
"""
import numpy as np

from vcommon import Clock, Frames, host, numbers, setup, write

WE, R0 = 299.528385375226, 0.1
POLES = ((0.1, 1.0), (-0.1, -1.0))

def velocity(x, y):
    """Velocity of the two monopoles: v_theta = w_e r / 2 exp(-(r / r0)^2)."""
    u, v = np.zeros_like(x), np.zeros_like(x)
    for y0, s in POLES:
        g = 0.5 * s * WE * np.exp(-(x * x + (y - y0) ** 2) / R0 ** 2)
        u, v = u - g * (y - y0), v + g * x
    return u, v

def pressure_fit(n=512, spacing=0.06, width=0.075):
    """Coefficients and centres of Gaussians fitted to the pressure p (p = 0 far away) of the initial velocity field."""
    x1 = (np.arange(n) - n / 2) * (2.0 / n)
    x, y = np.meshgrid(x1, x1, indexing="ij")
    u, v = velocity(x, y)
    k = 2 * np.pi * np.fft.fftfreq(n, 2.0 / n)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    k2 = kx ** 2 + ky ** 2
    k2[0, 0] = 1.0
    f = np.fft.fft2
    ph = -(kx * kx * f(u * u) + 2 * kx * ky * f(u * v) + ky * ky * f(v * v)) / k2
    ph[0, 0] = 0.0
    p = np.fft.ifft2(ph).real
    p -= p[0, 0]
    c = np.arange(-0.36, 0.361, spacing)
    centres = [(a, b) for a in c for b in c if a * a + b * b < 0.4 ** 2]
    near = (np.abs(x) < 0.6) & (np.abs(y) < 0.6)
    A = np.stack([np.exp(-((x[near] - a) ** 2 + (y[near] - b) ** 2) / width ** 2) for a, b in centres], 1)
    coef, *_ = np.linalg.lstsq(A, p[near], rcond=None)
    err = np.abs(A @ coef - p[near]).max() / np.abs(p).max()
    return coef, centres, width, err

def vorticity(u, h):
    """dv/dx - du/dy by fourth-order differences; in the two cells next to a wall from the velocity 0 on the wall (half a cell outside) and four cells."""
    nodes = np.array([0.0, 0.5, 1.5, 2.5, 3.5])
    near = [np.linalg.solve(nodes ** np.arange(5)[:, None], np.arange(5) * x ** np.maximum(np.arange(5) - 1.0, 0))[1:] for x in (0.5, 1.5)]
    def d(f):
        g = np.empty_like(f)
        g[2:-2] = (8 * (f[3:-1] - f[1:-3]) - f[4:] + f[:-4]) / 12
        for k, c in enumerate(near):
            g[k], g[-1 - k] = np.tensordot(c, f[:4], 1), -np.tensordot(c, f[:-5:-1], 1)
        return g / h
    return d(u[..., 1]) - d(u[..., 0].T).T

def run(lb, a, Re):
    N, U = a.n, a.scale
    h = 2.0 / N
    sim = lb.Simulation(shape=(N + 2, N + 2), lattice="D2Q9", collision=lb.TRT(viscosity=U / (h * Re)), devices=a.device)
    for f in ("x-", "x+", "y-", "y+"):
        sim.boundary(f, lb.Wall())
    X, Y = f"((x - {N / 2 + 0.5})*{h})", f"((y - {N / 2 + 0.5})*{h})"
    g = [f"{0.5 * s * WE * U}*exp(-({X}*{X} + ({Y} - {y0})*({Y} - {y0}))/{R0 * R0})" for y0, s in POLES]
    sim.init("u", " ".join(f"- ({e})*({Y} - {y0})" for e, (y0, _) in zip(g, POLES)) + ", " + " + ".join(f"({e})*{X}" for e in g))
    coef, centres, width, err = pressure_fit()
    sim.init("rho", "1 + " + " + ".join(f"({3 * U * U * c:.9e})*exp(-(({X} - ({p:.6g}))*({X} - ({p:.6g})) + ({Y} - ({q:.6g}))*({Y} - ({q:.6g})))/{width * width:.9g})" for c, (p, q) in zip(coef, centres)))
    unit, clock, rows = 1.0 / (h * U), Clock(), []
    fr = Frames(a.frames if Re in numbers(a.film) else None, f"dipole_re{Re:g}", Re=Re, N=N)
    st, n_out = max(1, N // 1024), int(round(a.time * 200))
    for n in range(n_out + 1):
        if n:
            sim.run(int(round(n * unit / 200)) - sim.time)
        u = host(sim, "u")[1:-1, 1:-1] / U
        w = vorticity(u, h)
        rows.append([sim.time / unit, 0.5 * (u ** 2).sum() * h * h, 0.5 * (w ** 2).sum() * h * h])
        fr.add(sim.time / unit, w=w[::st, ::st])
    fr.save()
    q = np.array(rows)
    late = q[q[:, 0] > 0.2]
    k = [i for i in range(1, len(late) - 1) if late[i, 2] > late[i - 1, 2] and late[i, 2] >= late[i + 1, 2]]
    peaks = [k[0], max((i for i in k if late[i, 0] > late[k[0], 0] + 0.15), key=lambda i: late[i, 2], default=k[0])]
    peaks = [(late[i, 0], late[i, 2]) for i in peaks]
    print(f"Re {Re:g}: N {N}, pressure fit error {err:.1e}, E0 {q[0, 1]:.4f}, Omega0 {q[0, 2]:.1f}, peaks " + ", ".join(f"{o:.1f} at {t:.4f}" for t, o in peaks) + f", {clock}", flush=True)
    write(a.out / f"dipole_wall_re{Re:g}.csv", ["t", "E", "Omega"], rows, f"normal dipole-wall collision Re = {Re:g}, {N}^2 cells")
    return [Re, N, *peaks[0], *peaks[1]]

def main():
    lb, a = setup(__doc__, re="625,1250,2500,5000", n=2048, scale=0.006, time=2.0, film="")
    if a.quick:
        a.re, a.n, a.time, a.scale = "625", 256, 0.6, 0.01
    write(a.out / "dipole_wall.csv", ["Re", "N", "t1", "Omega1", "t2", "Omega2"], [run(lb, a, Re) for Re in numbers(a.re)], "first and second maximum of the enstrophy")

if __name__ == "__main__":
    main()
