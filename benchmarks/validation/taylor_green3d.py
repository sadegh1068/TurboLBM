"""Transition and decay of the 3D Taylor-Green vortex at Re = 1600.

References: W. M. van Rees, A. Leonard, D. I. Pullin, P. Koumoutsakos, J. Comput. Phys. 230, 2794-2805 (2011), doi 10.1016/j.jcp.2010.11.031;
M. E. Brachet et al., J. Fluid Mech. 130, 411-452 (1983), doi 10.1017/S0022112083001159.
Periodic cube of N^3 cells, L = N / (2 pi), Re = U L / nu, no subgrid model. The dissipation rate is -dE/dt of the volume-averaged kinetic energy; the enstrophy is evaluated spectrally.
"""
import numpy as np
from scipy import fft

from vcommon import Clock, Frames, numbers, setup, write

def energy(u):
    return 0.5 * sum(float(np.einsum("ijk,ijk->", u[..., c], u[..., c], dtype=np.float64)) for c in range(3)) / u[..., 0].size

def enstrophy(u, L):
    """Volume average of |curl u|^2 / 2 of a solenoidal field from its Fourier modes (in units of (U / L)^2 when u is in units of U)."""
    N = u.shape[0]
    k, kz = fft.fftfreq(N, 1.0 / N).astype(np.float32), np.arange(N // 2 + 1, dtype=np.float32)
    k2 = k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2
    weight = np.full(N // 2 + 1, 2.0)
    weight[0] = weight[-1] = 1.0
    total = 0.0
    for c in range(3):
        f = fft.rfftn(np.ascontiguousarray(u[..., c]), workers=8)
        total += float((((f.real ** 2 + f.imag ** 2) * k2).sum((0, 1), dtype=np.float64) * weight).sum())
    return 0.5 * total / float(N) ** 6

def octant(u, L):
    """Q-criterion and vorticity magnitude in the octant [0, pi]^3 (the rest follows by symmetry), in units of (U / L)^2 and U / L."""
    m = u.shape[0] // 2 + 2
    v = np.take(np.take(np.take(u, range(-1, m - 1), 0, mode="wrap"), range(-1, m - 1), 1, mode="wrap"), range(-1, m - 1), 2, mode="wrap")
    g = [[(np.roll(v[..., i], -1, j) - np.roll(v[..., i], 1, j))[1:-1, 1:-1, 1:-1] * (0.5 * L) for j in range(3)] for i in range(3)]
    q = -0.5 * sum(g[i][j] * g[j][i] for i in range(3) for j in range(3))
    w = np.sqrt((g[2][1] - g[1][2]) ** 2 + (g[0][2] - g[2][0]) ** 2 + (g[1][0] - g[0][1]) ** 2)
    return q, w

def run(lb, a, N):
    L, U = N / (2 * np.pi), a.u
    size = {"D3Q19": 19, "D3Q27": 27}[a.lattice] * (4 if a.storage == "f32" else 2) * N ** 3
    blocks = 1 if size < 1.9e9 else next(b for b in range(2, 9) if N % b == 0 and size / b < 1.9e9)
    col = {"cumulant": lb.Cumulant, "trt": lb.TRT}[a.collision](viscosity=U * L / a.re)
    sim = lb.Simulation(shape=(N, N, N), lattice=a.lattice, collision=col, storage=a.storage, devices=a.device, blocks=(blocks, 1, 1))
    s, X, Y, Z = 2 * np.pi / N, *(f"({2 * np.pi / N}*({c} + 0.5))" for c in "xyz")
    sim.init("u", f"{U}*sin({X})*cos({Y})*cos({Z}), -{U}*cos({X})*sin({Y})*cos({Z}), 0")
    sim.init("rho", f"1 + {3 * U * U / 16}*(cos(2*{X}) + cos(2*{Y}))*(cos(2*{Z}) + 2)")
    unit, clock, rows, film = L / U, Clock(), [], a.frames if N in numbers(a.film) else None
    fr = Frames(film, f"tgv_n{N}", stream=True, N=N)
    wall = 0.0
    for n in range(int(round(a.time / 0.1)) + 1):
        if n:
            sim.run(int(round(n * 0.1 * unit)) - sim.time)
        u = np.asarray(sim.fields["u"].host()) / np.float32(U)
        rows.append([sim.time / unit, energy(u), enstrophy(u, L) if n % 5 == 0 else np.nan])
        if film:
            q, w = octant(u, L)
            fr.add(sim.time / unit, q=q, w=w)
    fr.save()
    q = np.array(rows)
    diss = -np.gradient(q[:, 1], q[:, 0])
    k = int(np.argmax(diss))
    print(f"N {N} {a.lattice} {a.collision} {a.storage}: peak dissipation {diss[k]:.6f} at t = {q[k, 0]:.2f}, {sim.time} steps, {clock}", flush=True)
    write(a.out / f"taylor_green3d_n{N}.csv", ["t", "E", "dissipation", "enstrophy", "enstrophy_dissipation"], [[t, e, d, o, 2 * o / a.re] for (t, e, o), d in zip(rows, diss)],
          f"3D Taylor-Green vortex Re = {a.re:g}, {N}^3 cells, {a.lattice}, {a.collision}, {a.storage}, U = {U}; units U and L")

def main():
    lb, a = setup(__doc__, n="128,256,384", re=1600.0, u=0.0577, lattice="D3Q27", collision="cumulant", storage="f32", time=20.0, film="")
    if a.quick:
        a.n, a.time = "32", 3.0
    for N in numbers(a.n, int):
        run(lb, a, N)

if __name__ == "__main__":
    main()
