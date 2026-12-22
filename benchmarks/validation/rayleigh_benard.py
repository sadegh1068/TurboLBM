"""Two-dimensional Rayleigh-Benard convection between no-slip walls, periodic sides.

Part 1 (onset, Pr = 0.71, wavelength 2 pi / 3.117 plate distances): growth rate of a small roll for Ra = 1500 to 2000 and the critical Rayleigh number.
Part 2 (steady rolls, same width): Nusselt number for Ra = 2000 to 50000.
Part 3 (turbulent, Pr = 1, width 2): Nusselt number for Ra = 1e7 and 1e8.
The disturbance of part 1 is 1 % of the temperature difference: with 0.1 % on a fine grid its change per step is lost in the rounding of 32-bit numbers near the critical point.
References: R. M. Clever, F. H. Busse, J. Fluid Mech. 65, 625-645 (1974), doi 10.1017/S0022112074001571;
linear stability limit Ra_c = 1707.76 (S. Chandrasekhar, Hydrodynamic and Hydromagnetic Stability, 1961);
H. Johnston, C. R. Doering, Phys. Rev. Lett. 102, 064501 (2009), doi 10.1103/PhysRevLett.102.064501 (fixed plate temperatures, width 2, periodic, Pr = 1).
"""
import numpy as np
from scipy.linalg import eigvals

from vcommon import Clock, Frames, host, numbers, setup, write

def build(lb, a, Ra, Pr, H, W, U):
    nu = U * H * np.sqrt(Pr / Ra)
    alpha, g = nu / Pr, U * U / H
    sim = lb.Simulation(shape=(W, H + 2), lattice="D2Q9", collision=lb.TRT(viscosity=nu), devices=a.device,
                        modules=[lb.Thermal(alpha=alpha, beta=1.0, gravity=(0, -g, 0), T0=0.0, T_ref=0.0)])
    sim.boundary("x-", lb.Periodic())
    sim.boundary("x+", lb.Periodic())
    sim.boundary("y-", lb.Wall(temperature=0.5))
    sim.boundary("y+", lb.Wall(temperature=-0.5))
    return sim, alpha

def nusselt(T, v, alpha, H):
    """Volume average 1 + <v T> H / (alpha dT), dT = 1."""
    return 1.0 + float((v * T).mean()) * H / alpha

def linear_growth(Ra, Pr, k, n=40):
    """Largest growth rate (alpha / H^2) of the linearised equations between no-slip plates of fixed temperature, by Chebyshev collocation."""
    x, c = np.cos(np.pi * np.arange(n + 1) / n), np.r_[2, np.ones(n - 1), 2] * (-1.0) ** np.arange(n + 1)
    D = np.outer(c, 1 / c) / (x[:, None] - x[None] + np.eye(n + 1))
    D = 2 * (D - np.diag(D.sum(1)))
    I, m = np.eye(n + 1), n + 1
    L, A, B = D @ D - k * k * I, np.zeros((2 * m, 2 * m)), np.zeros((2 * m, 2 * m))
    A[:m, :m], A[:m, m:], A[m:, :m], A[m:, m:], B[:m, :m], B[m:, m:] = Pr * L @ L, -Pr * Ra * k * k * I, I, L, L, I
    for row, v in ((0, np.r_[I[0], 0 * I[0]]), (1, np.r_[D[0], 0 * I[0]]), (m - 2, np.r_[D[-1], 0 * I[0]]), (m - 1, np.r_[I[-1], 0 * I[0]]), (m, np.r_[0 * I[0], I[0]]), (2 * m - 1, np.r_[0 * I[0], I[-1]])):
        A[row], B[row] = v, 0
    s = eigvals(A, B)
    return float(s[np.isfinite(s) & (np.abs(s) < 1e5)].real.max())

def onset(lb, a, Ra):
    H, W = a.h_onset, int(round(2 * np.pi / 3.117 * a.h_onset))
    sim, alpha = build(lb, a, Ra, 0.71, H, W, a.u)
    sim.init("T", f"0.5 - (y - 0.5)/{H} + 0.01*cos(2*pi*x/{W})*sin(pi*(y - 0.5)/{H})")
    roll = np.cos(2 * np.pi * np.arange(W) / W)[:, None] * np.sin(np.pi * (np.arange(H) + 0.5) / H)[None]
    unit, q = H * H / alpha, []
    for t in np.linspace(0.2, 0.6, 9):
        sim.run(int(t * unit) - sim.time)
        q.append([sim.time / unit, abs((host(sim, "u")[:, 1:-1, 1] * roll).mean())])
    q = np.array(q)
    r = [Ra, float(np.polyfit(q[:, 0], np.log(q[:, 1]), 1)[0]), linear_growth(Ra, 0.71, 2 * np.pi * H / W)]
    print(f"Ra {Ra:g}: {W}x{H}, growth rate {r[1]:+.4f} alpha/H^2, linear theory {r[2]:+.4f}", flush=True)
    return r

def steady(lb, a, Ra):
    H, W = a.h, int(round(2 * np.pi / 3.117 * a.h))
    sim, alpha = build(lb, a, Ra, 0.71, H, W, a.u)
    sim.init("T", f"0.5 - (y - 0.5)/{H} + 0.001*cos(2*pi*x/{W})*sin(pi*(y - 0.5)/{H})")
    unit, clock, prev = H * H / alpha, Clock(), None
    while True:
        T, u = host(sim, "T")[:, 1:-1], host(sim, "u")[:, 1:-1]
        Nu = nusselt(T, u[..., 1], alpha, H)
        if prev is not None and sim.time > 8 * unit and (abs(Nu - prev) < 3e-7 * Nu or sim.time > a.max_time * unit):
            break
        prev = Nu
        sim.run(int(0.1 * unit))
    print(f"Ra {Ra:g}: {W}x{H}, Nu {Nu:.4f}, t {sim.time / unit:.1f} H^2/alpha, {clock}", flush=True)
    return Nu

def turbulent(lb, a, Ra):
    H = a.h_turb if Ra > 5e7 else a.h_turb // 2
    W, U = 2 * H, a.u_turb
    sim, alpha = build(lb, a, Ra, 1.0, H, W, U)
    sim.init("T", f"0.5*exp(-(y - 0.5)/{0.02 * H}) - 0.5*exp(-({H + 0.5} - y)/{0.02 * H}) + 0.02*sin(2*pi*x/{W})*sin(pi*(y - 0.5)/{H}) + 0.02*cos(6*pi*x/{W} + 1)*sin(2*pi*(y - 0.5)/{H})")
    unit, clock, st, rows = H / U, Clock(), max(1, H // 512), []
    fr = Frames(a.frames if Ra in numbers(a.film) else None, f"rb_turb_ra{Ra:.0e}", Ra=Ra)
    for n in range(int(a.time_turb * 5) + 1):
        sim.run(int(round(n * 0.2 * unit)) - sim.time) if n else None
        T, u = host(sim, "T")[:, 1:-1], host(sim, "u")[:, 1:-1]
        qb, qt = -(-8 * 0.5 + 9 * T[:, 0] - T[:, 1]).mean() / 3 * H, -(8 * -0.5 - 9 * T[:, -1] + T[:, -2]).mean() / 3 * H
        rows.append([sim.time / unit, nusselt(T, u[..., 1], alpha, H), qb, qt])
        if n * 0.2 <= a.film_time:
            fr.add(sim.time / unit, T=T[::st, ::st])
    fr.save()
    q = np.array(rows)
    late = q[q[:, 0] > a.time_turb / 3]
    m = late[:, 1:].mean(0)
    print(f"Ra {Ra:.0e}: {W}x{H}, Nu volume {m[0]:.2f}, bottom {m[1]:.2f}, top {m[2]:.2f}, {clock}", flush=True)
    write(a.out / f"rayleigh_benard_ra{Ra:.0e}_history.csv", ["t_free_fall", "Nu_volume", "Nu_bottom", "Nu_top"], rows)
    return [Ra, *m]

def main():
    lb, a = setup(__doc__, ra_onset="1500,1600,1700,1720,1800,1900,2000", h_onset=64, ra="2000,2500,3000,4000,5000,7000,10000,20000,30000,50000", h=128, u=0.06, max_time=60.0, ra_turb="1e7,1e8", h_turb=768, u_turb=0.08, time_turb=200.0, film="", film_time=60.0)
    if a.quick:
        a.ra_onset, a.h_onset, a.ra, a.h, a.max_time, a.ra_turb = "1600,1700,1800", 32, "5000", 32, 6.0, ""
    if a.ra_onset:
        q = np.array([onset(lb, a, Ra) for Ra in numbers(a.ra_onset)])
        write(a.out / "rayleigh_benard_onset.csv", ["Ra", "growth_rate", "linear_theory"], q, f"growth rate of a small roll in alpha / H^2, Pr = 0.71, H = {a.h_onset} cells")
        critical = [float(np.polyval(np.polyfit(q[:, c], q[:, 0], 2), 0.0)) for c in (1, 2)]
        print(f"critical Rayleigh number (zero of the growth rate): {critical[0]:.2f}, same fit through the linear theory: {critical[1]:.2f}")
        write(a.out / "rayleigh_benard_critical.csv", ["quantity", "value"], [["Ra_c", critical[0]]])
    if a.ra:
        write(a.out / "rayleigh_benard.csv", ["Ra", "Nu"], [[Ra, steady(lb, a, Ra)] for Ra in numbers(a.ra)], f"2D rolls, Pr = 0.71, wavenumber 3.117, H = {a.h} cells")
    if a.ra_turb:
        write(a.out / "rayleigh_benard_turbulent.csv", ["Ra", "Nu_volume", "Nu_bottom", "Nu_top"], [turbulent(lb, a, Ra) for Ra in numbers(a.ra_turb)], "2D, Pr = 1, width 2 H, average over the last two thirds of the run")

if __name__ == "__main__":
    main()
