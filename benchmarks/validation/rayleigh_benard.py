"""Two-dimensional Rayleigh-Benard convection between no-slip walls, periodic sides.

Part 1 (steady rolls, Pr = 0.71, wavelength 2 pi / 3.117 plate distances): Nusselt number for Ra = 1500 to 50000 and the critical Rayleigh number.
Part 2 (turbulent, Pr = 1, width 2): Nusselt number for Ra = 1e7 and 1e8.
References: R. M. Clever, F. H. Busse, J. Fluid Mech. 65, 625-645 (1974), doi 10.1017/S0022112074001571;
linear stability limit Ra_c = 1707.76 (S. Chandrasekhar, Hydrodynamic and Hydromagnetic Stability, 1961);
H. Johnston, C. R. Doering, Phys. Rev. Lett. 102, 064501 (2009), doi 10.1103/PhysRevLett.102.064501 (fixed plate temperatures, width 2, periodic, Pr = 1).
"""
import numpy as np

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

def steady(lb, a, Ra):
    H, W = a.h, int(round(2 * np.pi / 3.117 * a.h))
    sim, alpha = build(lb, a, Ra, 0.71, H, W, a.u)
    sim.init("T", f"0.5 - (y - 0.5)/{H} + 0.001*cos(2*pi*x/{W})*sin(pi*(y - 0.5)/{H})")
    unit, clock, prev = H * H / alpha, Clock(), None
    amp = []
    while True:
        T, u = host(sim, "T")[:, 1:-1], host(sim, "u")[:, 1:-1]
        Nu = nusselt(T, u[..., 1], alpha, H)
        amp.append([sim.time / unit, np.sqrt((u ** 2).mean()) * H / alpha])
        if prev is not None and sim.time > 8 * unit and (abs(Nu - prev) < 3e-7 * Nu or sim.time > a.max_time * unit):
            break
        prev = Nu
        sim.run(int(0.1 * unit))
    q = np.array(amp)
    k = (q[:, 0] > 0.4) & (q[:, 0] < 1.3)
    rate = float(np.polyfit(q[k, 0], np.log(q[k, 1]), 1)[0])
    print(f"Ra {Ra:g}: {W}x{H}, Nu {Nu:.4f}, early growth rate {rate:+.4f} alpha/H^2, t {sim.time / unit:.1f} H^2/alpha, {clock}", flush=True)
    return Nu, rate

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
    lb, a = setup(__doc__, ra="1500,1700,1720,1800,2000,2500,3000,4000,5000,7000,10000,20000,30000,50000", h=128, u=0.06, max_time=60.0, ra_turb="1e7,1e8", h_turb=768, u_turb=0.08, time_turb=200.0, film="", film_time=60.0)
    if a.quick:
        a.ra, a.h, a.max_time, a.ra_turb = "5000", 32, 6.0, ""
    if a.ra:
        rows = [[Ra, *steady(lb, a, Ra)] for Ra in numbers(a.ra)]
        write(a.out / "rayleigh_benard.csv", ["Ra", "Nu", "growth_rate_alpha_over_H2"], rows, f"2D rolls, Pr = 0.71, wavenumber 3.117, H = {a.h} cells")
        q = np.array(rows)
        near = q[(q[:, 0] > 1400) & (q[:, 0] < 2100)]
        if len(near) > 2:
            p = np.polyfit(near[:, 2], near[:, 0], 2)
            print(f"critical Rayleigh number (zero of the growth rate): {p[-1]:.2f}")
            write(a.out / "rayleigh_benard_onset.csv", ["quantity", "value"], [["Ra_c", float(p[-1])]])
    if a.ra_turb:
        write(a.out / "rayleigh_benard_turbulent.csv", ["Ra", "Nu_volume", "Nu_bottom", "Nu_top"], [turbulent(lb, a, Ra) for Ra in numbers(a.ra_turb)], "2D, Pr = 1, width 2 H, average over the last two thirds of the run")

if __name__ == "__main__":
    main()
