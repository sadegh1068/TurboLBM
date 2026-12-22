"""Rising bubble in two dimensions: test cases 1 (density ratio 10) and 2 (density ratio 1000) of Hysing et al.

Reference: S. Hysing et al., Int. J. Numer. Methods Fluids 60, 1259-1288 (2009), doi 10.1002/fld.1934.
Domain 1 x 2, bubble of radius 0.25 at (0.5, 0.5), no-slip bottom and top. The reference has free-slip sides; here they are periodic, which is the same for the mirror-symmetric flow.
D2Q9 phase-field model (conservative Allen-Cahn). --n cells per unit length, interface width --xi cells (the input surface tension is corrected for the sampled interface profile), --u lattice velocity of sqrt(2 r0 g).
"""
import numpy as np

from phasecommon import balanced_start, contour_length, tension_factor
from vcommon import Clock, Frames, host, numbers, setup, write

CASES = {1: dict(rho=(1000.0, 100.0), mu=(10.0, 1.0), g=0.98, sigma=24.5), 2: dict(rho=(1000.0, 1.0), mu=(10.0, 0.1), g=0.98, sigma=1.96)}

def run(lb, a, case, N):
    p = CASES[case]
    (r1, r2), (m1, m2) = p["rho"], p["mu"]
    Ug = np.sqrt(2 * 0.25 * p["g"])
    dt = a.u / Ug / N
    nu = [m / r * dt * N * N for m, r in ((m1, r1), (m2, r2))]
    sigma = p["sigma"] / r1 * dt * dt * N ** 3 / tension_factor(a.xi)
    g = p["g"] * dt * dt * N
    mobility = a.u * a.xi / a.pe
    sim = lb.Simulation(shape=(N, 2 * N + 2), lattice="D2Q9", devices=a.device,
                        modules=[lb.PhaseField(rho_light=r2 / r1, rho_heavy=1.0, nu_light=nu[1], nu_heavy=nu[0], sigma=sigma, xi=a.xi, mobility=mobility, gravity=(0, 0, 0))])
    sim.boundary("x-", lb.Periodic())
    sim.boundary("x+", lb.Periodic())
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    xc, yc, R = N / 2 - 0.5, 0.5 * N + 0.5, 0.25 * N
    sim.init("phi", f"0.5*(1 + tanh(2*(sqrt((x - {xc})*(x - {xc}) + (y - {yc})*(y - {yc})) - {R})/{a.xi}))")
    clock, rows, y = Clock(), [], np.arange(2 * N) + 0.5
    fr = Frames(a.frames if N == numbers(a.n, int)[-1] else None, f"bubble_case{case}", N=N)
    t0 = balanced_start(sim, g, 2 * N)
    for n in range(int(np.ceil((sim.time - t0) * dt * 200)), int(round(a.time * 200)) + 1):
        sim.run(max(0, int(round(t0 + n / 200 / dt)) - sim.time))
        phi, u = host(sim, "phi")[:, 1:-1], host(sim, "u")[:, 1:-1]
        gas = np.clip(1.5 - 2 * phi, 0, 1)
        area = gas.sum()
        rows.append([(sim.time - t0) * dt, 2 * np.pi * np.sqrt(area / np.pi) / contour_length(phi), (gas * y[None]).sum() / area / N, (gas * u[..., 1]).sum() / area * dt ** -1 / N, area / N ** 2])
        if n % 2 == 0:
            fr.add((sim.time - t0) * dt, phi=phi, u=u * (1 / dt / N))
    fr.save()
    q = np.array(rows)
    kc, kv = int(np.argmin(q[:, 1])), int(np.argmax(q[:, 3]))
    print(f"case {case}, N {N}: nu {nu[0]:.4f} {nu[1]:.4f}, sigma {sigma:.2e}, circularity {q[kc, 1]:.4f} at {q[kc, 0]:.3f}, v_max {q[kv, 3]:.4f} at {q[kv, 0]:.3f}, y_c(3) {q[-1, 2]:.4f}, area change {q[-1, 4] / q[0, 4] - 1:+.1e}, {clock}", flush=True)
    write(a.out / f"rising_bubble_case{case}_n{N}.csv", ["t", "circularity", "y_c", "v_c", "area"], rows, f"rising bubble case {case}, {N} cells per unit length, xi = {a.xi} cells")
    return [case, N, q[kc, 1], q[kc, 0], q[kv, 3], q[kv, 0], q[-1, 2]]

def main():
    lb, a = setup(__doc__, cases="1,2", n="128,256,512", u=0.005, xi=4.0, pe=4.0, time=3.0)
    if a.quick:
        a.cases, a.n, a.time = "1", "48", 0.5
    write(a.out / "rising_bubble.csv", ["case", "N", "min_circularity", "t_min_circularity", "v_max", "t_v_max", "y_c_at_3"], [run(lb, a, c, N) for c in numbers(a.cases, int) for N in numbers(a.n, int)])

if __name__ == "__main__":
    main()
