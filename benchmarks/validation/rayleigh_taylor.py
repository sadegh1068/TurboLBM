"""Rayleigh-Taylor instability of a single mode at Atwood number 0.5.

References: X. He, S. Chen, R. Zhang, J. Comput. Phys. 152, 642-663 (1999), doi 10.1006/jcph.1999.6257;
J.-L. Guermond, L. Quartapelle, J. Comput. Phys. 165, 167-188 (2000), doi 10.1006/jcph.2000.6609;
H. Ding, P. D. M. Spelt, C. Shu, J. Comput. Phys. 226, 2078-2095 (2007), doi 10.1016/j.jcp.2007.06.028.
Domain W x 4 W, heavy fluid on top, interface y = 2 W + 0.1 W cos(2 pi x / W), periodic sides, no-slip bottom and top, no surface tension.
Cases he256 and he2048: equal kinematic viscosities, Re = W sqrt(g W) / nu (He et al.). Case gq1000: equal dynamic viscosities, rho_light W sqrt(g W) / mu = 1000 (Guermond and Quartapelle), the same flow as Re = 3000 of Ding et al., who use the heavy density.
"""
import numpy as np

from phasecommon import balanced_start, crossing
from vcommon import Clock, Frames, host, setup, write

CASES = {"he256": (256.0, 256.0), "he2048": (2048.0, 2048.0), "gq1000": (3000.0, 1000.0)}

def run(lb, a, case):
    N, U = a.n, a.u
    g, (nu_heavy, nu_light) = U * U / N, (U * N / Re for Re in CASES[case])
    sim = lb.Simulation(shape=(N, 4 * N + 2), lattice="D2Q9", devices=a.device,
                        modules=[lb.PhaseField(rho_light=1.0 / 3.0, rho_heavy=1.0, nu_light=nu_light, nu_heavy=nu_heavy, sigma=a.sigma, xi=a.xi, mobility=U * a.xi / a.pe, gravity=(0, 0, 0))])
    sim.boundary("x-", lb.Periodic())
    sim.boundary("x+", lb.Periodic())
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.init("phi", f"0.5*(1 + tanh(2*(y - 0.5 - {2 * N} - {0.1 * N}*cos(2*pi*(x + 0.5)/{N}))/{a.xi}))")
    unit, clock, rows, n = np.sqrt(N / g), Clock(), [], 0
    fr = Frames(a.frames, f"rayleigh_taylor_{case}", N=N)
    t0 = balanced_start(sim, g, 4 * N)
    n = int(np.ceil((sim.time - t0) / unit * 50))
    while True:
        sim.run(max(0, int(round(t0 + n / 50 * unit)) - sim.time))
        phi = host(sim, "phi")[:, 1:-1]
        t = (sim.time - t0) / unit
        crest, trough = 0.5 * (phi[0] + phi[-1]), 0.5 * (phi[N // 2 - 1] + phi[N // 2])
        rows.append([t, t * np.sqrt(0.5), (crossing(crest, last=True) + 0.5) / N, (crossing(trough) + 0.5) / N, phi.mean()])
        fr.add(t, phi=phi)
        n += 1
        if n / 50 > a.time or min(rows[-1][2], rows[-1][3]) < 0.05:
            break
    fr.save()
    q = np.array(rows)
    print(f"{case}: N {N}, fronts at the end (t = {q[-1, 0]:.2f}) {q[-1, 2]:.3f} {q[-1, 3]:.3f}, phi change {q[-1, 4] / q[0, 4] - 1:+.1e}, {clock}", flush=True)
    write(a.out / f"rayleigh_taylor_{case}.csv", ["t_sqrt_g_over_W", "t_sqrt_At_g_over_W", "y_front_at_crest", "y_front_at_trough", "mean_phi"], rows, f"Rayleigh-Taylor, Atwood 0.5, case {case}, W = {N} cells; y in units of W from the bottom; the perturbation is highest at x = 0 (crest: light fluid rises) and lowest at x = W / 2 (trough: heavy fluid falls)")

def main():
    lb, a = setup(__doc__, cases="he256,he2048,gq1000", n=512, u=0.02, xi=4.0, pe=4.0, sigma=1e-7, time=5.0)
    if a.quick:
        a.cases, a.n, a.time = "gq1000", 48, 1.0
    for case in a.cases.split(","):
        run(lb, a, case)

if __name__ == "__main__":
    main()
