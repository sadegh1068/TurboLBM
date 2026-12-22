"""Damped capillary wave between two fluids of equal kinematic viscosity.

Reference: A. Prosperetti, Phys. Fluids 24, 1217-1223 (1981), doi 10.1063/1.863522 (exact solution of the initial-value problem for small amplitudes).
One wavelength of N cells, height --aspect N, amplitude a0 = 0.01 N, density ratios --ratio, D2Q9 phase-field model, no gravity. The Laplace number of the heavy fluid sigma N / (rho nu^2) sets the damping. The input surface tension is corrected for the sampled interface profile.
"""
import numpy as np
from scipy.special import wofz

from phasecommon import tension_factor
from vcommon import Clock, Frames, host, numbers, setup, write

def prosperetti(t, a0, k, nu, sigma, rho1, rho2):
    """Amplitude a(t) for a(0) = a0 and zero initial velocity."""
    b = rho1 * rho2 / (rho1 + rho2) ** 2
    w0 = np.sqrt(sigma * k ** 3 / (rho1 + rho2))
    e = nu * k * k
    z = np.roots([1.0, -4 * b * np.sqrt(e), 2 * (1 - 6 * b) * e, 4 * (1 - 3 * b) * e ** 1.5, (1 - 4 * b) * e * e + w0 * w0]).astype(complex)
    t = np.asarray(t, float)
    erfc = lambda x: np.exp(-x * x) * wofz(1j * x)
    a = 4 * (1 - 4 * b) * e * e / (8 * (1 - 4 * b) * e * e + w0 * w0) * erfc(np.sqrt(e * t)).real * a0
    for i in range(4):
        Z = np.prod([z[j] - z[i] for j in range(4) if j != i])
        s = z[i]
        with np.errstate(all="ignore"):
            term = np.exp(-e * t) * wofz(1j * s * np.sqrt(t))
        a = a + (s / Z * w0 * w0 * a0 / (s * s - e) * term).real
    return a, w0

def run(lb, a, ratio, N):
    H, k = int(a.aspect * N), 2 * np.pi / N
    nu, a0 = a.nu, 0.01 * N
    sigma = a.laplace * nu * nu / N
    sim = lb.Simulation(shape=(N, 2 * H + 2), lattice="D2Q9", devices=a.device,
                        modules=[lb.PhaseField(rho_light=1.0 / ratio, rho_heavy=1.0, nu_light=nu, nu_heavy=nu, sigma=sigma / tension_factor(a.xi), xi=a.xi, mobility=a.mobility)])
    sim.boundary("x-", lb.Periodic())
    sim.boundary("x+", lb.Periodic())
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.init("phi", f"0.5*(1 - tanh(2*(y - 0.5 - {H} - {a0}*cos({k}*(x + 0.5)))/{a.xi}))")
    w0 = np.sqrt(sigma * k ** 3 / (1 + 1 / ratio))
    clock, rows = Clock(), []
    fr = Frames(a.frames if N == 256 else None, f"capillary_ratio{ratio:g}", N=N, H=H, a0=a0)
    c = np.cos(k * (np.arange(N) + 0.5))
    for n in range(501):
        if n:
            sim.run(int(round(n * 0.05 / w0)) - sim.time)
        phi = host(sim, "phi")[:, 1:-1]
        eta = phi.sum(1) - H
        rows.append([sim.time * w0, 2 * float((eta * c).mean()) / a0, sim.time])
        fr.add(sim.time * w0, eta=eta / a0, u=host(sim, "u")[::4, 1:-1:4] / (a0 * w0))
    fr.save()
    q = np.array(rows)
    exact = prosperetti(q[:, 2], 1.0, k, nu, sigma, 1.0, 1.0 / ratio)[0]
    exact[0] = 1.0
    err = float(np.sqrt(np.mean((q[:, 1] - exact) ** 2)))
    print(f"density ratio {ratio:g}: N {N}, sigma {sigma:.2e}, rms difference {err:.4f} a0, exact(0+) {exact[1]:.4f}, {clock}", flush=True)
    write(a.out / f"capillary_wave_ratio{ratio:g}_n{N}.csv", ["omega0_t", "a_over_a0", "exact"], zip(q[:, 0], q[:, 1], exact), f"capillary wave, density ratio {ratio:g}, N = {N}, Laplace number {a.laplace}")
    return [ratio, N, err]

def main():
    lb, a = setup(__doc__, ratio="1,10,1000", n="128,256,512", aspect=1.5, nu=0.02, laplace=3000.0, xi=4.0, mobility=0.02)
    if a.quick:
        a.ratio, a.n = "1", "48"
    write(a.out / "capillary_wave.csv", ["density_ratio", "N", "rms_error_over_a0"], [run(lb, a, r, N) for r in numbers(a.ratio) for N in numbers(a.n, int)])

if __name__ == "__main__":
    main()
