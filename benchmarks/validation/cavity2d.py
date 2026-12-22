"""Lid-driven square cavity, Re = 100 to 7500.

Reference: U. Ghia, K. N. Ghia, C. T. Shin, J. Comput. Phys. 48, 387-411 (1982), doi 10.1016/0021-9991(82)90058-4, Tables I and II.
D2Q9, TRT, N x N fluid cells between half-way walls, lid velocity U. The run ends when no velocity changes by more than --tol U over five lid times N / U.
"""
import numpy as np

from vcommon import Clock, Frames, film_steps, host, numbers, setup, write

def run(lb, a, Re, N, U):
    sim = lb.Simulation(shape=(N + 2, N + 2), lattice="D2Q9", collision=lb.TRT(viscosity=U * N / Re), devices=a.device)
    for f in ("x-", "x+", "y-"):
        sim.boundary(f, lb.Wall())
    sim.boundary("y+", lb.MovingWall((U, 0.0)))
    fr = Frames(a.frames if Re in numbers(a.film) else None, f"cavity2d_re{Re:g}", Re=Re, N=N)
    lid, clock, prev, check = N / U, Clock(), None, 0
    film = film_steps(a.film_time, lid) if fr.path else [float("inf")]
    while True:
        u = host(sim, "u")[1:-1, 1:-1] / U
        t = sim.time / lid
        if sim.time >= film[0]:
            fr.add(t, u=u[::max(1, N // 512), ::max(1, N // 512)])
            film.pop(0)
        if sim.time >= check:
            if prev is not None and (np.abs(u - prev).max() < a.tol or t > a.max_time):
                break
            prev, check = u, check + int(5 * lid)
        sim.run(min(check, film[0]) - sim.time)
    fr.save()
    print(f"Re {Re:g}: N {N}, {sim.time} steps, t U / N = {t:.0f}, last change {np.abs(u - prev).max():.1e}, {clock}", flush=True)
    h, c = N // 2, (np.arange(N) + 0.5) / N
    return c, 0.5 * (u[h - 1, :, 0] + u[h, :, 0]), 0.5 * (u[:, h - 1, 1] + u[:, h, 1]), u

def main():
    lb, a = setup(__doc__, re="100,400,1000,3200,5000,7500", n=512, u=0.08, tol=1e-5, max_time=900.0, film="", film_time=500.0)
    if a.quick:
        a.re, a.n, a.max_time = "100", 32, 20.0
    for Re in numbers(a.re):
        c, uc, vc, u = run(lb, a, Re, a.n, a.u)
        write(a.out / f"cavity2d_re{Re:g}.csv", ["s", "u_x_on_vertical_centreline", "u_y_on_horizontal_centreline"], zip(c, uc, vc), f"lid-driven cavity Re = {Re:g}, {a.n}^2 cells, velocities in units of the lid velocity, s = y / L or x / L")
        if a.frames:
            np.savez_compressed(a.frames / f"cavity2d_steady_re{Re:g}.npz", u=u.astype(np.float32))

if __name__ == "__main__":
    main()
