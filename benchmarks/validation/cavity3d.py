"""Lid-driven cubic cavity at Re = 1000.

Reference: S. Albensoeder, H. C. Kuhlmann, J. Comput. Phys. 206, 536-558 (2005), doi 10.1016/j.jcp.2004.12.024 (spectral solution).
N^3 fluid cells between half-way walls; the wall y = top moves in x. Profiles on the two centre lines of the mid-plane z = 0.
"""
import numpy as np

from vcommon import Clock, Frames, setup, write

def main():
    lb, a = setup(__doc__, re=1000.0, n=160, u=0.08, tol=2e-5, max_time=250.0, film_time=0.0)
    if a.quick:
        a.n, a.max_time, a.re = 24, 10.0, 100.0
    N, U = a.n, a.u
    sim = lb.Simulation(shape=(N + 2,) * 3, lattice="D3Q19", collision=lb.TRT(viscosity=U * N / a.re), devices=a.device)
    for f in ("x-", "x+", "y-", "z-", "z+"):
        sim.boundary(f, lb.Wall())
    sim.boundary("y+", lb.MovingWall((U, 0.0, 0.0)))
    fr, unit, clock, prev, n = Frames(a.frames if a.film_time else None, "cavity3d", N=N), N / U, Clock(), None, 0
    while True:
        u = np.asarray(sim.fields["u"].host())[1:-1, 1:-1, 1:-1] / np.float32(U)
        t = sim.time / unit
        if n % 10 == 0:
            if prev is not None and (np.abs(u - prev).max() < a.tol or t > a.max_time):
                break
            prev = u.copy()
        if t < a.film_time:
            fr.add(t, u=u[::2, ::2, ::2])
        n += 1
        sim.run(int(round(n * 0.5 * unit)) - sim.time)
    fr.save()
    h, c = N // 2, (np.arange(N) + 0.5) / N - 0.5
    mid = lambda v: v[h - 1:h + 1, h - 1:h + 1].mean((0, 1))
    ux = mid(np.moveaxis(u[..., 0], 1, 2))
    vy = mid(np.moveaxis(u[..., 1], 0, 2))
    print(f"Re {a.re:g}: N {N}, t U / N = {t:.0f}, last change {np.abs(u - prev).max():.1e}, u_x min {ux.min():.5f}, u_y {vy.min():.5f} {vy.max():.5f}, {clock}", flush=True)
    write(a.out / "cavity3d.csv", ["s", "u_x_on_y_line", "u_y_on_x_line"], zip(c, ux, vy), f"cubic lid-driven cavity Re = {a.re:g}, {N}^3 cells, coordinates from the centre in cavity widths, velocities in lid velocities")
    if a.frames:
        np.savez_compressed(a.frames / "cavity3d_steady.npz", u=u.astype(np.float32))

if __name__ == "__main__":
    main()
