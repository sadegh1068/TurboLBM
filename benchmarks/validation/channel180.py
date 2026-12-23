"""Turbulent channel flow at Re_tau = 178 (direct numerical simulation, no model).

Reference: R. D. Moser, J. Kim, N. N. Mansour, Phys. Fluids 11, 943-945 (1999), doi 10.1063/1.869966 (Re_tau = 178.13).
Half height h = --h cells, box --box h (streamwise, spanwise), constant body force u_tau^2 / h, half-way walls. Statistics every --every h / u_tau after --spinup h / u_tau.
The frames of the film (--film of them, --film-every h / u_tau apart) follow after the statistics.
"""
import numpy as np

from vcommon import Clock, Frames, setup, numbers, write

def main():
    lb, a = setup(__doc__, re_tau=178.13, h=90, box="6.2832,3.1416", u_tau=0.006, spinup=8.0, time=26.0, every=0.04, blocks=2, lattice="D3Q27", storage="f32", collision="cumulant", film=0, film_every=0.0027)
    if a.quick:
        a.h, a.spinup, a.time = 16, 0.2, 0.6
    h, ut = a.h, a.u_tau
    nx, nz = (int(round(b * h / 2)) * 2 for b in numbers(a.box))
    nu = ut * h / a.re_tau
    col = {"cumulant": lb.Cumulant, "trt": lb.TRT}[a.collision](viscosity=nu)
    sim = lb.Simulation(shape=(nx, 2 * h + 2, nz), lattice=a.lattice, collision=col, storage=a.storage, devices=a.device, blocks=(a.blocks, 1, 1))
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.add(lb.BodyForce((ut * ut / h, 0.0, 0.0)))
    d = f"min(y - 0.5, {2 * h + 0.5} - y)"
    yp = f"max(0, {d})*{ut / nu}"
    mean = f"{ut}*(2.5*log(1 + 0.41*{yp}) + 7.3*(1 - exp(-({yp})/11) - ({yp})/11*exp(-0.33*({yp}))))"
    env, kx, kz = f"sin({np.pi / (2 * h)}*(y - 0.5))", 2 * np.pi / nx, 2 * np.pi / nz
    sim.init("u", f"{mean} + {2.5 * ut}*{env}*cos({4 * kz}*z)*sin({2 * kx}*x + 0.7) + {1.5 * ut}*{env}*cos({7 * kz}*z + 1)*cos({5 * kx}*x), "
                  f"{2.0 * ut}*{env}*{env}*cos({4 * kz}*z + 0.5)*cos({3 * kx}*x) + {1.5 * ut}*{env}*{env}*sin({9 * kz}*z)*sin({5 * kx}*x + 2), "
                  f"{2.5 * ut}*sin({np.pi / h}*(y - 0.5))*sin({4 * kz}*z + 0.3)*cos({2 * kx}*x) + {1.0 * ut}*{env}*cos({6 * kx}*x + 1)*cos({3 * kz}*z)")
    unit, clock, rows, n = h / ut, Clock(), [], 0
    s1, s2, count = np.zeros((2 * h, 3)), np.zeros((2 * h, 4)), 0
    while sim.time < a.time * unit:
        n += 1
        sim.run(int(round(n * a.every * unit)) - sim.time)
        u = np.asarray(sim.fields["u"].host())[:, 1:-1] / np.float32(ut)
        m = u.mean((0, 2), dtype=np.float64)
        rows.append([sim.time / unit, m[:, 0].mean(), 0.5 * (m[0, 0] + m[-1, 0]) * 2 * nu / ut])
        if sim.time > a.spinup * unit:
            s1 += m
            s2 += np.stack([(u[..., i] * u[..., j]).mean((0, 2), dtype=np.float64) for i, j in ((0, 0), (1, 1), (2, 2), (0, 1))], 1)
            count += 1
        if n % 25 == 0:
            print(f"t {rows[-1][0]:.2f} h/u_tau: U_bulk+ {rows[-1][1]:.3f}, wall stress {rows[-1][2]:.3f}, {clock}", flush=True)
    m, s = s1 / count, s2 / count
    var = s - np.stack([m[:, 0] ** 2, m[:, 1] ** 2, m[:, 2] ** 2, m[:, 0] * m[:, 1]], 1)
    fold = lambda v, sign=1: 0.5 * (v[:h] + sign * v[::-1][:h])
    y = (np.arange(h) + 0.5) * ut / nu
    out = [y, fold(m[:, 0]), *(np.sqrt(fold(var[:, i])) for i in range(3)), fold(var[:, 3], -1)]
    write(a.out / "channel180.csv", ["y_plus", "U_plus", "u_rms", "v_rms", "w_rms", "uv"], zip(*out), f"channel Re_tau = {a.re_tau}, h = {h} cells, {nx}x{2 * h}x{nz}, {a.lattice} {a.collision} {a.storage}, {count} samples over {a.time - a.spinup:g} h/u_tau")
    write(a.out / "channel180_history.csv", ["t_utau_over_h", "U_bulk_plus", "wall_stress"], rows)
    if a.frames:
        np.savez_compressed(a.frames / "channel180_last.npz", u=u.astype(np.float16), h=h, nu_over_ut=nu / ut)
        fr = Frames(a.frames, "channel180", h=h, re_tau=a.re_tau)
        for _ in range(a.film):
            sim.run(int(round(a.film_every * unit)))
            u = np.asarray(sim.fields["u"].host())[:, 1:-1, :, 0] / np.float32(ut)
            fr.add(sim.time / unit, side=u[:, :, nz // 2], wall=u[:, int(round(15 * nu / ut))])
        fr.save()

if __name__ == "__main__":
    main()
