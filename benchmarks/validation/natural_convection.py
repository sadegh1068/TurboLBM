"""Natural convection of air (Pr = 0.71) in a square cavity with one hot and one cold side wall, Ra = 1e3 to 1e8.

References: G. de Vahl Davis, Int. J. Numer. Methods Fluids 3, 249-264 (1983), doi 10.1002/fld.1650030305 (Ra = 1e3 to 1e6);
P. Le Quere, Computers & Fluids 20, 29-41 (1991), doi 10.1016/0045-7930(91)90025-D (Ra = 1e6 to 1e8).
D2Q9 + D2Q5 (Boussinesq), TRT; adiabatic top and bottom. Velocities in units of alpha / L; the wall Nusselt number uses the half-cell distance of the wall and two cells (second order).
"""
import numpy as np

from vcommon import Clock, Frames, film_steps, host, numbers, setup, write

PR = 0.71

def wall_nusselt(T, N):
    left = -(-8 * 0.5 + 9 * T[0] - T[1]) / 3 * N
    right = -(8 * -0.5 - 9 * T[-1] + T[-2]) / 3 * N
    return left, right

def peak(c, v):
    k = int(np.clip(np.argmax(v), 1, len(v) - 2))
    p = np.polyfit(c[k - 1:k + 2] - c[k], v[k - 1:k + 2], 2)
    s = -p[1] / (2 * p[0])
    return p[2] + p[1] * s + p[0] * s * s, c[k] + s

def measure(T, u, N):
    """Velocity peaks on the two centre lines and Nusselt numbers of the walls: u_max, y, v_max, x, Nu, Nu_max, y, Nu_min, y, Nu_hot, Nu_cold."""
    c, h = (np.arange(N) + 0.5) / N, N // 2
    Nl, Nr = wall_nusselt(T, N)
    um, y_um = peak(c, 0.5 * (u[h - 1, :, 0] + u[h, :, 0]))
    vm, x_vm = peak(c, 0.5 * (u[:, h - 1, 1] + u[:, h, 1]))
    nmax, y_max = peak(c, Nl)
    return um, y_um, vm, x_vm, 0.5 * (Nl.mean() + Nr.mean()), nmax, y_max, Nl.min(), c[np.argmin(Nl)], Nl.mean(), Nr.mean()

def run(lb, a, Ra):
    N = a.n if Ra < 5e6 else a.n_high
    Uf = min(a.u, 0.35 * a.u * (Ra / 1e3) ** 0.25)
    nu = Uf * N * np.sqrt(PR / Ra)
    alpha, g = nu / PR, Uf * Uf / N
    sim = lb.Simulation(shape=(N + 2, N + 2), lattice="D2Q9", collision=lb.TRT(viscosity=nu), devices=a.device,
                        modules=[lb.Thermal(alpha=alpha, beta=1.0, gravity=(0, -g, 0), T0=0.0, T_ref=0.0)])
    sim.boundary("x-", lb.Wall(temperature=0.5))
    sim.boundary("x+", lb.Wall(temperature=-0.5))
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.init("T", f"where(x < 0.5, 0.5, where(x > {N + 0.5}, -0.5, 0))")
    fr = Frames(a.frames if Ra in numbers(a.film) else None, f"natconv_ra{Ra:.0e}", Ra=Ra, N=N)
    unit, clock, prev, check, st = N / Uf, Clock(), None, 0, max(1, N // 512)
    film = film_steps(a.film_time, unit) if fr.path else [float("inf")]
    end = a.max_time * max(1.0, (Ra / 1e6) ** 0.25)
    while True:
        T = host(sim, "T")[1:-1, 1:-1]
        t = sim.time / unit
        if sim.time >= film[0]:
            fr.add(t, T=T[::st, ::st], u=host(sim, "u")[1:-1:st, 1:-1:st] / Uf)
            film.pop(0)
        if sim.time >= check:
            if prev is not None and t > 60 and (np.abs(T - prev).max() < a.tol or t > end):
                break
            if a.progress and prev is not None and round(t / 20) % 5 == 0:
                m = measure(T, host(sim, "u")[1:-1, 1:-1] * N / alpha, N)
                print(f"  t {t:.0f}: Nu {m[4]:.4f}, u_max {m[0]:.3f} at {m[1]:.4f}, v_max {m[2]:.3f}, last change {np.abs(T - prev).max():.1e}", flush=True)
            prev, check = T, check + int(20 * unit)
        sim.run(min(check, film[0]) - sim.time)
    fr.save()
    u = host(sim, "u")[1:-1, 1:-1] * N / alpha
    um, y_um, vm, x_vm, Nu, nmax, y_max, nmin, y_min, hot, cold = measure(T, u, N)
    r = [Ra, N, um, y_um, vm, x_vm, Nu, nmax, y_max, nmin, y_min]
    print(f"Ra {Ra:.0e}: N {N}, Nu {r[6]:.4f} (hot {hot:.4f}, cold {cold:.4f}), u_max {um:.3f} at {y_um:.4f}, v_max {vm:.3f} at {x_vm:.4f}, Nu_max {nmax:.3f} at {y_max:.4f}, t {t:.0f}, last change {np.abs(T - prev).max():.1e}, {clock}", flush=True)
    if a.frames:
        np.savez_compressed(a.frames / f"natconv_steady_ra{Ra:.0e}.npz", T=T.astype(np.float32), u=u.astype(np.float32))
    return r

def main():
    lb, a = setup(__doc__, ra="1e3,1e4,1e5,1e6,1e7,1e8", n=256, n_high=512, u=0.06, tol=1e-5, max_time=200.0, film="", film_time=500.0, progress=0)
    if a.quick:
        a.ra, a.n, a.max_time = "1e4", 32, 60.0
    rows = [run(lb, a, Ra) for Ra in numbers(a.ra)]
    write(a.out / "natural_convection.csv", ["Ra", "N", "u_max", "y_u_max", "v_max", "x_v_max", "Nu_mean", "Nu_max", "y_Nu_max", "Nu_min", "y_Nu_min"], rows,
          "differentially heated square cavity, Pr = 0.71; u_max on the vertical, v_max on the horizontal mid-line, in alpha / L")

if __name__ == "__main__":
    main()
