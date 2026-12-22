"""Cylinder oscillating in fluid at rest, Re = 100, Keulegan-Carpenter number 5.

Reference: H. Duetsch, F. Durst, S. Becker, H. Lienhart, J. Fluid Mech. 360, 249-271 (1998), doi 10.1017/S002211209800860X.
x_c(t) = -A sin(2 pi f t), Re = U_m D / nu, KC = U_m / (f D) = 2 pi A / D, U_m = 2 pi f A. D2Q9, TRT, moving wall cells, closed box --box diameters.
"""
import numpy as np

from vcommon import Clock, Frames, curl2d, host, numbers, setup, write

def main():
    lb, a = setup(__doc__, d=80, u=0.05, box="40,30", periods=12)
    if a.quick:
        a.d, a.box, a.periods = 20, "12,8", 2
    D, U, KC, Re = a.d, a.u, 5.0, 100.0
    T, A = int(round(KC * D / U)), KC * D / (2 * np.pi)
    U = KC * D / T
    bl, bw = numbers(a.box)
    nx, ny = int(bl * D), int(bw * D)
    cx, cy = nx / 2 - 0.5, ny / 2 - 0.5
    sim = lb.Simulation(shape=(nx, ny), lattice="D2Q9", collision=lb.TRT(viscosity=U * D / Re), devices=a.device)
    for f in ("x-", "x+", "y-", "y+"):
        sim.boundary(f, lb.Wall())

    def path(t):
        ramp = min(1.0, t / T)
        return (-A * np.sin(2 * np.pi * t / T) * ramp * ramp * (3 - 2 * ramp), 0.0, 0.0)

    body = sim.geometry.add(lb.Cylinder((cx, cy, 0.0), D / 2, axis="z"), kind="moving_wall", motion=lb.Motion(position=path, point=(cx, cy, 0.0)), force=True)
    diag = sim.diagnostics.add(lb.BodyForce(body, every=1, flush=1000))
    fr, clock = Frames(a.frames, "cylinder_oscillating", D=D, cx=cx, cy=cy, A=A, T=T), Clock()
    sim.run((a.periods - 2) * T)
    x0, x1, y0, y1 = int(cx - 4 * D), int(cx + 4 * D), int(cy - 3 * D), int(cy + 3 * D)
    for n in range(240):
        sim.run(int(round((a.periods - 2 + (n + 1) / 120) * T)) - sim.time)
        fr.add(sim.time / T, w=curl2d(host(sim, "u")[x0:x1, y0:y1] / U)[::2, ::2] * D)
    fr.save()
    rows = []
    for deg in (180, 210, 330):
        while (sim.time - int(round(deg / 360 * T))) % T:
            sim.run((int(round(deg / 360 * T)) - sim.time) % T)
        u = host(sim, "u") / U
        for xd in (-0.6, 0.0, 0.6, 1.2):
            i = cx + xd * D
            k, w = int(np.floor(i)), i - np.floor(i)
            p = (1 - w) * u[k] + w * u[k + 1]
            for j in range(int(cy - 1.5 * D), int(cy + 1.5 * D) + 1):
                rows.append([deg, xd, (j - cy) / D, p[j, 0], p[j, 1]])
    write(a.out / "cylinder_oscillating_profiles.csv", ["phase_deg", "x_over_D", "y_over_D", "u_over_Um", "v_over_Um"], rows, f"D = {D} cells, box {a.box} D; cells inside the cylinder carry the wall velocity")
    q = np.asarray(diag.values())
    late = q[(q[:, 0] > (a.periods - 4) * T) & (q[:, 0] <= a.periods * T)]
    ph = late[:, 0] / T
    m = max(1, T // 400)
    F = np.convolve(late[:, 1], np.ones(m) / m, "same")
    Uc, dU = -U * np.cos(2 * np.pi * ph), 2 * np.pi / T * U * np.sin(2 * np.pi * ph)
    G = np.stack([-0.5 * D * np.abs(Uc) * Uc, -np.pi * D * D / 4 * dU], 1)
    (cd, cm), *_ = np.linalg.lstsq(G[m:-m], F[m:-m], rcond=None)
    print(f"D {D}, T {T}: cd {cd:.4f} cm {cm:.4f} (Morison fit over 4 periods), {clock}", flush=True)
    grid = np.arange(0, 400) / 400
    mean = np.array([F[m:-m][np.abs((ph[m:-m] - g + 0.5) % 1 - 0.5) < 0.00126].mean() for g in grid])
    write(a.out / "cylinder_oscillating_force.csv", ["t_over_T", "Fx_over_rho_D_Um2"], zip(grid, mean / (D * U * U)), "in-line force on the cylinder, phase average over 4 periods")
    write(a.out / "cylinder_oscillating.csv", ["quantity", "value"], [["cd", float(cd)], ["cm", float(cm)], ["D_cells", D]])

if __name__ == "__main__":
    main()
