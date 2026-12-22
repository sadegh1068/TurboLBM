"""Circular cylinder in a channel: Schaefer-Turek test cases 2D-1 (Re = 20, steady) and 2D-2 (Re = 100, vortex street).

Reference: M. Schaefer, S. Turek, in Flow Simulation with High-Performance Computers II, Notes on Numerical Fluid Mechanics 52, 547-566 (1996), doi 10.1007/978-3-322-89849-4_39.
Channel height 4.1 D, length 22 D, centre at (2 D, 2 D), parabolic inflow, Re = U_mean D / nu. D2Q9, TRT, interpolated bounce-back on the cylinder, regularised inlet and outlet.
"""
import numpy as np

from vcommon import Clock, Frames, curl2d, host, setup, write

def run(lb, a, Re, D, U, name, periods):
    H = 41 * D // 10
    nx, ny, nu, R = 22 * D + 1, H + 2, U * D / Re, 0.5 * D
    cx, cy = 2.0 * D, 2.0 * D + 0.5
    sim = lb.Simulation(shape=(nx, ny), lattice="D2Q9", collision=lb.TRT(viscosity=nu), devices=a.device)
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.boundary("x-", lb.RegularisedInlet((1.5 * U, 0.0, 0.0)))
    sim.boundary("x+", lb.RegularisedOutlet(1.0))
    body = sim.geometry.add(lb.Cylinder((cx, cy, 0.0), R, axis="z"), kind="wall", force=True, interpolated=True)
    sim.init("u", f"6*{U}*(y - 0.5)*({H + 0.5} - y)/{H * H}, 0")
    sim.finalize()
    y = np.arange(1, H + 1) - 0.5
    with sim.fields["u"].edit() as u:
        u[0, :, 0, :] = 0.0
        u[0, 1:H + 1, 0, 0] = 6.0 * U * y * (H - y) / H ** 2
    scale, unit, clock = 2.0 / (U * U * D), D / U, Clock()
    fr = Frames(a.frames, name, Re=Re, D=D, cx=cx, cy=cy)
    j, i0, i1 = 2 * D, 2 * D - D // 2, 2 * D + D // 2
    dt = unit / 200 if periods else 5 * unit
    end, rows, n = (a.time2 if periods else a.time1), [], 0
    while True:
        n += 1
        sim.run(int(round(n * dt)) - sim.time)
        F = sim.forces(body)["force"]
        rows.append([sim.time / unit, scale * F[0], scale * F[1], np.nan])
        if not periods or sim.time / unit > end - 40:
            rho = host(sim, "rho")
            rows[-1][3] = (0.5 * (rho[i0, j] + rho[i0, j + 1]) - 0.5 * (rho[i1, j] + rho[i1, j + 1])) / (3 * U * U)
        if periods and sim.time / unit > end - 16 and n % 8 == 0:
            u = host(sim, "u") / U
            fr.add(sim.time / unit, w=curl2d(u)[::2, ::2] * D, s=np.hypot(u[..., 0], u[..., 1])[::2, ::2])
        if sim.time / unit >= end or (not periods and n > 5 and abs(rows[-1][1] / rows[-2][1] - 1) < 1e-6):
            break
    fr.save()
    u = host(sim, "u") / U
    q = np.array(rows)
    if not periods:
        ux = 0.5 * (u[:, j, 0] + u[:, j + 1, 0])
        k = next(i for i in range(int(cx + R) + 1, nx - 1) if ux[i] < 0 <= ux[i + 1])
        la = (k - ux[k] / (ux[k + 1] - ux[k]) - (cx + R)) / D
        r = dict(cD=q[-1, 1], cL=q[-1, 2], La_over_D=la, dP=q[-1, 3])
    else:
        late = q[q[:, 0] > end - 40]
        c = late[:, 2] - late[:, 2].mean()
        up = np.where((c[:-1] < 0) & (c[1:] >= 0))[0]
        tc = late[up, 0] - c[up] * np.diff(late[:, 0])[up] / (c[up + 1] - c[up])
        St = (len(tc) - 1) / (tc[-1] - tc[0])
        half = np.interp(late[np.argmax(late[:, 2]), 0] - 0.5 / St if late[np.argmax(late[:, 2]), 0] - 0.5 / St > late[0, 0] else late[np.argmax(late[:, 2]), 0] + 0.5 / St, late[:, 0], late[:, 3])
        r = dict(cD_max=late[:, 1].max(), cL_max=late[:, 2].max(), St=St, dP=half)
    print(f"{name}: D {D}, U {U}, " + ", ".join(f"{k} {v:.5f}" for k, v in r.items()) + f", {clock}", flush=True)
    if a.frames:
        np.savez_compressed(a.frames / f"{name}_last.npz", u=u.astype(np.float32), D=D, cx=cx, cy=cy)
    return r, q

def main():
    lb, a = setup(__doc__, d="20,40,80", u1=0.04, u2=0.04, time1=400.0, time2=160.0)
    Ds = [int(v) for v in str(a.d).split(",")]
    if a.quick:
        Ds, a.time1, a.time2 = [20], 20.0, 60.0
    rows, frames = [], a.frames
    # the lattice velocity falls with the cell size (diffusive scaling), so that the compressibility error falls together with the grid error
    for D in Ds:
        a.frames = frames if D == Ds[-1] else None
        r1, _ = run(lb, a, 20, D, a.u1 * Ds[0] / D, "cylinder_2d1", False)
        r2, q = run(lb, a, 100, D, a.u2 * Ds[0] / D, "cylinder_2d2", True)
        rows += [["2D-1", D, k, v] for k, v in r1.items()] + [["2D-2", D, k, v] for k, v in r2.items()]
    write(a.out / "cylinder_channel.csv", ["case", "D_cells", "quantity", "value"], rows, "Schaefer-Turek 2D-1 and 2D-2: coefficients with the mean inflow velocity; dP in units of rho U_mean^2; La in diameters")
    write(a.out / "cylinder_2d2_history.csv", ["t_U_over_D", "cD", "cL", "dP"], q[q[:, 0] > q[-1, 0] - 40], f"2D-2 at D = {Ds[-1]} cells, last 40 time units")

if __name__ == "__main__":
    main()
