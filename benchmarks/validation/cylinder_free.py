"""Free circular cylinder in a uniform stream: drag for Re = 20 and 40, drag, lift and Strouhal number of the vortex street for Re = 60 to 180.

References: C. H. K. Williamson, J. Fluid Mech. 206, 579-627 (1989), doi 10.1017/S0022112089002429 (Strouhal-Reynolds relation);
J. Park, K. Kwon, H. Choi, KSME Int. J. 12, 1200-1205 (1998), doi 10.1007/BF02942594 (drag, lift).
D2Q9, TRT, interpolated bounce-back; box --box diameters (length, width), cylinder 1/3 of the length behind the inlet, velocity inlet, pressure outlet, free-slip sides.
"""
import numpy as np

from vcommon import Clock, Frames, curl2d, host, numbers, setup, write

def run(lb, a, Re):
    D, U = a.d, a.u
    bl, bw = numbers(a.box)
    nx, ny = int(bl * D), int(bw * D)
    cx, cy = nx / 3.0, ny / 2.0 - 0.5
    sim = lb.Simulation(shape=(nx, ny), lattice="D2Q9", collision=lb.TRT(viscosity=U * D / Re), devices=a.device)
    sim.boundary("x-", lb.VelocityInlet((U, 0.0, 0.0)))
    sim.boundary("x+", lb.PressureOutlet(1.0))
    sim.boundary("y-", lb.FreeSlip())
    sim.boundary("y+", lb.FreeSlip())
    body = sim.geometry.add(lb.Cylinder((cx, cy, 0.0), D / 2, axis="z"), kind="wall", force=True, interpolated=True)
    sim.init("u", f"{U}, {0.2 * U}*exp(-((x - {cx + 2 * D})*(x - {cx + 2 * D}) + (y - {cy})*(y - {cy}))/{D * D})")
    unit, scale, clock, rows, n = D / U, 2.0 / (U * U * D), Clock(), [], 0
    end = a.time_steady if Re < 47 else a.time * max(1.0, 100.0 / Re)
    film = a.frames if Re in numbers(a.film) else None
    fr = Frames(film, f"cylinder_free_re{Re:g}", Re=Re, D=D, cx=cx, cy=cy)
    while sim.time < end * unit:
        n += 1
        sim.run(int(round(n * unit / 40)) - sim.time)
        F = sim.forces(body)["force"]
        rows.append([sim.time / unit, scale * F[0], scale * F[1]])
        if film and end * unit - sim.time < 24 * unit and n % 3 == 0:
            w = curl2d(host(sim, "u") / U) * D
            fr.add(sim.time / unit, w=w[int(cx - 4 * D):int(cx + 28 * D):2, int(cy - 9 * D):int(cy + 9 * D):2])
    fr.save()
    q = np.array(rows)
    late = q[q[:, 0] > q[-1, 0] - 60]
    r = [Re, late[:, 1].mean(), np.nan, np.nan]
    if Re > 47:
        c = late[:, 2] - late[:, 2].mean()
        up = np.where((c[:-1] < 0) & (c[1:] >= 0))[0]
        tc = late[up, 0] - c[up] * np.diff(late[:, 0])[up] / (c[up + 1] - c[up])
        whole = (late[:, 0] >= tc[0]) & (late[:, 0] < tc[-1])
        first, second = np.abs(late[:len(late) // 2, 2]).max(), np.abs(late[len(late) // 2:, 2]).max()
        r = [Re, late[whole, 1].mean(), np.sqrt(np.mean(late[whole, 2] ** 2)), (len(tc) - 1) / (tc[-1] - tc[0])]
        print(f"  lift amplitude in the two halves of the window: {first:.4f} {second:.4f}")
    print(f"Re {Re:g}: cD {r[1]:.4f} cL_rms {r[2]:.4f} St {r[3]:.4f}, {clock}", flush=True)
    return r, late

def main():
    lb, a = setup(__doc__, re="20,40,60,80,100,120,140,160,180", d=40, u=0.05, box="60,50", time=260.0, time_steady=250.0, film="")
    if a.quick:
        a.re, a.d, a.box, a.time = "100", 10, "30,20", 80.0
    rows = []
    for Re in numbers(a.re):
        r, late = run(lb, a, Re)
        rows.append(r)
        write(a.out / "cylinder_free.csv", ["Re", "cD_mean", "cL_rms", "St"], rows, f"free cylinder, D = {a.d} cells, box {a.box} D, U = {a.u}")
        if Re in numbers(a.film):
            write(a.out / f"cylinder_free_re{Re:g}_history.csv", ["t_U_over_D", "cD", "cL"], late)

if __name__ == "__main__":
    main()
