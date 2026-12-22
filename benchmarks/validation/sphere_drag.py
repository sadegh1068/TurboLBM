"""Flow past a sphere, Re = 20 to 300: drag, length of the recirculation bubble, and the vortex street at Re = 300.

Reference: T. A. Johnson, V. C. Patel, J. Fluid Mech. 378, 19-70 (1999), doi 10.1017/S0022112098003206.
D3Q19, TRT, interpolated bounce-back, 32-bit populations (16-bit ones where the grid needs more than 2 GB); velocity inlet, pressure outlet, free-slip (y) and periodic (z) sides; box --box diameters, sphere --sphere-x diameters behind the inlet.
"""
import numpy as np

from vcommon import Clock, Frames, numbers, setup, write

def shedding(q):
    """Strouhal number and mean lift from the rows t, cD, cy, cz. The side force is averaged over 2 D/U, which removes the rounding noise of 16-bit populations."""
    side = q[:, 2:4] - q[:, 2:4].mean(0)
    m = int(round(2 / np.diff(q[:, 0]).mean()))
    s, t = (np.convolve(x, np.ones(m) / m, "valid") for x in (side @ np.linalg.svd(side, full_matrices=False)[2][0], q[:, 0]))
    up = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    tc = t[up] - s[up] * np.diff(t)[up] / (s[up + 1] - s[up])
    return (len(tc) - 1) / (tc[-1] - tc[0]), float(np.hypot(*q[:, 2:4].mean(0)))

def run(lb, a, Re):
    D, U = a.d, a.u
    bl, bw = numbers(a.box)
    nx, ny = int(bl * D), int(bw * D)
    cx, c = a.sphere_x * D, ny / 2 - 0.5
    sim = lb.Simulation(shape=(nx, ny, ny), lattice="D3Q19", collision=lb.TRT(viscosity=U * D / Re), storage=a.storage if nx * ny * ny * 76 < 2e9 else "f16s", devices=a.device)
    sim.boundary("x-", lb.VelocityInlet((U, 0.0, 0.0)))
    sim.boundary("x+", lb.PressureOutlet(1.0))
    for f, side in (("y-", lb.FreeSlip()), ("y+", lb.FreeSlip()), ("z-", lb.Periodic()), ("z+", lb.Periodic())):
        sim.boundary(f, side)
    body = sim.geometry.add(lb.Sphere((cx, c, c), D / 2), kind="wall", force=True, interpolated=True)
    kick = f"{0.1 * U}*exp(-((x - {cx + 1.5 * D})*(x - {cx + 1.5 * D}) + (y - {c})*(y - {c}) + (z - {c})*(z - {c}))/{D * D})" if Re > 250 else "0"
    sim.init("u", f"{U}, {kick}, 0")
    unit, scale, clock, rows, n = D / U, 8.0 / (np.pi * U * U * D * D), Clock(), [], 0
    end = a.time_unsteady if Re > 250 else a.time
    film = a.frames if Re in numbers(a.film) else None
    fr = Frames(film, f"sphere_re{Re:g}", stream=True, Re=Re, D=D, cx=1.0 * D, c=3.0 * D)
    box = (slice(int(cx - D), int(cx + 9 * D)), slice(int(c - 3 * D), int(c + 3 * D)), slice(int(c - 3 * D), int(c + 3 * D)))
    while sim.time < end * unit:
        n += 1
        sim.run(int(round(n * unit / 10)) - sim.time)
        F = sim.forces(body)["force"]
        rows.append([sim.time / unit, *(scale * F)])
        if film and end * unit - sim.time < 16.05 * unit and n % 2 == 0:
            fr.add(sim.time / unit, u=(np.asarray(sim.fields["u"].host())[box] / U)[::2, ::2, ::2])
        if Re <= 250 and n > 300 and abs(np.mean([r[1] for r in rows[-50:]]) / np.mean([r[1] for r in rows[-100:-50]]) - 1) < 2e-5:
            break
    fr.save()
    q = np.array(rows)
    late = q[q[:, 0] > (q[-1, 0] - 5 if Re <= 250 else 0.55 * end)]
    r = [Re, late[:, 1].mean(), np.nan, np.nan, np.nan]
    u = np.asarray(sim.fields["u"].host())[:, :, :, 0]
    k = int(c)
    ux = u[:, k:k + 2, k:k + 2].mean((1, 2)) / U
    if Re <= 250:
        i = next((i for i in range(int(cx + D / 2) + 1, nx - 1) if ux[i] < 0 <= ux[i + 1]), None)
        r[2] = 0.0 if i is None else (i - ux[i] / (ux[i + 1] - ux[i]) - cx - D / 2) / D
    else:
        r[3], r[4] = shedding(late)
        write(a.out / f"sphere_re{Re:g}_history.csv", ["t_U_over_D", "cD", "cy", "cz"], q)
    print(f"Re {Re:g}: {nx}x{ny}x{ny}, D {D}, cD {r[1]:.4f}, bubble length {r[2]:.3f} D, St {r[3]:.4f}, mean lift {r[4]:.4f}, t {q[-1, 0]:.0f}, {clock}", flush=True)
    if a.frames:
        np.savez_compressed(a.frames / f"sphere_plane_re{Re:g}.npz", u=(np.asarray(sim.fields["u"].host())[:, :, k] / U).astype(np.float32), D=D, cx=cx, c=c)
    return r

def main():
    lb, a = setup(__doc__, re="20,50,100,150,200,300", d=32, u=0.05, box="14,10", sphere_x=4.0, time=60.0, time_unsteady=220.0, storage="f32", film="")
    if a.quick:
        a.re, a.d, a.box, a.time, a.sphere_x = "50", 8, "8,6", 20.0, 2.5
    rows = []
    for Re in numbers(a.re):
        rows.append(run(lb, a, Re))
        write(a.out / "sphere_drag.csv", ["Re", "D_cells", "cD", "bubble_length_over_D", "St", "mean_lift"], [[x[0], a.d, *x[1:]] for x in rows], f"sphere, box {a.box} D, U = {a.u}")

if __name__ == "__main__":
    main()
