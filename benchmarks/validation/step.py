"""Laminar flow over a backward-facing step, expansion ratio 2, Re = 100 to 800.

References: B. F. Armaly et al., J. Fluid Mech. 127, 473-496 (1983), doi 10.1017/S0022112083002839 (experiment, expansion ratio 1.94);
E. Erturk, Computers & Fluids 37, 633-655 (2008), doi 10.1016/j.compfluid.2007.09.003 (computation, expansion ratio 2).
Re = U_mean 2h / nu with the mean inlet velocity and the hydraulic diameter 2h of the inlet channel of height h (= step height).
D2Q9, TRT; parabolic inflow --inlet step heights upstream of the step, pressure outlet. Reattachment and separation points are the zeros of the velocity in the wall-adjacent cells.
"""
import numpy as np

from vcommon import Clock, Frames, host, numbers, setup, write

def crossings(x, s):
    k = np.where(np.sign(s[:-1]) * np.sign(s[1:]) < 0)[0]
    return [(x[i] - s[i] * (x[i + 1] - x[i]) / (s[i + 1] - s[i]), s[i] < 0) for i in k]

def run(lb, a, Re):
    h, U = a.h, a.u * min(1.0, Re / 300)
    li, nx, ny = int(a.inlet * h), int((a.inlet + a.length) * h) + 1, 2 * h + 2
    sim = lb.Simulation(shape=(nx, ny), lattice="D2Q9", collision=lb.TRT(viscosity=U * 2 * h / Re), devices=a.device)
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.boundary("x-", lb.VelocityInlet((U, 0.0, 0.0)))
    sim.boundary("x+", lb.PressureOutlet(1.0))
    sim.geometry.add(lb.Box((-1, -1, -1), (li + 0.25, h + 0.25, 1)), kind="wall")
    sim.init("u", f"where(x < {li}, where(y > {h}, 6*{U}*(y - {h} - 0.5)*({2 * h + 0.5} - y)/{h * h}, 0), 0.5*6*{U}*(y - 0.5)*({2 * h + 0.5} - y)/{4 * h * h}), 0")
    sim.finalize()
    y = np.arange(1, h + 1) - 0.5
    with sim.fields["u"].edit() as u:
        u[0, :, 0, :] = 0.0
        u[0, h + 1:2 * h + 1, 0, 0] = 6 * U * y * (h - y) / h ** 2
    fr = Frames(a.frames if Re in numbers(a.film) else None, f"step_re{Re:g}", Re=Re, h=h, inlet=li)
    x, unit, clock, prev, n = (np.arange(nx) - li - 0.5) / h, h / U, Clock(), None, 0
    while True:
        u = host(sim, "u") / U
        t = sim.time / unit
        if t <= a.film_time:
            fr.add(t, u=u[::2, 1:-1:2])
        if n % 40 == 0:
            if prev is not None and (np.abs(u - prev).max() < a.tol or t > a.max_time):
                break
            prev = u
        n += 1
        sim.run(int(round(n * 0.5 * unit)) - sim.time)
    fr.save()
    s = slice(li + 2, nx - 2 * h)
    low, up = crossings(x[s], u[s, 1, 0]), crossings(x[s], u[s, -2, 0])
    x1 = [v for v, rising in low if rising and v > 0.5]
    x2, x3 = [v for v, rising in up if not rising], [v for v, rising in up if rising]
    r = [Re, x1[-1] if x1 else np.nan, x2[0] if x2 else np.nan, x3[0] if x3 else np.nan]
    print(f"Re {Re:g}: X1 {r[1]:.3f} X2 {r[2]:.3f} X3 {r[3]:.3f} (step heights), t U / h = {t:.0f}, last change {np.abs(u - prev).max():.1e}, {clock}", flush=True)
    if a.frames:
        np.savez_compressed(a.frames / f"step_steady_re{Re:g}.npz", u=u.astype(np.float32), h=h, inlet=li)
    return r

def main():
    lb, a = setup(__doc__, re="100,200,300,400,500,600,700,800", h=64, u=0.05, inlet=5.0, length=40.0, tol=1e-5, max_time=1500.0, film="", film_time=150.0)
    if a.quick:
        a.re, a.h, a.max_time = "100", 12, 40.0
    write(a.out / "step_lengths.csv", ["Re", "X1_over_h", "X2_over_h", "X3_over_h"], [run(lb, a, Re) for Re in numbers(a.re)],
          f"backward-facing step, expansion ratio 2, step height {a.h} cells: lower-wall reattachment X1, upper-wall separation X2 and reattachment X3 from the step, in step heights")

if __name__ == "__main__":
    main()
