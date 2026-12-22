"""Collapse of a water column on a dry floor (planar dam break).

Reference: J. C. Martin, W. J. Moyce, Phil. Trans. R. Soc. Lond. A 244, 312-324 (1952), doi 10.1098/rsta.1952.0006.
Column of width a and height n^2 a (n^2 = 1 and 2), slab of --depth cells with periodic sides, D3Q19 free-surface model, TRT with Smagorinsky viscosity, Re = sqrt(g a) a / nu. surface tension from the Bond number of water for a = 2.25 in.
Z = front position / a, H = column height / (n^2 a) averaged over 0.05 < x / a < 0.15, outside the film that the no-slip wall holds back, T = n t sqrt(g / a), tau = t sqrt(g / a).
"""
import numpy as np

from vcommon import Clock, Frames, host, numbers, setup, write

def run(lb, a, n2):
    A, U = a.a, a.u / np.sqrt(2 * n2)
    nx, ny, d = int(a.length * A) + 2, int((n2 + a.head) * A) + 2, a.depth
    g, nu = U * U / A, U * A / a.re
    sim = lb.Simulation(shape=(nx, ny, d), lattice="D3Q19", collision=lb.TRT(viscosity=nu), storage="f32", devices=a.device, modules=[lb.FreeSurface(sigma=g * A * A / a.bond if a.bond else 0.0, velocity_clamp=0.35)])
    for f in ("x-", "x+", "y-", "y+"):
        sim.boundary(f, lb.Wall())
    sim.boundary("z-", lb.Periodic())
    sim.boundary("z+", lb.Periodic())
    sim.add(lb.BodyForce((0.0, -g, 0.0)))
    sim.add(lb.Subgrid("smagorinsky", a.cs))
    top = 0.5 + n2 * A
    sim.fill(lb.Box((-1, -1, -1), (A + 0.5, top, d + 1)))
    sim.init("rho", f"where(x < {A + 0.5}, where(y < {top}, 1 + 3*{g}*({top} - y), 1), 1)")
    unit, clock, rows, n = np.sqrt(A / g), Clock(), [], 0
    fr = Frames(a.frames, f"dam_break_n{n2:g}", A=A, n2=n2)
    mass = sim.mass_total()
    speed = lambda: np.sqrt((host(sim, "u")[1:-1, 1:-1].astype(np.float32) ** 2).sum(-1)).mean(2) / U if a.frames else 0
    while True:
        fill = np.asarray(sim.fields["fill_level"].host(), dtype=np.float64).mean(2)[1:-1, 1:-1]
        t = sim.time / unit
        floor = fill[:, :4].max(1)
        front = np.where(floor > 0.5)[0].max() + 1
        rows.append([t, t * np.sqrt(n2), front / A, fill[A // 20:3 * A // 20].mean(0).sum() / (n2 * A)])
        fr.add(t, fill=fill, speed=speed())
        n += 1
        if front >= 0.97 * nx or t > a.time:
            break
        sim.run(int(round(n * 0.025 * unit)) - sim.time)
    for _ in range(a.extra if a.frames else 0):
        n += 1
        sim.run(int(round(n * 0.025 * unit)) - sim.time)
        fr.add(sim.time / unit, fill=np.asarray(sim.fields["fill_level"].host()).mean(2)[1:-1, 1:-1], speed=speed())
    fr.save()
    print(f"n^2 {n2:g}: {nx}x{ny}x{d}, front {rows[-1][2]:.2f} a at T = {rows[-1][1]:.2f}, mass change {sim.mass_total()["mass"] / mass["mass"] - 1:+.1e}, {clock}", flush=True)
    write(a.out / f"dam_break_n{n2:g}.csv", ["tau", "T", "Z", "H"], rows, f"dam break n^2 = {n2:g}, column width {A} cells, Re = {a.re:g}")

def main():
    lb, a = setup(__doc__, n2="1,2", a=160, u=0.08, re=42000.0, bond=445.0, cs=0.17, length=8.0, head=0.5, depth=4, time=8.0, extra=0)
    if a.quick:
        a.n2, a.a, a.time, a.length = "1", 24, 1.0, 5.0
    for n2 in numbers(a.n2):
        run(lb, a, n2)

if __name__ == "__main__":
    main()
