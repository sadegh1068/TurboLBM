import numpy as np

from pyhelpers import build_output_dir, optional_plt, save_png, savetxt_csv

def out_dir(lb):
    return build_output_dir(lb, "cum_q19", env=True)

def shear(lb, device, lattice, kind, k, e, U, n, nu=0.01, amp=5e-3):
    k, e = np.array(k), np.array(e, dtype=float) / np.linalg.norm(e)
    col = lb.Cumulant(viscosity=nu) if kind == "cumulant" else lb.SRT(viscosity=nu)
    sim = lb.Simulation(shape=tuple(n if q else 1 for q in k), lattice=lattice, collision=col, storage="f32", devices=device)
    ph = "2*pi/{}*({})".format(n, "+".join(f"{q}*{x}" for q, x in zip(k, "xyz") if q))
    sim.init("u", ", ".join(f"{U[a]!r} + {float(amp * e[a])!r}*sin({ph})" for a in range(3)))
    X = np.meshgrid(*[np.arange(n if q else 1) for q in k], indexing="ij")
    phase = np.exp(-2j * np.pi / n * sum(q * x for q, x in zip(k, X)))
    k2 = (2 * np.pi / n) ** 2 * float(k @ k)
    T = int(0.8 / (nu * k2))
    a = []
    for steps in (T // 4, T - T // 4):
        sim.run(steps)
        a.append(abs((np.array(sim.field("u"), dtype=np.float64) @ e * phase).mean()))
    return -np.log(a[1] / a[0]) / ((T - T // 4) * k2) / nu - 1.0

def test_shear_waves(lb, device):
    u3 = (0.1, 0.1, 0.1)
    rows = [
        ("axis, at rest", (0, 1, 0), (1, 0, 0), (0.0, 0.0, 0.0), 48, 0.01),
        ("axis, u = 0.1 each", (0, 1, 0), (1, 0, 0), u3, 48, 0.01),
        ("diagonal 110, at rest", (1, 1, 0), (0, 0, 1), (0.0, 0.0, 0.0), 48, 0.01),
        ("diagonal 110, in plane, u = 0.1 each", (1, 1, 0), (1, -1, 0), u3, 48, 0.01),
        ("diagonal 110, along z, u = 0.05 each", (1, 1, 0), (0, 0, 1), (0.05,) * 3, 48, 0.01),
        ("diagonal 110, along z, u = 0.1 each", (1, 1, 0), (0, 0, 1), u3, 48, 0.035),
        ("diagonal 111, at rest", (1, 1, 1), (1, -1, 0), (0.0, 0.0, 0.0), 48, 0.015),
    ]
    data = []
    for i, (name, k, e, U, n, lim) in enumerate(rows):
        r = [shear(lb, device, *c, k, e, U, n) for c in (("D3Q19", "cumulant"), ("D3Q27", "cumulant"), ("D3Q19", "srt"))]
        data.append([i] + r)
        print(f"{name:38s} nu error: D3Q19 cumulant {r[0]:+.2%}, D3Q27 cumulant {r[1]:+.2%}, D3Q19 SRT {r[2]:+.2%}")
    savetxt_csv(out_dir(lb) / "shear_waves.csv", ["row", "cumulant_d3q19", "cumulant_d3q27", "srt_d3q19"], data)
    for (name, *_, lim), r in zip(rows, data):
        assert abs(r[1]) < lim, (name, r)
        assert abs(r[2]) < 0.005, (name, r)
    assert data[1][3] < -0.02 and data[3][3] < -0.04
    rest = data[2][1]
    for V in (0.1, -0.1):
        r = shear(lb, device, "D3Q19", "cumulant", (1, 1, 0), (0, 0, 1), (0.1, V, 0.0), 48)
        print(f"mean flow (0.1, {V}, 0): {r:+.2%}, predicted {-3 * 0.1 * V + rest:+.2%}")
        assert abs(r - rest + 3 * 0.1 * V) < 0.004, (V, r, rest)

def test_wet_face_channel(lb, device):
    H, U, nu, L = 16, 0.02, 0.1, 96
    res = {}
    for kind, col in (("cumulant", lb.Cumulant(viscosity=nu)), ("trt", lb.TRT(viscosity=nu))):
        sim = lb.Simulation(shape=(L, H + 2, 1), lattice="D3Q19", collision=col, storage="f32", devices=device)
        sim.boundary("y-", lb.Wall())
        sim.boundary("y+", lb.Wall())
        sim.boundary("x-", lb.RegularisedInlet((U, 0.0, 0.0)))
        sim.boundary("x+", lb.RegularisedOutlet(density=1.0))
        sim.init("u", f"{U}, 0, 0")
        sim.run(12000)
        u = np.array(sim.field("u"), dtype=np.float64)[:, 1:-1, 0, 0]
        rho = np.array(sim.field("rho"), dtype=np.float64).reshape(L, H + 2)[:, 1:-1].mean(1)
        y = np.arange(1, H + 1)
        um = u[70].mean()
        p = 6 * um * (y - 0.5) * (H + 0.5 - y) / H**2
        grad = -(rho[80] - rho[60]) / 20 / 3 / (12 * nu * um / H**2)
        res[kind] = (np.abs(u[70] - p).max() / um, grad, um / U)
        print(f"wet-face channel {kind}: profile error {res[kind][0]:.2%}, pressure gradient / parabola {grad:.4f}, flux / inlet {um / U:.4f}")
    assert res["cumulant"][0] < 0.015 and abs(res["cumulant"][1] - 1.0) < 0.03
    assert abs(res["cumulant"][1] - res["trt"][1]) < 0.01

def test_sound_wave(lb, device):
    n, nu = 64, 0.01
    for bulk in (1.0, 1.5):
        sim = lb.Simulation(shape=(n, 1, 1), lattice="D3Q19", collision=lb.Cumulant(viscosity=nu, bulk_rate=bulk), storage="f32", devices=device)
        sim.init("rho", f"1 + 1e-3*cos(2*pi*x/{n})")
        k = 2 * np.pi / n
        half = n * 3**0.5 / 2
        t, a = [], []
        for _ in range(400):
            sim.run(5)
            r = np.array(sim.field("rho"), dtype=np.float64).reshape(n)
            t.append(sim.time)
            a.append((r * np.cos(k * np.arange(n))).mean() * 2)
        t, a = np.array(t, dtype=float), np.array(a)
        pk = [np.abs(a[(t >= (m - 0.5) * half) & (t < (m + 0.5) * half)]).max() for m in range(1, int(t[-1] / half))]
        G = -np.polyfit(np.arange(1, len(pk) + 1) * half, np.log(pk), 1)[0] / (0.5 * k * k)
        zeta, want = G - 4.0 / 3.0 * nu, 2.0 / 9.0 * (1.0 / bulk - 0.5)
        print(f"omega_2 {bulk}: zeta {zeta:.5f}, formula {want:.5f}")
        assert abs(zeta / want - 1.0) < 0.03

def test_taylor_green(lb, device):
    N, U0 = 32, 0.1
    k = f"2*pi/{N}"
    a = [f"({k}*({q} + 0.5))" for q in "xyz"]
    out, steps = {}, np.arange(1, 13) * 100
    for nu in (0.005, 1e-5):
        for lattice, kind in (("D3Q19", "cumulant"), ("D3Q27", "cumulant"), ("D3Q19", "srt")):
            col = lb.Cumulant(viscosity=nu) if kind == "cumulant" else lb.SRT(viscosity=nu)
            sim = lb.Simulation(shape=(N, N, N), lattice=lattice, collision=col, storage="f32", devices=device, health=False)
            sim.init("u", f"{U0}*sin{a[0]}*cos{a[1]}*cos{a[2]}, -{U0}*cos{a[0]}*sin{a[1]}*cos{a[2]}, 0")
            sim.init("rho", f"1 + {3 * U0**2 / 16}*(cos(2*{a[0]}) + cos(2*{a[1]}))*(cos(2*{a[2]}) + 2)")
            E = []
            for _ in steps:
                sim.run(100)
                with np.errstate(all="ignore"):
                    E.append((np.array(sim.field("u"), dtype=np.float64) ** 2).sum(-1).mean() / (U0**2 / 4))
            out[f"{lattice}_{kind}_nu{nu:g}"] = np.array(E)
    savetxt_csv(out_dir(lb) / "taylor_green.csv", ["step"] + list(out), np.column_stack([steps] + [np.where(np.isfinite(v), v, np.nan) for v in out.values()]))
    plt = optional_plt()
    if plt is not None:
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
        for ax, nu in zip(axs, (0.005, 1e-5)):
            for lab, st in (("D3Q19_cumulant", "o"), ("D3Q27_cumulant", "-"), ("D3Q19_srt", "--")):
                v = out[f"{lab}_nu{nu:g}"]
                ax.plot(steps, np.where(np.isfinite(v) & (v < 2), v, np.nan), st, label=lab.replace("_", " "))
            ax.set_title(rf"$\nu$ = {nu:g}")
            ax.set_xlabel("step")
            ax.set_ylabel("$E/E_0$")
            ax.legend()
        save_png(out_dir(lb) / "taylor_green.png", fig)
    for name, v in out.items():
        print(name, " ".join(f"{q:.4f}" for q in v[[2, 5, 8, 11]]))
    hi = [out[f"{c}_nu0.005"] for c in ("D3Q19_cumulant", "D3Q27_cumulant")]
    assert np.abs(hi[0] - hi[1]).max() < 0.02
    lo = out["D3Q19_cumulant_nu1e-05"]
    assert np.isfinite(lo).all() and lo.max() <= 1.0 and lo[-1] > 0.02
    with np.errstate(all="ignore"):
        assert not (out["D3Q19_srt_nu1e-05"][-1] < 1.0)
