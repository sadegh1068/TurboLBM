import numpy as np
import pytest

from pyhelpers import build_output_dir, optional_plt, savetxt_csv, save_png

CS = 3.0**-0.5
LAT = ["D3Q27"]

@pytest.fixture(params=["D3Q27", "D3Q19"], autouse=True)
def lattice(request):
    LAT[0] = request.param
    yield request.param
    LAT[0] = "D3Q27"

def out_dir(lb):
    return build_output_dir(lb, "cum_ref" if LAT[0] == "D3Q27" else "cum_ref_d3q19", env=True)

def coords(sim, patch, axis):
    info = sim.patches[patch]
    return info["origin"][axis] + np.arange(info["interior"][axis]) * info["dx"]

def line(sim, name, patch=0, comp=None):
    a = sim.field(name, patch=patch)
    a = a[:, a.shape[1] // 2, a.shape[2] // 2]
    return np.array(a if comp is None else a[..., comp], dtype=np.float64).reshape(a.shape[0])

def bulk_rate_at(level, root):
    return 1.0 / (0.5 + 2.0**level * (1.0 / root - 0.5))

def test_viscosity_on_each_level(lb, device):
    nu, H, umax = 0.1, 32, 0.02
    fx = 8.0 * nu * umax / H**2
    sim = lb.Simulation(shape=(4, H + 2, 4), lattice=LAT[0], collision=lb.Cumulant(viscosity=nu), devices=device)
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.add(lb.BodyForce((fx, 0.0, 0.0)))
    p1 = sim.add_refinement((0, 7, 0), (4, 27, 4))
    p2 = sim.add_refinement((0, 12, 0), (8, 28, 8), parent=p1)
    sim.run(12000)
    rows, curves = [], []
    for p in (0, p1, p2):
        y = coords(sim, p, 1)
        u = np.array(sim.field("u", patch=p)[0, :, 0, 0], dtype=np.float64)
        if p == 0:
            sel = (y >= 2) & (y <= 5)
        elif p == p1:
            sel = (y >= 8) & (y <= 12)
        else:
            sel = np.ones_like(y, dtype=bool)
        c2 = np.polyfit(y[sel], u[sel], 2)[0]
        rows.append([p, -fx / (2.0 * c2), -fx / (2.0 * c2) / nu - 1.0])
        curves.append((p, y, u))
    out = out_dir(lb)
    savetxt_csv(out / "viscosity_levels.csv", ["level", "nu_measured", "relative_error"], rows)
    savetxt_csv(out / "viscosity_profile.csv", ["level", "y", "ux"], np.concatenate([np.column_stack([np.full(y.size, p), y, u]) for p, y, u in curves]))
    plt = optional_plt()
    if plt is not None:
        fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
        s = np.linspace(0.5, H + 0.5, 200)
        ax.plot(s, fx / (2 * nu) * (s - 0.5) * (H + 0.5 - s), "k-", lw=1, label="analytic")
        for p, y, u in curves:
            ax.plot(y, u, "osd"[p], ms=4 - p, label=f"level {p}")
        ax.set_xlabel("y (root cells)")
        ax.set_ylabel("$u_x$")
        ax.legend()
        save_png(out / "viscosity_profile.png", fig)
    for level, nu_m, err in rows:
        print(f"level {level:.0f}: nu {nu_m:.5f} ({err:+.2%})")
        assert abs(err) < 0.01, rows
    for p, y, u in curves:
        sel = (y > 0.5) & (y < H + 0.5) & ((p > 0) | (y < 6.5) | (y > 27.5))
        off = np.abs(u - fx / (2 * nu) * (y - 0.5) * (H + 0.5 - y))[sel].max() / umax
        print(f"level {p}: profile within {off:.3%} of umax")
        assert off < 1e-3

NX, XC, S0, AMP = 256, 48.0, 8.0, 1e-3
P1, P2 = (88, 168), (40, 120)

def pulse(lb, device, nu, bulk, level=None, collision=None):
    f = 1 if level is None else 2**level
    mk = collision or (lambda v, w: lb.Cumulant(viscosity=v, bulk_rate=w))
    sim = lb.Simulation(shape=(NX * f, 4, 4), lattice=LAT[0], collision=mk(nu * f, bulk_rate_at(level or 0, bulk)), devices=device)
    x = "x" if f == 1 else f"((x + 0.5)/{f} - 0.5)"
    g = f"{AMP}*exp(-((({x}) - {XC})/{S0})**2)"
    sim.init("rho", f"1 + {g}")
    sim.init("u", f"{CS!r}*{g}, 0, 0")
    if level is None:
        p1 = sim.add_refinement((P1[0], 0, 0), (P1[1], 4, 4))
        sim.add_refinement((P2[0], 0, 0), (P2[1], 8, 8), parent=p1)
    return sim

def on_root(a, level):
    f = 2**level
    return a.reshape(-1, f).mean(axis=1)

@pytest.mark.parametrize("bulk", [0.4, 1.0, 1.6])
def test_wave_crosses_level_boundary(lb, device, bulk):
    nu = 0.01
    D = 0.5 * (4.0 / 3.0 * nu + 2.0 / 9.0 * (1.0 / bulk - 0.5))
    steps = {"inside": 140, "past": 270}
    ref, fine = pulse(lb, device, nu, bulk), pulse(lb, device, nu, bulk, level=1)
    x = np.arange(NX, dtype=np.float64)
    out = out_dir(lb)
    cols, t0, res = [x], 0, {}
    for name, t in steps.items():
        ref.run(t - t0)
        fine.run(2 * (t - t0))
        t0 = t
        a = (line(ref, "rho") - 1.0) / AMP
        b = on_root((line(fine, "rho") - 1.0) / AMP, 1)
        s2 = S0**2 + 4.0 * D * t
        peak = S0 / np.sqrt(s2)
        th = peak * np.exp(-((x - XC - CS * t) ** 2) / s2)
        cols += [a, b, th]
        behind = x < XC + CS * t - 4.0 * np.sqrt(s2)
        res[name] = dict(peak=a.max() / peak - 1.0, peak_fine=b.max() / peak - 1.0, err=np.abs(a - b).max() / peak, refl=np.abs(a[behind] - b[behind]).max() / peak)
        print(f"bulk {bulk} {name}: peak vs theory {res[name]['peak']:+.2%} (uniform fine {res[name]['peak_fine']:+.2%}), max difference from uniform fine {res[name]['err']:.2%}, reflected {res[name]['refl']:.2%}")
    savetxt_csv(out / f"wave_bulk{bulk}.csv", ["x"] + [f"{q}_{n}" for n in steps for q in ("refined", "uniform_fine", "analytic")], np.column_stack(cols))
    plt = optional_plt()
    if plt is not None:
        fig, axs = plt.subplots(2, 1, figsize=(7, 5), sharex=True, layout="constrained")
        for i, (ax, name) in enumerate(zip(axs, steps)):
            ax.axvspan(*P1, color="0.92")
            ax.axvspan(108, 148, color="0.82")
            ax.plot(x, cols[3 + 3 * i], "k-", lw=1, label="analytic")
            ax.plot(x, cols[2 + 3 * i], "--", lw=1.2, label="uniform fine")
            ax.plot(x, cols[1 + 3 * i], ".", ms=3, label="refined")
            ax.set_ylabel(r"$\delta\rho/A$, " + name)
        axs[0].legend()
        axs[1].set_xlabel("x (root cells); grey: refined levels 1 and 2")
        save_png(out / f"wave_bulk{bulk}.png", fig)
    for name, r in res.items():
        assert abs(r["peak"]) < 0.01, res
        assert r["err"] < 0.01, res
        assert r["refl"] < 0.002, res

def vortex(lb, device, kind, fine, storage="f32", subgrid=None, n=48, uniform=False):
    f = 2 if fine else 1
    nu, U0, b, rc, xc, yc = 0.02, 0.05, 0.02, 5.0, 12.0, n / 2 - 0.5
    col = lb.Cumulant(viscosity=nu * f, bulk_rate=bulk_rate_at(f - 1, 1.0)) if kind == "cumulant" else lb.SRT(viscosity=nu * f)
    sim = lb.Simulation(shape=(n * f, n * f, 4), lattice=LAT[0], collision=col, storage=storage, devices=device)
    if subgrid is not None:
        sim.add(subgrid)
    X, Y = (("x", "y") if f == 1 else ("(0.5*x - 0.25)", "(0.5*y - 0.25)"))
    r2 = f"((({X} - {xc})/{rc})**2 + (({Y} - {yc})/{rc})**2)"
    sim.init("u", f"{U0} - {b}*(({Y} - {yc})/{rc})*exp(-0.5*{r2}), {b}*(({X} - {xc})/{rc})*exp(-0.5*{r2}), 0")
    sim.init("rho", f"1 - 1.5*{b}**2*exp(-{r2})")
    if not fine and not uniform:
        sim.add_refinement((18, 10, 0), (34, 38, 4))
    return sim

def vortex_errors(lb, device, kind):
    runs = {"refined": vortex(lb, device, kind, False), "coarse": vortex(lb, device, kind, False, uniform=True), "fine": vortex(lb, device, kind, True)}
    out, t0 = {}, 0
    for where, t in (("inside", 280), ("past", 600)):
        u = {}
        for k, s in runs.items():
            s.run((t - t0) * (2 if k == "fine" else 1))
            a = np.array(s.field("u")[:, :, 0, :2], dtype=np.float64)
            u[k] = a if k != "fine" else a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2, 2).mean(axis=(1, 3))
        t0 = t
        out[where] = [np.abs(u[k] - u["fine"]).max() / 0.02 for k in ("refined", "coarse")]
    return out

def test_vortex_against_uniform_fine(lb, device):
    e = {k: vortex_errors(lb, device, k) for k in ("srt", "cumulant")}
    rows = [[i, j] + e[k][w] for i, k in enumerate(e) for j, w in enumerate(("inside", "past"))]
    savetxt_csv(out_dir(lb) / "vortex_errors.csv", ["collision (0 srt; 1 cumulant)", "time (0 inside; 1 past)", "refined", "uniform_coarse"], rows)
    for k in e:
        print(k, {w: [f"{q:.3%}" for q in v] for w, v in e[k].items()})
    for w in ("inside", "past"):
        assert e["cumulant"][w][0] < 0.02, e
        assert e["cumulant"][w][0] < 1.5 * max(e["srt"][w][0], 0.002), e

@pytest.mark.parametrize("model,const", [("wale", 0.45), ("smagorinsky", 0.17)])
def test_subgrid_three_levels(lb, device, model, const):
    N, U0, nu = 32, 0.05, 0.004

    def tgv(level=None):
        f = 1 if level is None else 2**level
        sim = lb.Simulation(shape=(N * f,) * 3, lattice=LAT[0], collision=lb.Cumulant(viscosity=nu * f, bulk_rate=bulk_rate_at(level or 0, 1.0)), devices=device)
        sim.add(lb.Subgrid(model, const))
        k = f"2*pi/{N * f}"
        a = [f"({k}*({q} + 0.5))" for q in "xyz"]
        sim.init("u", f"{U0}*sin{a[0]}*cos{a[1]}*cos{a[2]}, -{U0}*cos{a[0]}*sin{a[1]}*cos{a[2]}, 0")
        sim.init("rho", f"1 + {3 * U0**2 / 16}*(cos(2*{a[0]}) + cos(2*{a[1]}))*(cos(2*{a[2]}) + 2)")
        if level is None:
            p1 = sim.add_refinement((8, 8, 8), (24, 24, 24))
            sim.add_refinement((8, 8, 8), (24, 24, 24), parent=p1)
        return sim

    ref, fine, coarse = tgv(), tgv(1), tgv(0)
    lo, hi = 10, 22
    root = (slice(lo, hi),) * 3

    def fine_on_root(a):
        n = a.shape[0] // 2
        return a.reshape((n, 2, n, 2, n, 2) + a.shape[3:]).mean(axis=(1, 3, 5))

    rows = []
    for _ in range(10):
        ref.run(40)
        fine.run(80)
        coarse.run(40)
        ur, uc, uf = [np.array(s.field("u"), dtype=np.float64) for s in (ref, coarse, fine)]
        uf = fine_on_root(uf)
        E = [(u**2).sum(-1).mean() / (U0**2 / 4) for u in (ur, uc, uf)]
        d = [np.sqrt((((u - uf)[root]) ** 2).sum(-1).mean() / (uf[root] ** 2).sum(-1).mean()) for u in (ur, uc)]
        nu1 = nuf = np.nan
        if model == "wale":
            n1 = np.array(ref.field("wale_nu_t", patch=1), dtype=np.float64).reshape((32,) * 3)
            nf = np.array(fine.field("wale_nu_t"), dtype=np.float64).reshape((2 * N,) * 3)
            ring = np.ones((32,) * 3, dtype=bool)
            ring[8:24, 8:24, 8:24] = False
            inner = np.zeros_like(ring)
            inner[4:28, 4:28, 4:28] = True
            ring &= inner
            nu1, nuf = n1[ring].mean(), nf[16:48, 16:48, 16:48][ring].mean()
        rows.append([ref.time] + E + d + [nu1, nuf])
    rows = np.array(rows)
    out = out_dir(lb)
    savetxt_csv(out / f"{model}.csv", ["step", "E_refined", "E_uniform_coarse", "E_uniform_fine", "du_refined", "du_uniform_coarse", "nut_level1", "nut_uniform_fine"], rows)
    plt = optional_plt()
    if plt is not None:
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
        axs[0].plot(rows[:, 0], 100 * rows[:, 4], "o-", label="refined, 3 levels")
        axs[0].plot(rows[:, 0], 100 * rows[:, 5], "s--", label="uniform coarse")
        axs[0].set_ylabel("velocity difference from uniform fine, rms (%)")
        axs[1].plot(rows[:, 0], rows[:, 6], "o", label="refined, level 1")
        axs[1].plot(rows[:, 0], rows[:, 7], "-", label="uniform fine")
        axs[1].set_ylabel(r"mean WALE $\nu_t$ (level 1 lattice units)")
        for ax in axs:
            ax.set_xlabel("root step")
            ax.legend()
        save_png(out / f"{model}.png", fig)
    print(f"max rms velocity difference in the patch: refined {rows[:, 4].max():.2%}, uniform coarse {rows[:, 5].max():.2%}; nu_t level 1 / uniform fine {rows[:, 6] / rows[:, 7]}; E {rows[-1, 1:4]}")
    assert rows[-1, 3] < 0.9
    assert (rows[1:6, 4] < 0.65 * rows[1:6, 5]).all() and (rows[:, 4] < 0.8 * rows[:, 5]).all(), rows
    if model != "wale":
        return
    assert np.abs(rows[:, 6] / rows[:, 7] - 1.0).max() < 0.05, rows
    n2 = np.array(ref.field("wale_nu_t", patch=2))
    assert np.isfinite(n2).all() and n2.max() > 0

def test_rest_state(lb, device):
    sim = lb.Simulation(shape=(20, 20, 20), lattice=LAT[0], collision=lb.Cumulant(viscosity=0.01), devices=device)
    p1 = sim.add_refinement((5, 5, 5), (15, 15, 15))
    sim.run(20)
    for p in (0, p1):
        assert np.all(sim.field("rho", patch=p) == 1.0) and np.all(sim.field("u", patch=p) == 0.0)

@pytest.mark.parametrize("storage,subgrid", [("f16s_sr", None), ("f16c_sr", None), ("f32", "smagorinsky")])
def test_other_subgrid_and_storage(lb, device, storage, subgrid):
    sg = lb.Subgrid("smagorinsky", 0.2) if subgrid else None
    a, b = vortex(lb, device, "cumulant", False), vortex(lb, device, "cumulant", False, storage=storage, subgrid=sg)
    a.run(280)
    b.run(280)
    for p in (0, 1):
        d = np.abs(np.array(a.field("u", patch=p)) - np.array(b.field("u", patch=p))).max() / 0.02
        print(f"{storage} {subgrid} patch {p}: {d:.2%}")
        assert 0.0 < d < 0.02

def test_bulk_rate_at_run_time(lb, device):
    a, b, c = pulse(lb, device, 0.01, 1.6), pulse(lb, device, 0.01, 1.0), pulse(lb, device, 0.01, 1.0)
    b.finalize()
    b.set_parameter("cum_omega_bulk", [1.6])
    for s in (a, b, c):
        s.run(100)
    for p in range(3):
        assert a.field("rho", patch=p).tobytes() == b.field("rho", patch=p).tobytes()
        assert a.field("rho", patch=p).tobytes() != c.field("rho", patch=p).tobytes()
    for s in (a, b):
        for level in range(3):
            assert f"omega_2 {bulk_rate_at(level, 1.6):.6g}" in s.describe()

def test_refusals_kept(lb, device):
    sim = lb.Simulation(shape=(16, 16, 16), lattice="D3Q15", collision=lb.Cumulant(viscosity=0.05), devices=device)
    sim.add_refinement((4, 4, 4), (12, 12, 12))
    with pytest.raises(lb.ConfigurationError, match="CUM-8"):
        sim.finalize()
    sim = lb.Simulation(shape=(16, 16, 16), lattice=LAT[0], collision=lb.Cumulant(viscosity=0.05), storage="f16s", devices=device)
    sim.add_refinement((4, 4, 4), (12, 12, 12))
    with pytest.raises(lb.ConfigurationError, match="CUM-8"):
        sim.finalize()
