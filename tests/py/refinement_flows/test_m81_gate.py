from functools import partial

import numpy as np
import pytest
from pyhelpers import optional_plt, save_png, savetxt_csv, build_output_dir

DEV = "auto"

out_dir = partial(build_output_dir, name="m8_1")
plt_mod = optional_plt

def write_csv(lb, name, header, rows):
    savetxt_csv(out_dir(lb) / f"{name}.csv", header, rows)

def save(lb, fig, name):
    save_png(out_dir(lb) / f"{name}.png", fig)

def covered_mask(sim, pid):
    info = sim.patches[pid]
    m = np.zeros((info["interior"][0], info["interior"][1]), dtype=bool)
    for ch in sim.patches:
        if ch["index"] != 0 and ch["parent"] == pid:
            m[ch["lo"][0]:ch["hi"][0], ch["lo"][1]:ch["hi"][1]] = True
    return m

def composite_mass(sim):
    m = 0.0
    for info in sim.patches:
        rho = sim.field("rho", patch=info["index"])[:, :, 0].astype(np.float64)
        m += info["dx"] ** 2 * rho[~covered_mask(sim, info["index"])].sum()
    return m

def vorticity(u, dx):
    return np.gradient(u[..., 1], dx, axis=0) - np.gradient(u[..., 0], dx, axis=1)

def coarsen2(a):
    return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])

def composite_vorticity(u_c, u_f, lo, hi):
    om = np.kron(vorticity(u_c, 1.0), np.ones((2, 2)))
    om[2 * lo[0]:2 * hi[0], 2 * lo[1]:2 * hi[1]] = vorticity(u_f, 0.5)
    return om

def core_and_peak(om):
    pk = float(om.max())
    nx, ny = om.shape
    i, j = np.unravel_index(int(np.argmax(om)), om.shape)
    sx, sy = nx // 2 - i, ny // 2 - j
    w = np.roll(om, (sx, sy), axis=(0, 1))
    w = np.where(w > 0.3 * pk, w, 0.0)
    x = 0.5 * (np.arange(nx) - sx) - 0.25
    y = 0.5 * (np.arange(ny) - sy) - 0.25
    return float((w.sum(axis=1) @ x) / w.sum()), float((w.sum(axis=0) @ y) / w.sum()), pk

VX = dict(Nx=64, Ny=64, nu=0.04, U0=0.05, beta=0.02, rc=6.0, xc=18.0, yc=32.0, lo=(24, 16), hi=(48, 48))
MASS_BOUND = 1e-6
REFL_BOUND = 0.01

def _vortex_exprs(fine):
    X = "(0.5*x - 0.25)" if fine else "x"
    Y = "(0.5*y - 0.25)" if fine else "y"
    dx_ = f"(({X} - xc) / rc)"
    dy_ = f"(({Y} - yc) / rc)"
    g = f"exp(-0.5 * ({dx_} * {dx_} + {dy_} * {dy_}))"
    u = f"U0 - beta * {dy_} * {g}, beta * {dx_} * {g}"
    rho = f"1.0 - 1.5 * beta * beta * exp(-({dx_} * {dx_} + {dy_} * {dy_}))"
    return u, rho

def _vortex_sim(lb, shape, nu, fine, refine):
    sim = lb.Simulation(shape=shape, lattice="D2Q9", collision=lb.Regularised(viscosity=nu, sigma=0.9), devices=DEV)
    consts = {k: VX[k] for k in ("U0", "beta", "rc", "xc", "yc")}
    u, rho = _vortex_exprs(fine)
    sim.init("u", u, **consts)
    sim.init("rho", rho, **consts)
    if refine:
        sim.add_refinement(VX["lo"], VX["hi"])
    return sim

def test_vortex_through_interface_gate(lb):
    Nx, Ny, nu, lo, hi = VX["Nx"], VX["Ny"], VX["nu"], VX["lo"], VX["hi"]
    mr = _vortex_sim(lb, (Nx, Ny), nu, fine=False, refine=True)
    ref = _vortex_sim(lb, (2 * Nx, 2 * Ny), 2.0 * nu, fine=True, refine=False)
    unc = _vortex_sim(lb, (Nx, Ny), nu, fine=False, refine=False)

    amp_p = 1.5 * VX["beta"] ** 2
    out = np.ones((Nx, Ny), dtype=bool)
    out[lo[0] - 2:hi[0] + 2, lo[1] - 2:hi[1] + 2] = False
    xx, yy = np.meshgrid(np.arange(Nx), np.arange(Ny), indexing="ij")

    rows = []
    every, total = 50, 800
    for t in range(0, total + 1, every):
        if t > 0:
            mr.run(every)
            ref.run(2 * every)
            unc.run(every)
        u_c = mr.field("u", patch=0)[:, :, 0, :]
        u_f = mr.field("u", patch=1)[:, :, 0, :]
        u_r = ref.field("u", patch=0)[:, :, 0, :]
        u_rc = np.stack([coarsen2(u_r[..., 0]), coarsen2(u_r[..., 1])], axis=-1)
        u_rf = u_r[2 * lo[0]:2 * hi[0], 2 * lo[1]:2 * hi[1]]
        x_mr, y_mr, pk_mr = core_and_peak(composite_vorticity(u_c, u_f, lo, hi))
        x_rf, y_rf, pk_rf = core_and_peak(composite_vorticity(u_rc, u_rf, lo, hi))
        x_un, y_un, pk_un = core_and_peak(np.kron(vorticity(unc.field("u", patch=0)[:, :, 0, :], 1.0), np.ones((2, 2))))
        rho_c = mr.field("rho", patch=0)[:, :, 0].astype(np.float64)
        rho_rc = coarsen2(ref.field("rho", patch=0)[:, :, 0].astype(np.float64))
        far = out & ((xx - x_rf) ** 2 + (yy - y_rf) ** 2 > (3 * VX["rc"]) ** 2)
        refl = float(np.max(np.abs(rho_c - rho_rc)[far])) / amp_p
        rows.append([t, x_mr, y_mr, pk_mr, x_rf, y_rf, pk_rf, x_un, y_un, pk_un, refl, composite_mass(mr)])
    a = np.asarray(rows)
    write_csv(lb, "vortex_gate", ["t", "x_mr", "y_mr", "wpk_mr", "x_ref", "y_ref", "wpk_ref", "x_unc", "y_unc", "wpk_unc",
                                  "refl_mr", "mass_mr"], a)

    t = a[:, 0]
    dpos = np.hypot(a[:, 1] - a[:, 4], a[:, 2] - a[:, 5])
    dpos_u = np.hypot(a[:, 7] - a[:, 4], a[:, 8] - a[:, 5])
    dpk = np.abs(a[:, 3] / a[:, 6] - 1.0)
    dpk_u = np.abs(a[:, 9] / a[:, 6] - 1.0)
    win = t >= 150
    refl = a[win, 10].max()
    dm = np.abs(a[:, 11] - a[0, 11]) / a[0, 11]
    print(f"\n  [vortex] max core offset {dpos.max():.4f} cells (uniform coarse {dpos_u.max():.4f}), "
          f"max peak-vorticity dev {dpk.max():.4%} (uniform coarse {dpk_u.max():.4%}), "
          f"max reflection (t >= 150) {refl:.4%} of the dip {amp_p:.2e}, mass drift {dm.max():.3e}")

    plt = plt_mod()
    if plt is not None:
        fig, ax = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
        ax[0, 0].plot(t, a[:, 1], "o-", label="refined")
        ax[0, 0].plot(t, a[:, 4], "k--", label="uniform fine")
        ax[0, 0].plot(t, a[:, 7], ":", label="uniform coarse")
        ax[0, 0].axhspan(lo[0] - 0.5, hi[0] - 0.5, color="0.9", label="fine patch")
        ax[0, 0].set(xlabel="coarse step", ylabel="core x (coarse cells)", title="vortex core position")
        ax[0, 1].plot(t, a[:, 3], "o-", label="refined")
        ax[0, 1].plot(t, a[:, 6], "k--", label="uniform fine")
        ax[0, 1].plot(t, a[:, 9], ":", label="uniform coarse")
        ax[0, 1].set(xlabel="coarse step", ylabel="peak vorticity", title="peak vorticity")
        ax[1, 0].plot(t[1:], a[1:, 10], "o-", label="refined vs uniform fine")
        ax[1, 0].axvspan(0, 150, color="0.92", label="start-up, excluded")
        ax[1, 0].axhline(REFL_BOUND, color="r", ls="--", lw=1, label="bound")
        ax[1, 0].set(xlabel="coarse step", ylabel="max |rho - rho_ref| / dip", title="pressure difference outside the patch")
        ax[1, 1].semilogy(t[1:], np.maximum(dm[1:], 1e-12), "o-", label="refined")
        ax[1, 1].axhline(MASS_BOUND, color="r", ls="--", lw=1, label="bound")
        ax[1, 1].set(xlabel="coarse step", ylabel="|M - M0| / M0", title="composite mass drift")
        for x in ax.flat:
            x.grid(True, alpha=0.3)
            x.legend(fontsize=8, framealpha=0.9)
        save(lb, fig, "vortex_gate")

    assert dpos.max() < 0.25, f"vortex core off the uniform-fine run by {dpos.max():.3f} coarse cells"
    assert dpk.max() < 0.02, f"peak vorticity off the uniform-fine run by {dpk.max():.3%}"
    assert dpos.max() <= dpos_u.max(), f"refined core offset {dpos.max():.3f} worse than uniform coarse {dpos_u.max():.3f}"
    assert dpk.max() <= dpk_u.max(), f"refined peak vorticity error {dpk.max():.3%} worse than uniform coarse {dpk_u.max():.3%}"
    assert refl < REFL_BOUND, f"reflected pressure {refl:.3%} of the vortex dip"
    assert dm.max() < MASS_BOUND, f"composite mass drift {dm.max():.3e}"

@pytest.mark.parametrize("coll", ["trt", "mrt_trt"])
def test_channel_refined_wall_layers(lb, coll):
    Nx, Ny, k = 16, 24, 5
    H = Ny - 2
    nu = 0.1
    u_max = 0.04
    fx = 8.0 * nu * u_max / (H * H)
    steps = 6000

    sfx = "" if coll == "trt" else "_" + coll
    sim = lb.Simulation(shape=(Nx, Ny), lattice="D2Q9", collision=lb.TRT(viscosity=nu) if coll == "trt" else lb.MRT(preset="trt", viscosity=nu), devices=DEV)
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.add(lb.BodyForce((fx, 0.0, 0.0)))
    sim.add_refinement((0, 0), (Nx, k))
    sim.add_refinement((0, Ny - k), (Nx, Ny))
    sim.run(steps)

    def analytic(y):
        s = y - 0.5
        return fx / (2.0 * nu) * s * (H - s)

    ys, us, lv = [], [], []
    for p in sim.patches:
        u = sim.field("u", patch=p["index"])[:, :, 0, 0].astype(np.float64)
        y = p["origin"][1] + np.arange(p["interior"][1]) * p["dx"]
        keep = (y > 0.5) & (y < 0.5 + H) & ~covered_mask(sim, p["index"]).any(axis=0)
        ys.append(y[keep]); us.append(u[:, keep].mean(axis=0)); lv.append(np.full(keep.sum(), p["level"]))
    y = np.concatenate(ys); u = np.concatenate(us); lev = np.concatenate(lv)
    o = np.argsort(y); y, u, lev = y[o], u[o], lev[o]
    ua = analytic(y)
    err = float(np.max(np.abs(u - ua))) / u_max
    print(f"\n  [channel wall layers, {coll}] profile err {err:.4%}")

    write_csv(lb, f"channel_wall_layers_profile{sfx}", ["y", "u", "u_analytic", "level"], np.column_stack([y, u, ua, lev]))
    plt = plt_mod()
    if plt is not None:
        fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
        yy = np.linspace(0.5, 0.5 + H, 200)
        ax[0].plot(analytic(yy) / u_max, yy, "k-", lw=1, label="analytic")
        ax[0].plot(u[lev == 0] / u_max, y[lev == 0], "o", ms=4, label="coarse core")
        ax[0].plot(u[lev == 1] / u_max, y[lev == 1], "s", ms=3, label="fine wall layers")
        ax[0].set(xlabel="u / u_max", ylabel="y (coarse cells)", title="Poiseuille profile")
        ax[1].plot(y, (u - ua) / u_max, "o-", ms=3)
        ax[1].axhline(0.0005, color="r", ls="--", lw=1, label="bound")
        ax[1].set(xlabel="y (coarse cells)", ylabel="(u - u_analytic) / u_max", title="profile error")
        for yb in (k - 0.5, Ny - k - 0.5):
            ax[0].axhline(yb, color="0.6", ls="--", lw=0.8)
            ax[1].axvline(yb, color="0.6", ls="--", lw=0.8)
        for x in ax:
            x.grid(True, alpha=0.3)
            x.legend(fontsize=8)
        save(lb, fig, f"channel_wall_layers{sfx}")

    assert err < 0.0005, f"wall-layer channel profile error {err:.3%} of u_max"

def test_channel_refined_wall_layers_runtime_magic(lb):
    Nx, Ny, k, nu, u_max = 16, 24, 5, 0.1, 0.04
    H = Ny - 2
    fx = 8.0 * nu * u_max / (H * H)

    def channel(col):
        sim = lb.Simulation(shape=(Nx, Ny), lattice="D2Q9", collision=col, devices=DEV)
        sim.boundary("y-", lb.Wall())
        sim.boundary("y+", lb.Wall())
        sim.add(lb.BodyForce((fx, 0.0, 0.0)))
        sim.add_refinement((0, 0), (Nx, k))
        sim.add_refinement((0, Ny - k), (Nx, Ny))
        return sim

    a = channel(lb.TRT(viscosity=nu, magic=0.25))
    b = channel(lb.TRT(viscosity=nu))
    b.set_parameter("trt_lambda", [0.25])
    a.run(6000)
    b.run(6000)
    for p in a.patches:
        ua = a.field("u", patch=p["index"])[:, :, 0, 0].astype(np.float64)
        ub = b.field("u", patch=p["index"])[:, :, 0, 0].astype(np.float64)
        assert np.max(np.abs(ua - ub)) < 1e-6 * u_max, f"patch {p['index']}: runtime Lambda differs from built-in Lambda"
        y = p["origin"][1] + np.arange(p["interior"][1]) * p["dx"]
        keep = (y > 0.5) & (y < 0.5 + H) & ~covered_mask(a, p["index"]).any(axis=0)
        s = y[keep] - 0.5
        err = np.max(np.abs(ua[:, keep].mean(axis=0) - fx / (2.0 * nu) * s * (H - s))) / u_max
        assert err < 0.0005, f"patch {p['index']}: profile error {err:.3%} of u_max with Lambda = 1/4"

def test_acoustic_pulse_reflection(lb):
    Nx, Ny = 256, 8
    lo, hi = (100, 0), (160, Ny)
    A, x0, sig = 1e-3, 60.0, 4.0
    cs = 1.0 / np.sqrt(3.0)
    nu = 0.01
    g = "exp(-0.5 * ((x - x0) / sig) * ((x - x0) / sig))"
    consts = {"A": A, "x0": x0, "sig": sig, "cs": cs}

    def make(refine):
        sim = lb.Simulation(shape=(Nx, Ny), lattice="D2Q9", collision=lb.SRT(viscosity=nu), devices=DEV)
        sim.init("rho", f"1.0 + A * {g}", **consts)
        sim.init("u", f"cs * A * {g}, 0", **consts)
        if refine:
            sim.add_refinement(lo, hi)
        return sim

    mr, un = make(True), make(False)

    def upstream(sim):
        rho = sim.field("rho", patch=0)[20:95, :, 0].astype(np.float64).mean(axis=1) - 1.0
        ux = sim.field("u", patch=0)[20:95, :, 0, 0].astype(np.float64).mean(axis=1)
        return 0.5 * (rho - ux / cs)

    rows = []
    every, total = 20, 340
    for t in range(0, total + 1, every):
        if t > 0:
            mr.run(every); un.run(every)
        wm_mr, wm_un = upstream(mr), upstream(un)
        rows.append([t, float(np.max(np.abs(wm_un))), float(np.max(np.abs(wm_mr - wm_un)))])
    a = np.asarray(rows)
    write_csv(lb, "acoustic_pulse_reflection", ["t", "wminus_upstream_unc", "wminus_reflected_upstream"], a)
    R = float(a[:, 2].max()) / A
    start = float(a[1:, 1].max()) / A
    print(f"\n  [acoustic pulse] reflection max|dw-|/A upstream {R:.3e}; start-up w- of the uniform run {start:.3e}")

    plt = plt_mod()
    if plt is not None:
        fig, ax = plt.subplots(figsize=(6, 4.2), constrained_layout=True)
        ax.semilogy(a[1:, 0], np.maximum(a[1:, 2] / A, 1e-9), "o-", label="|w- refined - w- uniform|, x in [20, 95)")
        ax.semilogy(a[1:, 0], np.maximum(a[1:, 1] / A, 1e-9), ":", label="|w-| uniform (start-up wave)")
        ax.axhline(0.01, color="r", ls="--", lw=1, label="bound 1 %")
        ax.set(xlabel="coarse step", ylabel="max / A", title="reflected wave upstream of the patch")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        save(lb, fig, "acoustic_pulse_reflection")

    assert start > 1e-4, "upstream probe saw no wave at all"
    assert mr.patches[1]["step"] == 2 * total, "fine patch did not sub-cycle"
    assert R < 0.01, f"reflection {R:.3%} of the incident amplitude"
