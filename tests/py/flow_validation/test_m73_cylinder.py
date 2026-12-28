import json

import numpy as np
import pytest

import m73_util as U

D2Q9 = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)]
ST1 = dict(cd=(5.57, 5.59), cl=(0.0104, 0.0110), la=(0.0842, 0.0852), dp=(0.1172 / 0.04, 0.1176 / 0.04))
ST2 = dict(cdmax=(3.22, 3.24), clmax=(0.99, 1.01), st=(0.295, 0.305), dp=(2.46, 2.50))
U_BAR = 0.025

def mid(b):
    return 0.5 * (b[0] + b[1])

class Geo:
    def __init__(self, D):
        self.D = D
        self.H = 41 * D // 10
        self.nx, self.ny = 22 * D + 1, self.H + 2
        self.cx, self.cy, self.R = 2.0 * D, 2.0 * D + 0.5, 0.5 * D
        self.jc = 2 * D
        self.i_f, self.i_b = 2 * D - D // 2, 2 * D + D // 2

def build(lb, g, nu, U_bar, outlet="regularised", diag_every=None, interpolated=True):
    sim = lb.Simulation(shape=(g.nx, g.ny, 1), lattice="D2Q9", collision=lb.TRT(viscosity=nu), storage="f32", devices=U.l3_device())
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    U_m = 1.5 * U_bar
    sim.boundary("x-", lb.RegularisedInlet(velocity=(U_m, 0.0, 0.0)))
    sim.boundary("x+", lb.RegularisedOutlet(density=1.0) if outlet == "regularised" else lb.CharacteristicBoundary())
    body = sim.geometry.add(lb.Cylinder((g.cx, g.cy, 0.0), g.R, axis="z"), kind="wall", force=True, interpolated=interpolated)
    diag = None if diag_every is None else sim.diagnostics.add(lb.BodyForce(body, every=diag_every, flush=1000))
    tmp = U.declare_manifest(lb, sim)
    sim.finalize()
    dev = U.read_device(tmp)
    y = np.arange(1, g.H + 1) - 0.5
    with sim.fields["u"].edit() as u:
        u[0, :, 0, :] = 0.0
        u[0, 1:g.H + 1, 0, 0] = 4.0 * U_m * y * (g.H - y) / g.H ** 2
    return sim, body, dev, diag

def host_links(sim, g):
    ct = np.asarray(sim.fields["celltype"].host())[:, :, 0]
    kind = ct & 7
    body = (kind == 1) & (((ct >> 3) & 3) != 0)
    fluid = kind == 0
    n = 0
    for (i, j) in np.argwhere(body):
        for (dx, dy) in D2Q9[1:]:
            if fluid[i + dx, j + dy]:
                n += 1
    ii, jj = np.meshgrid(np.arange(g.nx), np.arange(g.ny), indexing="ij")
    mask_ok = bool(np.array_equal(body, (ii - g.cx) ** 2 + (jj - g.cy) ** 2 <= g.R ** 2 + 1e-6))
    return n, mask_ok

def rho2(sim):
    r = np.asarray(sim.fields["rho"].host(), dtype=np.float64)
    return r.reshape(r.shape[0], r.shape[1])

def dpstar(rho, g, U_bar):
    rf = 0.5 * (rho[g.i_f, g.jc] + rho[g.i_f, g.jc + 1])
    rb = 0.5 * (rho[g.i_b, g.jc] + rho[g.i_b, g.jc + 1])
    return (rf - rb) / (3.0 * U_bar ** 2)

def recirculation(u, g):
    ux = 0.5 * (u[:, g.jc, 0] + u[:, g.jc + 1, 0])
    i0 = int(np.ceil(g.cx + g.R))
    for i in range(i0, g.nx - 1):
        if ux[i] < 0 <= ux[i + 1]:
            xr = i + (-ux[i]) / (ux[i + 1] - ux[i])
            return (xr - (g.cx + g.R)) / g.D * 0.1
    return float("nan")

ROWS1 = [
    ("2d1_D20", 20, "regularised", True, (0.015, 0.015)),
    ("2d1_D40", 40, "regularised", True, (0.010, 0.010)),
    ("2d1_D20_staircase", 20, "regularised", False, None),
    ("2d1_D20_openface", 20, "open", True, None),
]
_R1 = {}
_CACHE1 = {}

def run_2d1(lb, D, outlet, interpolated, tol=1e-6):
    key = (D, outlet, interpolated)
    if key in _CACHE1:
        return _CACHE1[key]
    g = Geo(D)
    nu = U_BAR * D / 20.0
    sim, body, dev, _ = build(lb, g, nu, U_BAR, outlet, interpolated=interpolated)
    n_host, mask_ok = host_links(sim, g)
    chunk = 1000 * (D // 20) ** 2
    max_steps = 800000 * (D // 20) ** 2
    scale = 2.0 / (U_BAR ** 2 * D)
    hist, prev, conv = [], None, False
    while sim.time < max_steps:
        sim.run(chunk)
        f = sim.forces(body)
        cd, cl = scale * float(f["force"][0]), scale * float(f["force"][1])
        hist.append((sim.time, cd, cl))
        if not np.isfinite(cd):
            break
        if prev is not None and abs(cd - prev) / abs(cd) < tol:
            conv = True
            break
        prev = cd
    rho = rho2(sim)
    u = np.asarray(sim.fields["u"].host(), dtype=np.float64)[:, :, 0, :]
    r = dict(D=D, U_bar=U_BAR, nu=nu, tau=0.5 + 3 * nu, mach=1.5 * U_BAR * np.sqrt(3.0), outlet=outlet, interpolated=interpolated,
             steps=sim.time, converged=conv, cd=hist[-1][1], cl=hist[-1][2], dp=dpstar(rho, g, U_BAR), la=recirculation(u, g),
             links_api=int(f["links"]), links_host=n_host, mask_ok=mask_ok, device=dev, warnings=sim.warnings())
    for k in ("cd", "cl", "la", "dp"):
        r[f"err_{k}"] = (r[k] - mid(ST1[k])) / mid(ST1[k])
    r["hist"] = np.array(hist)
    r["ux_axis"] = 0.5 * (u[:, g.jc, 0] + u[:, g.jc + 1, 0])
    _CACHE1[key] = r
    return r

@pytest.mark.full
@pytest.mark.parametrize("tag, D, outlet, interpolated, limits", ROWS1, ids=[r[0] for r in ROWS1])
def test_cylinder_2d1(lb, tag, D, outlet, interpolated, limits):
    r = run_2d1(lb, D, outlet, interpolated)
    _R1[tag] = r
    g = Geo(D)
    U.write_csv(lb, f"cyl_{tag}_history", ["step", "c_D", "c_L"], r["hist"])
    U.write_csv(lb, f"cyl_{tag}_axis", ["x_over_D", "ux_axis_over_Ubar"], np.column_stack([(np.arange(g.nx) - g.cx) / D, r["ux_axis"] / U_BAR]))
    summ = {k: v for k, v in r.items() if not isinstance(v, np.ndarray)}
    summ["tag"] = tag
    if not interpolated:
        summ["err_cd_interpolated_same_setup"] = run_2d1(lb, D, outlet, True)["err_cd"]
    (U.out_dir(lb) / f"cyl_{tag}.json").write_text(json.dumps(summ, indent=1, default=str))
    print(summ)
    assert r["mask_ok"], "cylinder cells differ from the analytic disc"
    assert r["links_api"] == r["links_host"] > 0, f"force links {r['links_api']} against host count {r['links_host']}"
    assert np.isfinite(r["cd"])
    if not interpolated:
        e_i = summ["err_cd_interpolated_same_setup"]
        assert abs(r["err_cd"]) > abs(e_i), f"staircase c_D error {100 * r['err_cd']:+.2f} % not above the interpolated {100 * e_i:+.2f} %"
    if limits is not None:
        assert r["converged"], f"c_D not steady in {r['steps']} steps"
        assert abs(r["err_cd"]) <= limits[0], f"c_D {r['cd']:.4f}: error {100 * r['err_cd']:+.2f} % (limit {100 * limits[0]:.1f} %)"
        assert abs(r["err_dp"]) <= limits[1], f"dP* {r['dp']:.4f}: error {100 * r['err_dp']:+.2f} % (limit {100 * limits[1]:.1f} %)"

ROWS2 = [("2d2_D40", 40, True, "regularised"), ("2d2_D40_openface", 40, False, "open")]
_R2 = {}

def run_2d2(lb, D, outlet="regularised"):
    g = Geo(D)
    nu = 0.01 * (D / 20.0) * (U_BAR / 0.05)
    sim, body, dev, diag = build(lb, g, nu, U_BAR, outlet=outlet, diag_every=max(1, D // 4))
    period_est = D / (0.3 * U_BAR)
    n_settle = int(60 * period_est)
    sim.run(n_settle + int(4 * period_est))
    F = np.asarray(diag.values(), dtype=np.float64)
    scale = 2.0 / (U_BAR ** 2 * D)
    t, cd, cl = F[:, 0], scale * F[:, 1], scale * F[:, 2]
    w = t >= n_settle
    tw, cdw, clw = t[w], cd[w], cl[w]
    c = clw - clw.mean()
    up = np.where((c[:-1] < 0) & (c[1:] >= 0))[0]
    tz = tw[up] - c[up] * (tw[up + 1] - tw[up]) / (c[up + 1] - c[up])
    per = float(np.mean(np.diff(tz)))
    st = D / per / U_BAR
    i_last = int(np.argmax(np.where(tw >= tw[-1] - per, clw, -np.inf)))
    t_target = tw[i_last] + 0.5 * per
    while t_target < sim.time + 1:
        t_target += per
    sim.run(int(round(t_target)) - sim.time)
    dp_half = dpstar(rho2(sim), g, U_BAR)
    r = dict(D=D, U_bar=U_BAR, nu=nu, tau=0.5 + 3 * nu, mach=1.5 * U_BAR * np.sqrt(3.0), outlet=outlet, steps=sim.time, period_steps=per,
             st=st, cdmax=float(cdw.max()), clmax=float(clw.max()), cl_min=float(clw.min()), cd_mean=float(cdw.mean()), dp=dp_half,
             dp_step=sim.time, device=dev, warnings=sim.warnings())
    for k in ("cdmax", "clmax", "st", "dp"):
        r[f"err_{k}"] = (r[k] - mid(ST2[k])) / mid(ST2[k])
    r["series"] = np.column_stack([tw, cdw, clw])
    return r

@pytest.mark.full
@pytest.mark.parametrize("tag, D, judged, outlet", ROWS2, ids=[r[0] for r in ROWS2])
def test_cylinder_2d2(lb, tag, D, judged, outlet):
    r = run_2d2(lb, D, outlet)
    _R2[tag] = r
    U.write_csv(lb, f"cyl_{tag}_series", ["step", "c_D", "c_L"], r["series"])
    summ = {k: v for k, v in r.items() if not isinstance(v, np.ndarray)}
    summ["tag"] = tag
    (U.out_dir(lb) / f"cyl_{tag}.json").write_text(json.dumps(summ, indent=1, default=str))
    print(summ)
    assert np.isfinite(r["cdmax"]) and np.isfinite(r["st"]), "no periodic shedding measured"
    if judged:
        assert abs(r["err_cdmax"]) <= 0.02, f"c_Dmax {r['cdmax']:.4f}: {100 * r['err_cdmax']:+.2f} % (limit 2 %)"
        assert abs(r["err_st"]) <= 0.02, f"St {r['st']:.4f}: {100 * r['err_st']:+.2f} % (limit 2 %)"

@pytest.mark.full
def test_cylinder_plot(lb):
    if not (_R1 or _R2):
        pytest.skip("no cylinder row ran in this session")
    plt = U.plt_mod()
    fig, ax = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    for tag, r in _R1.items():
        h = r["hist"]
        ax[0, 0].plot(h[:, 0] * U_BAR / r["D"], h[:, 1], label=f"{tag}: c_D {r['cd']:.4f} ({100 * r['err_cd']:+.2f} %), dP* {r['dp']:.4f} ({100 * r['err_dp']:+.2f} %)")
        g = Geo(r["D"])
        ax[0, 1].plot((np.arange(g.nx) - g.cx) / r["D"], r["ux_axis"] / U_BAR, label=f"{tag}: L_a {r['la']:.4f} m")
    ax[0, 0].axhspan(*ST1["cd"], color="k", alpha=0.15, label="[ST] Table 3 bounds")
    ax[0, 0].set_ylim(5.4, 5.9)
    ax[0, 0].set_xlabel(r"$t\,\bar U/D$")
    ax[0, 0].set_ylabel("$c_D$ (2D-1)")
    ax[0, 0].legend(fontsize=7)
    ax[0, 1].axhline(0, color="k", lw=0.6)
    ax[0, 1].set_xlim(-2.5, 4)
    ax[0, 1].set_xlabel("(x - x_c) / D on the axis")
    ax[0, 1].set_ylabel(r"$u_x/\bar U$ (2D-1)")
    ax[0, 1].legend(fontsize=7)
    for tag, r in _R2.items():
        s = r["series"]
        tt = s[:, 0] * U_BAR / r["D"]
        ax[1, 0].plot(tt, s[:, 1], label=f"{tag}: c_Dmax {r['cdmax']:.4f}, St {r['st']:.4f}")
        ax[1, 1].plot(tt, s[:, 2], label=f"{tag}: c_Lmax {r['clmax']:.4f}, dP* {r['dp']:.4f}")
    ax[1, 0].axhspan(*ST2["cdmax"], color="k", alpha=0.15, label="[ST] Table 4 c_Dmax bounds")
    ax[1, 1].axhspan(*ST2["clmax"], color="k", alpha=0.15, label="[ST] Table 4 c_Lmax bounds")
    ax[1, 0].set_ylim(3.15, 3.30)
    for a_, yl in ((ax[1, 0], "$c_D$ (2D-2, last 4 periods)"), (ax[1, 1], "$c_L$ (2D-2, last 4 periods)")):
        a_.set_xlabel(r"$t\,\bar U/D$")
        a_.set_ylabel(yl)
        a_.legend(fontsize=7)
    for a_ in ax.flat:
        a_.grid(alpha=0.3)
    fig.suptitle("cylinder in a channel (Schaefer-Turek 2D-1, 2D-2), regularised inlet/outlet, BFL cylinder, D2Q9 TRT f32, Ma 0.065")
    U.save(lb, fig, "cylinder")
