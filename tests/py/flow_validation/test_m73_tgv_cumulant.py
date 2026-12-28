import json

import numpy as np
import pytest

import m73_util as U

U0 = 0.05
REF_PEAK_TOL, REF_TIME_TOL = 0.15, 0.10
ROWS = [
    ("N64_none", 64, None, None), ("N64_wale", 64, "wale", None), ("N128_none", 128, None, None), ("N128_wale", 128, "wale", None),
    ("N64_nu1e-5", 64, None, 1e-5),
]
_RES = {}

def _smooth(y, w=9):
    k = np.ones(w) / w
    return np.convolve(np.pad(y, w // 2, mode="edge"), k, "valid")

def reference():
    e = np.genfromtxt(U.DATA / "ref_DeBonis_Fig4a_eps.csv", delimiter=",", names=True)
    E = np.genfromtxt(U.DATA / "ref_DeBonis_Fig3a_Ek.csv", delimiter=",", names=True)
    re = _smooth(e["eps_Ek"])
    i = int(np.argmax(re))
    return dict(t_eps=e["t_star"], eps=re, t_E=E["t_star"], E=E["E_k"], peak=float(re[i]), tp=float(e["t_star"][i]))

def run_tgv(lb, device, N, subgrid, nu=None, tend=20.0):
    L = N / (2 * np.pi)
    nu = U0 * L / 1600.0 if nu is None else nu
    S = max(1, N * 20 // 64)
    nsteps = int(np.ceil(tend * L / U0 / S)) * S
    sim = lb.Simulation(shape=(N, N, N), lattice="D3Q27", collision=lb.Cumulant(viscosity=nu), storage="f32", devices=device)
    if subgrid == "wale":
        sim.add(lb.Subgrid("wale", 0.5))
    k = f"{1.0 / L!r}"
    sim.init("rho", f"1 + 3*{U0}*{U0}/16*(cos(2*{k}*x) + cos(2*{k}*y))*(cos(2*{k}*z) + 2)")
    sim.init("u", f"{U0}*sin({k}*x)*cos({k}*y)*cos({k}*z), -{U0}*cos({k}*x)*sin({k}*y)*cos({k}*z), 0")
    tmp = U.declare_manifest(lb, sim)
    sim.finalize()
    dev = U.read_device(tmp)

    def sample():
        R = np.asarray(sim.fields["rho"].host(), dtype=np.float64)
        R = R[..., 0] if R.ndim == 4 else R
        V = np.asarray(sim.fields["u"].host(), dtype=np.float64)
        uu = (V ** 2).sum(-1)
        umax = float(np.sqrt(uu.max())) if np.isfinite(uu).all() else float("nan")
        return float(0.5 * (R * uu).mean()) / U0 ** 2, umax

    rows = [(0, 0.0, *sample())]
    fail, st = None, 0
    while st < nsteps:
        ts = st * U0 / L
        k = 1 if 5.0 <= ts < 13.0 else 4
        k = min(k, (nsteps - st) // S)
        sim.run(k * S)
        st += k * S
        E, um = sample()
        rows.append((st, st * U0 / L, E, um))
        if not (np.isfinite(E) and np.isfinite(um) and um < 0.3):
            fail = st * U0 / L
            break
    A = np.array(rows)
    return dict(A=A, N=N, nu=nu, tau=0.5 + 3 * nu, steps=int(A[-1, 0]), fail=fail, device=dev,
                warnings=sim.warnings())

@pytest.mark.full
@pytest.mark.parametrize("tag, N, subgrid, nu", ROWS, ids=[r[0] for r in ROWS])
def test_tgv_cumulant(lb, tag, N, subgrid, nu):
    ref = reference()
    r = run_tgv(lb, U.l3_device(), N, subgrid, nu)
    A = r["A"]
    t, E = A[:, 1], A[:, 2]
    eps = -np.gradient(E, t)
    ok = t > 0.5
    ip = int(np.argmax(np.where(ok, eps, -1.0)))
    dE = E / 0.125 - np.interp(t, ref["t_E"], ref["E"]) / 0.125
    r.update(t=t, E=E, eps=eps, peak=float(eps[ip]), tp=float(t[ip]), peak_dev=float(eps[ip] / ref["peak"] - 1), tp_dev=float(t[ip] / ref["tp"] - 1),
             dEmax=float(np.abs(dE).max()), dEmax_t=float(t[int(np.argmax(np.abs(dE)))]), umax=float(np.nanmax(A[:, 3])))
    _RES[tag] = r
    U.write_csv(lb, f"tgv_{tag}", ["step", "t_star", "Ek_over_u0sq", "umax", "eps"], np.column_stack([A, eps]))
    summ = {k: r[k] for k in ("N", "nu", "tau", "steps", "fail", "device", "peak", "tp", "peak_dev", "tp_dev", "dEmax", "dEmax_t", "umax")}
    summ.update(tag=tag, subgrid=subgrid, ref_peak=ref["peak"], ref_tp=ref["tp"])
    (U.out_dir(lb) / f"tgv_{tag}.json").write_text(json.dumps(summ, indent=1, default=str))
    print(summ)
    assert r["fail"] is None and np.isfinite(A).all(), f"{tag}: not finite / |u| >= 0.3 at t* = {r['fail']}"
    assert t[-1] >= 20.0 - 1e-9
    if N == 128:
        assert abs(r["peak_dev"]) <= REF_PEAK_TOL, f"{tag}: eps peak {r['peak']:.5f} is {100 * r['peak_dev']:+.1f} % from {ref['peak']:.5f} (limit 15 %)"
        assert abs(r["tp_dev"]) <= REF_TIME_TOL, f"{tag}: peak time {r['tp']:.2f} is {100 * r['tp_dev']:+.1f} % from {ref['tp']:.2f} (limit 10 %)"

@pytest.mark.full
def test_tgv_cumulant_plot(lb):
    if not _RES:
        pytest.skip("no Taylor-Green row ran in this session")
    ref = reference()
    plt = U.plt_mod()
    fig, ax = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    sty = {"N64_none": ("tab:red", "-"), "N64_wale": ("tab:orange", "--"), "N128_none": ("tab:green", "-"), "N128_wale": ("tab:blue", "--"),
           "N64_nu1e-5": ("tab:gray", ":")}
    for tag, r in _RES.items():
        c, ls = sty[tag]
        lab = f"{tag}: peak {100 * r['peak_dev']:+.1f} %, t {r['tp']:.2f}"
        ax[0].plot(r["t"], r["E"], color=c, ls=ls, label=tag)
        ax[1].plot(r["t"], r["eps"], color=c, ls=ls, label=lab)
        ax[2].plot(r["t"], r["E"] / 0.125 - np.interp(r["t"], ref["t_E"], ref["E"]) / 0.125, color=c, ls=ls, label=tag)
    ax[0].plot(ref["t_E"], ref["E"], "k-", lw=1.2, label="ref. (digitised DeBonis Fig. 3a)")
    ax[1].plot(ref["t_eps"], ref["eps"], "k-", lw=1.2, label=f"ref. (DeBonis Fig. 4a): {ref['peak']:.5f} at {ref['tp']:.2f}")
    ax[1].axhspan(ref["peak"] * (1 - REF_PEAK_TOL), ref["peak"] * (1 + REF_PEAK_TOL), color="k", alpha=0.07)
    ax[1].axvspan(ref["tp"] * (1 - REF_TIME_TOL), ref["tp"] * (1 + REF_TIME_TOL), color="k", alpha=0.07)
    ax[0].set_ylim(0, 0.14)
    ax[1].set_ylim(-0.001, 0.02)
    ax[2].set_ylim(-0.15, 0.15)
    for a_, yl in zip(ax, ("$E_k$ (units of $u_0^2$)", r"$\varepsilon=-dE_k/dt^*$", r"$E_k/E_{k0}-$ ref (reported)")):
        a_.set_xlabel("$t^*$")
        a_.set_ylabel(yl)
        a_.set_xlim(0, 20)
        a_.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=7, loc="upper left")
    fig.suptitle("Taylor-Green Re 1600, D3Q27 cumulant, f32 (shaded: N = 128 limits, peak 15 %, time 10 %)")
    U.save(lb, fig, "tgv_cumulant")
