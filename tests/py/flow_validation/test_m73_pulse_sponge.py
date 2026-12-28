import json

import numpy as np
import pytest

import m73_util as U

N, B, EPS_P, NU = 200, 10.0, 1e-3, 1e-5
CS = 1.0 / np.sqrt(3.0)
T_END, T_WIN, EVERY = 2000, 1000, 5
LO, HI = 41, 159
NBIG = 800
TT_A, TT_B, RATIO_MAX = 0.43, 1.0, 0.5
_RES = {}
_REF = {}

def omega():
    return 1.0 / (3 * NU + 0.5)

ROWS = [("walls", 0, 0.0, False), ("sponge_T40_chi1", 40, 1.0, False), ("sponge_T40_chiXS", 40, 4.0 / omega() - 0.001, False),
        ("open", 0, 0.0, True)]

def rho_of(sim):
    r = np.asarray(sim.fields["rho"].host(), dtype=np.float64)
    return r.reshape(r.shape[0], r.shape[1])

def make(lb, n, T, chi, open_faces):
    sim = lb.Simulation(shape=(n, n, 1), lattice="D2Q9", collision=lb.SRT(viscosity=NU), storage="f32", devices=U.l3_device())
    for f in ("x-", "x+", "y-", "y+"):
        sim.boundary(f, lb.CharacteristicBoundary() if open_faces else lb.Wall())
    if T > 0:
        sim.sponge(faces=["x-", "x+", "y-", "y+"], thickness=T, strength=chi)
    c = 0.5 * (n - 1)
    sim.init("rho", f"1 + {EPS_P}*exp(-{float(np.log(2) / B ** 2)!r}*((x - {c})*(x - {c}) + (y - {c})*(y - {c})))")
    tmp = U.declare_manifest(lb, sim)
    sim.finalize()
    return sim, U.read_device(tmp)

def reference(lb):
    if not _REF:
        sim, dev = make(lb, NBIG, 0, 0.0, False)
        o = (NBIG - N) // 2
        ts, cen = [0], [rho_of(sim)[o + LO:o + HI, o + LO:o + HI].copy()]
        while sim.time < T_WIN:
            sim.run(EVERY)
            ts.append(sim.time)
            cen.append(rho_of(sim)[o + LO:o + HI, o + LO:o + HI].copy())
        _REF.update(t=np.array(ts), cen=np.array(cen), device=dev)
    return _REF

def run_row(lb, T, chi, open_faces):
    sim, dev = make(lb, N, T, chi, open_faces)
    fluid = np.ones((N, N), bool)
    if not open_faces:
        fluid[[0, -1], :] = False
        fluid[:, [0, -1]] = False
    R0 = rho_of(sim)
    ts, el2, cen = [0], [float(np.sqrt(((R0[fluid] - 1) ** 2).mean()))], [R0[LO:HI, LO:HI].copy()]
    while sim.time < T_END:
        sim.run(EVERY)
        R = rho_of(sim)
        ts.append(sim.time)
        el2.append(float(np.sqrt(((R[fluid] - 1) ** 2).mean())))
        if sim.time <= T_WIN:
            cen.append(R[LO:HI, LO:HI].copy())
    return dict(t=np.array(ts), el2=np.array(el2), cen=np.array(cen), device=dev, warnings=sim.warnings())

def windows(T):
    return {"front": ((98.5 - T - 2 * B) / CS, (98.5 - 2 * B) / CS), "peak": ((98.5 - T) / CS, 98.5 / CS)}

@pytest.mark.full
@pytest.mark.parametrize("tag, T, chi, open_faces", ROWS, ids=[r[0] for r in ROWS])
def test_pulse_sponge(lb, tag, T, chi, open_faces):
    ref = reference(lb)
    r = run_row(lb, T, chi, open_faces)
    assert np.array_equal(r["t"][:len(ref["t"])], ref["t"])
    diff = np.abs(r["cen"] - ref["cen"]).max(axis=(1, 2))
    ring = np.ones((HI - LO, HI - LO), bool)
    ring[1:-1, 1:-1] = False
    A = float(np.abs(ref["cen"][:, ring] - 1).max())
    tt = 2 * CS * r["t"] / N
    e_a, e_b = np.interp(TT_A, tt, r["el2"]), np.interp(TT_B, tt, r["el2"])
    expo = {}
    for name, (a, b) in windows(T or 40).items():
        m = (r["t"] >= a) & (r["t"] <= b)
        expo[name] = float(np.polyfit(np.log(tt[m]), np.log(r["el2"][m]), 1)[0])
    res = dict(tag=tag, T=T, chi=chi, open=open_faces, ratio=float(e_b / e_a), el2_tt043=float(e_a), el2_tt100=float(e_b),
               exponent_front=expo["front"], exponent_peak=expo["peak"], R=float(diff.max() / A), A=A, el2_end=float(r["el2"][-1]),
               finite=bool(np.isfinite(r["el2"]).all()), device=r["device"], ref_device=ref["device"], nu=NU, omega=omega(), warnings=r["warnings"])
    _RES[tag] = dict(res, t=r["t"], tt=tt, el2=r["el2"], diff=diff)
    U.write_csv(lb, f"pulse_{tag}", ["step", "t_tilde", "E_L2"], np.column_stack([r["t"], tt, r["el2"]]))
    U.write_csv(lb, f"pulse_{tag}_difference", ["step", "max_abs_rho_minus_ref_central"], np.column_stack([ref["t"], diff]))
    (U.out_dir(lb) / f"pulse_{tag}.json").write_text(json.dumps(res, indent=1, default=str))
    print(res)
    assert res["finite"], f"{tag}: not finite"
    if tag == "walls":
        assert res["ratio"] > 1.0, f"control: walls E_L2(1.0) / E_L2(0.43) = {res['ratio']:.3f}, expected > 1"
    elif T > 0:
        assert res["ratio"] <= RATIO_MAX, f"{tag}: E_L2(1.0) / E_L2(0.43) = {res['ratio']:.3f} above {RATIO_MAX}"

@pytest.mark.full
def test_pulse_sponge_plot(lb):
    if not _RES:
        pytest.skip("no pulse row ran in this session")
    plt = U.plt_mod()
    fig, ax = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    for tag, r in _RES.items():
        lab = f"{tag}: E(1.0)/E(0.43) {r['ratio']:.3f}, slope front {r['exponent_front']:.2f} / peak {r['exponent_peak']:.2f}"
        ax[0].loglog(r["tt"][1:], r["el2"][1:], label=lab)
        ax[1].semilogy(r["t"][:len(r["diff"])], np.maximum(r["diff"] / r["A"], 1e-9), label=f"{tag}: R {r['R']:.3g}")
    for x in (TT_A, TT_B):
        ax[0].axvline(x, color="k", lw=0.6)
    ax[0].set_xlabel(r"$\tilde t = 2 c_s t / 200$ (eq. 67)")
    ax[0].set_ylabel(r"$E_{L2}$ (eq. 68)")
    ax[0].set_ylim(1e-8, 1e-3)
    ax[0].legend(fontsize=7)
    ax[1].set_xlabel("step")
    ax[1].set_ylabel(r"max $|\rho-\rho_{ref}|$ / A in the central region (reported)")
    ax[1].legend(fontsize=7)
    for a_ in ax:
        a_.grid(alpha=0.3, which="both")
    fig.suptitle(f"2D acoustic pulse, D2Q9 SRT nu = {NU}, sponge (type II, 40 cells) / walls / open faces (vertical lines: t~ = 0.43 and 1.0)")
    U.save(lb, fig, "pulse_sponge")
