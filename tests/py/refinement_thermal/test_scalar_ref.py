import math
from functools import partial

import numpy as np
import pytest
from pyhelpers import build_output_dir, optional_plt, savetxt_csv

U = 0.05
ALPHA0 = 0.25 * (0.6 - 0.5)
SIG0 = 3.0
X0 = (6.5, 19.5, 19.5)
V1_SHAPE = (64, 40, 40)
V1_LO, V1_HI = (16, 7, 7), (34, 33, 33)
T_MID, T_END = 360, 720
EVERY = 40

TH = dict(a=1.0, b=1.0, c=0.05, d=0.03, e=0.02, f=1.5, g=1e-6, v2=2e-3, v3=1e-4)

out_dir = partial(build_output_dir, name="scalar_ref", env=True)
plt_mod = optional_plt
write_csv = savetxt_csv

def open_or_skip(lb, make, dev):
    try:
        return make()
    except lb.ConfigurationError as e:
        if "device" in str(e).lower():
            pytest.skip(f"device {dev}: {e}")
        raise

def centres(info, n):
    lo = info["lo"]
    return lo - 0.25 + 0.5 * np.arange(n)

def composite(sim, name, dim=3):
    xs, ys, zs, vs, ws, ps = [], [], [], [], [], []
    for info in sim.patches:
        p = info["index"]
        a = np.asarray(sim.field(name, patch=p), dtype=np.float64)
        nx, ny, nz = info["interior"]
        if p == 0:
            ax = [np.arange(nx, dtype=float), np.arange(ny, dtype=float), np.arange(nz, dtype=float)]
            keep = np.ones((nx, ny, nz), dtype=bool)
            for ch in sim.patches:
                if ch["index"] != 0:
                    assert ch["parent"] == 0 and ch["level"] == 1
                    lo, hi = ch["lo"], ch["hi"]
                    keep[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2] if dim == 3 else 1] = False
        else:
            assert info["parent"] == 0 and info["level"] == 1
            ax = [centres({"lo": info["lo"][a_]}, info["interior"][a_]) if (a_ < dim) else np.zeros(1) for a_ in range(3)]
            keep = np.ones((nx, ny, nz), dtype=bool)
        X, Y, Z = np.meshgrid(*ax, indexing="ij")
        xs.append(X[keep]); ys.append(Y[keep]); zs.append(Z[keep]); vs.append(a[keep])
        ws.append(np.full(int(keep.sum()), info["dx"] ** dim)); ps.append(np.full(int(keep.sum()), p))
    return tuple(np.concatenate(v) for v in (xs, ys, zs, vs, ws, ps))

def rel_l2(a, b, w=None):
    w = np.ones_like(a) if w is None else w
    return math.sqrt(float(np.sum(w * (a - b) ** 2)) / float(np.sum(w * b ** 2)))

def analytic(x, y, z, t):
    sx2 = SIG0 ** 2 + 2 * ALPHA0 * (1 - U * U / 0.25) * t
    sy2 = SIG0 ** 2 + 2 * ALPHA0 * t
    amp = SIG0 ** 3 / math.sqrt(sx2 * sy2 * sy2)
    gx = sum(np.exp(-(x - X0[0] - U * t - n * V1_SHAPE[0]) ** 2 / (2 * sx2)) for n in (-1, 0, 1))
    gy = sum(np.exp(-(y - X0[1] - n * V1_SHAPE[1]) ** 2 / (2 * sy2)) for n in (-2, -1, 0, 1, 2))
    gz = sum(np.exp(-(z - X0[2] - n * V1_SHAPE[2]) ** 2 / (2 * sy2)) for n in (-2, -1, 0, 1, 2))
    return amp * gx * gy * gz

def analytic_moments(t):
    sx2 = SIG0 ** 2 + 2 * ALPHA0 * (1 - U * U / 0.25) * t
    sy2 = SIG0 ** 2 + 2 * ALPHA0 * t
    return (X0[0] + U * t, X0[1], X0[2]), (sx2, sy2, sy2), SIG0 ** 3 / math.sqrt(sx2 * sy2 * sy2)

def v1_expr(fine):
    c = (lambda a, b: f"(({a}) - ({b})) * (({a}) - ({b}))")
    X = "(0.5*x - 0.25)" if fine else "x"
    Y = "(0.5*y - 0.25)" if fine else "y"
    Z = "(0.5*z - 0.25)" if fine else "z"
    t = lambda xc: f"exp(-({c(X, xc)} + {c(Y, '19.5')} + {c(Z, '19.5')}) / 18)"
    return f"{t('6.5')} + {t('70.5')}"

def v1_build(lb, dev, grid):
    fine = grid == "fine"
    s = 2 if fine else 1
    shape = tuple(s * n for n in V1_SHAPE)
    sim = lb.Simulation(shape=shape, lattice="D3Q19", collision=lb.SRT(viscosity=0.2 if fine else 0.1), storage="f32", devices=dev,
                        modules=[lb.Thermal(tau=0.7 if fine else 0.6, T0=0.0, T_ref=0.0)])
    sim.init("u", f"{U}, 0, 0")
    sim.init("T", v1_expr(fine))
    if grid == "refined":
        sim.add_refinement(V1_LO, V1_HI)
    return sim

def moments(x, y, z, T, w):
    m = float(np.sum(w * T))
    mu = [float(np.sum(w * c * T)) / m for c in (x, y, z)]
    var = [float(np.sum(w * (c - mm) ** 2 * T)) / m for c, mm in zip((x, y, z), mu)]
    return mu, var

def box_cells(a, lo, hi, s=1):
    return a[s * lo[0]:s * hi[0], s * lo[1]:s * hi[1], s * lo[2]:s * hi[2]]

def v1_lines(sim_ref, sim_c, sim_f, t):
    rows = []
    xc = X0[0] + U * t

    def grid_line(a, dx, off, axis, centre):
        t_axes = [ax for ax in range(3) if ax != axis]
        fr = []
        for ax in t_axes:
            c = (centre[ax] - off) / dx
            i0 = int(math.floor(c))
            fr.append((i0, c - i0))
        res = 0.0
        for d0, d1 in ((0, 0), (1, 0), (0, 1), (1, 1)):
            wgt = (fr[0][1] if d0 else 1 - fr[0][1]) * (fr[1][1] if d1 else 1 - fr[1][1])
            sel = [slice(None)] * 3
            sel[t_axes[0]] = fr[0][0] + d0
            sel[t_axes[1]] = fr[1][0] + d1
            res = res + wgt * a[tuple(sel)]
        return res

    def add(series, a, dx, off, centre_pt):
        for axis, name in ((0, "x"), (1, "y")):
            v = grid_line(a, dx, off, axis, centre_pt)
            co = off + dx * np.arange(a.shape[axis])
            for c, vv in zip(co, v):
                rows.append((series, name, float(c), float(vv)))

    c_pt = (xc, X0[1], X0[2])
    if sim_ref is not None:
        rootT = np.asarray(sim_ref.field("T", patch=0), dtype=np.float64)
        fine = np.repeat(np.repeat(np.repeat(rootT, 2, 0), 2, 1), 2, 2)
        p = np.asarray(sim_ref.field("T", patch=1), dtype=np.float64)
        fine[2 * V1_LO[0]:2 * V1_HI[0], 2 * V1_LO[1]:2 * V1_HI[1], 2 * V1_LO[2]:2 * V1_HI[2]] = p
        add("refined", fine, 0.5, -0.25, c_pt)
    if sim_c is not None:
        add("coarse", np.asarray(sim_c.field("T"), dtype=np.float64), 1.0, 0.0, c_pt)
    if sim_f is not None:
        add("fine", np.asarray(sim_f.field("T"), dtype=np.float64), 0.5, -0.25, c_pt)
    for axis, name in ((0, "x"), (1, "y")):
        co = -0.25 + 0.5 * np.arange(2 * V1_SHAPE[axis])
        pts = [np.full_like(co, c_pt[k]) for k in range(3)]
        pts[axis] = co
        for c, vv in zip(co, analytic(*pts, t)):
            rows.append(("analytic", name, float(c), float(vv)))
    return rows

def v1_rows(lb, dev, with_fine):
    out = out_dir(lb)
    ref = open_or_skip(lb, lambda: v1_build(lb, dev, "refined"), dev)
    cs = v1_build(lb, dev, "coarse")
    fs = v1_build(lb, dev, "fine") if with_fine else None

    def total(sim):
        x, y, z, T, w, p = composite(sim, "T")
        return float(np.sum(w * T))

    M = [(0.0, total(ref))]
    data = {}
    lines = []
    t = 0
    for t_stop in (T_MID, T_END):
        while t < t_stop:
            ref.run(EVERY)
            t += EVERY
            M.append((float(t), total(ref)))
        cs.run(t_stop - (0 if t_stop == T_MID else T_MID))
        if fs is not None:
            fs.run(2 * (t_stop - (0 if t_stop == T_MID else T_MID)))
        d = dict(comp=composite(ref, "T"), box=np.asarray(ref.field("T", patch=1), dtype=np.float64), coarse=np.asarray(cs.field("T"), dtype=np.float64),
                 fine=None if fs is None else np.asarray(fs.field("T"), dtype=np.float64))
        d["u_dev"] = max(float(np.max(np.abs(np.asarray(ref.field("u", patch=p), dtype=np.float64) - np.array([U, 0, 0])))) for p in (0, 1))
        data[t_stop] = d
        lines += [(t_stop,) + r for r in v1_lines(ref, cs, fs, t_stop)]
    return dict(M=np.array(M), data=data, lines=lines, out=out)

def v1_metrics(r, with_fine):
    m = {}
    d_mid, d_end = r["data"][T_MID], r["data"][T_END]
    lo, hi = V1_LO, V1_HI
    xf = [centres({"lo": lo[a]}, 2 * (hi[a] - lo[a])) for a in range(3)]
    Xf, Yf, Zf = np.meshgrid(*xf, indexing="ij")
    ex_f = analytic(Xf, Yf, Zf, T_MID)
    xc = [np.arange(lo[a], hi[a], dtype=float) for a in range(3)]
    Xc, Yc, Zc = np.meshgrid(*xc, indexing="ij")
    ex_c = analytic(Xc, Yc, Zc, T_MID)
    e_ref = rel_l2(d_mid["box"], ex_f)
    e_cs = rel_l2(box_cells(d_mid["coarse"], lo, hi), ex_c)
    m["a"] = e_ref / e_cs
    m["a_parts"] = (e_ref, e_cs)
    x, y, z, T, w, p = d_end["comp"]
    ex = analytic(x, y, z, T_END)
    Xg, Yg, Zg = [g.astype(float).ravel() for g in np.meshgrid(*[np.arange(n, dtype=float) for n in V1_SHAPE], indexing="ij")]
    Tc_end = d_end["coarse"].ravel()
    eb_ref = rel_l2(T, ex, w)
    eb_cs = rel_l2(Tc_end, analytic(Xg, Yg, Zg, T_END))
    m["b"] = eb_ref / eb_cs
    m["b_parts"] = (eb_ref, eb_cs)
    for t, d in ((T_MID, d_mid), (T_END, d_end)):
        x, y, z, T, w, p = d["comp"]
        mu_ex, var_ex, amp = analytic_moments(t)
        xu, yu, zu = [c0 + (c - c0 + 0.5 * n) % n - 0.5 * n for c, c0, n in zip((x, y, z), mu_ex, V1_SHAPE)]
        mu, var = moments(xu, yu, zu, T, w)
        m[f"c_{t}"] = max(abs(a - b) for a, b in zip(mu, mu_ex))
        m[f"c_{t}_axes"] = [a - b for a, b in zip(mu, mu_ex)]
        m[f"e_{t}"] = [v / ve - 1 for v, ve in zip(var, var_ex)]
        m[f"d_{t}"] = float(T.max()) / amp - 1
        m[f"d_{t}_coarse"] = float(d["coarse"].max()) / amp - 1
    m["e"] = max(abs(v) for v in m[f"e_{T_MID}"])
    m["d"] = abs(m[f"d_{T_MID}"])
    m["c"] = max(m[f"c_{T_MID}"], m[f"c_{T_END}"])
    m["g"] = d_end["u_dev"]
    Ms = r["M"]
    m["v2"] = float(np.max(np.abs(Ms[:, 1] - Ms[0, 1])) / Ms[0, 1])
    m["v2_end"] = float((Ms[-1, 1] - Ms[0, 1]) / Ms[0, 1])
    if with_fine:
        f_mid = d_mid["fine"]
        fbox = box_cells(f_mid, lo, hi, 2)
        avg = (lambda a: a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2, a.shape[2] // 2, 2).mean(axis=(1, 3, 5)))
        num = math.sqrt(float(np.sum((avg(d_mid["box"]) - avg(fbox)) ** 2)))
        den = math.sqrt(float(np.sum((box_cells(d_mid["coarse"], lo, hi) - avg(fbox)) ** 2)))
        m["f"] = num / den
    return m

def check_v1(m, with_fine):
    rows = [("V1-a", m["a"], TH["a"]), ("V1-b", m["b"], TH["b"]), ("V1-c", m["c"], TH["c"]), ("V1-d", m["d"], TH["d"]), ("V1-e", m["e"], TH["e"]),
            ("V1-g", m["g"], TH["g"]), ("V2", m["v2"], TH["v2"])]
    if with_fine:
        rows.append(("V1-f", m["f"], TH["f"]))
    return rows

def plot_v1(lb, r, m, tag):
    plt = plt_mod()
    if plt is None:
        return
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for k, (axname, xl) in enumerate((("x", "x"), ("y", "y"))):
        for series, st in (("analytic", "k-"), ("refined", "C0o"), ("coarse", "C1s"), ("fine", "C2^")):
            sel = [(row[3], row[4]) for row in r["lines"] if row[0] == T_MID and row[1] == series and row[2] == axname]
            if sel:
                c, v = zip(*sel)
                ax[k].plot(c, v, st[2:] if len(st) > 2 else "-", color=st[:2] if len(st) > 2 else "k", ms=3, lw=1 if st == "k-" else 0, label=series)
        ax[k].set_xlabel(xl); ax[k].set_ylabel("T"); ax[k].set_title(f"centre line along {axname}, t = {T_MID}"); ax[k].legend()
    ax[2].plot(r["M"][:, 0], (r["M"][:, 1] / r["M"][0, 1] - 1), "o-")
    ax[2].axhline(TH["v2"], color="r", ls="--"); ax[2].axhline(-TH["v2"], color="r", ls="--")
    ax[2].set_xlabel("coarse step"); ax[2].set_ylabel("(M - M0) / M0"); ax[2].set_title("V2 composite total")
    fig.tight_layout()
    fig.savefig(r["out"] / f"v1_{tag}.png", dpi=150, facecolor="white")
    plt.close(fig)

def v1_case(lb, dev, with_fine):
    r = v1_rows(lb, dev, with_fine)
    m = v1_metrics(r, with_fine)
    tag = f"{dev}{'_fine' if with_fine else ''}"
    out = r["out"]
    write_csv(out / f"v1_total_{tag}.csv", ["step", "M"], r["M"])
    with open(out / f"v1_lines_{tag}.csv", "w") as f:
        f.write("t,series,axis,coord,T\n")
        for t, s, a, c, v in r["lines"]:
            f.write(f"{t},{s},{a},{c:.9g},{v:.9g}\n")
    rows = check_v1(m, with_fine)
    with open(out / f"v1_metrics_{tag}.csv", "w") as f:
        f.write("id,value,threshold,pass\n")
        for i, v, th in rows:
            f.write(f"{i},{v:.6g},{th:.6g},{int(v <= th)}\n")
        f.write(f"V1-a parts refined/coarse,{m['a_parts'][0]:.6g},{m['a_parts'][1]:.6g},\n")
        f.write(f"V1-b parts refined/coarse,{m['b_parts'][0]:.6g},{m['b_parts'][1]:.6g},\n")
        f.write(f"V2 end drift,{m['v2_end']:.6g},,\n")
        for t in (T_MID, T_END):
            f.write(f"V1-c axes t={t},{m[f'c_{t}_axes'][0]:.6g},{m[f'c_{t}_axes'][1]:.6g},{m[f'c_{t}_axes'][2]:.6g}\n")
            f.write(f"V1-e axes t={t},{m[f'e_{t}'][0]:.6g},{m[f'e_{t}'][1]:.6g},{m[f'e_{t}'][2]:.6g}\n")
            f.write(f"V1-d refined/coarse t={t},{m[f'd_{t}']:.6g},{m[f'd_{t}_coarse']:.6g},\n")
    plot_v1(lb, r, m, tag)
    for i, v, th in rows:
        print(f"  [{tag}] {i}: {v:.4g} (threshold {th:g})")
    for i, v, th in rows:
        assert v <= th, f"{i}: {v:.4g} > {th:g} ({tag})"
    return m

def test_v1_v2_cpu(lb):
    v1_case(lb, "cpu", with_fine=False)

@pytest.mark.full
def test_v1_v2_gpu_with_uniform_fine(lb):
    v1_case(lb, "gpu", with_fine=True)

TH_, TC_, H_ = 1.5, 0.5, 32

def v3_build(lb, dev, case):
    two_d = case == "A2D"
    shape = (4, 34) if two_d else (4, 34, 4)
    sim = lb.Simulation(shape=shape, lattice="D2Q9" if two_d else "D3Q19", collision=lb.SRT(viscosity=0.1), storage="f32", devices=dev,
                        modules=[lb.Thermal(tau=1.0, T0=1.0, T_ref=1.0)])
    sim.boundary("y-", lb.Wall(temperature=TH_))
    sim.boundary("y+", lb.Wall(temperature=TC_))
    sim.init("T", f"{TH_} + ({TC_} - {TH_}) * (y - 0.5) / {H_} + 0.1 * sin(pi * (y - 0.5) / {H_})")
    if case in ("A", "A2D"):
        sim.add_refinement((0, 12) + (() if two_d else (0,)), (4, 22) + (() if two_d else (4,)))
    else:
        sim.add_refinement((0, 0, 0), (4, 10, 4))
    return sim

def v3_case(lb, dev, case):
    two_d = case == "A2D"
    cs2 = 1.0 / 3.0 if two_d else 0.25
    n = int(math.ceil(16 * H_ ** 2 / (math.pi ** 2 * cs2 * 0.5)))
    sim = open_or_skip(lb, lambda: v3_build(lb, dev, case), dev)
    sim.run(n)
    dim = 2 if two_d else 3
    x, y, z, T, w, p = composite(sim, "T", dim)
    fluid = (y > 0.5) & (y < H_ + 0.5)
    Tex = TH_ + (TC_ - TH_) * (y - 0.5) / H_
    err = np.abs(T - Tex) / (TH_ - TC_)
    emax = float(err[fluid].max())
    out = out_dir(lb)
    tag = f"{case}_{dev}"
    rows = []
    for pp in np.unique(p):
        s = fluid & (p == pp) & (x == x[(p == pp) & fluid].min()) & (z == z[(p == pp) & fluid].min())
        o = np.argsort(y[s])
        rows += [(float(pp), float(a), float(b), float(c), float(d)) for a, b, c, d in zip(y[s][o], T[s][o], Tex[s][o], (T - Tex)[s][o])]
    write_csv(out / f"v3_{tag}.csv", ["patch", "y", "T", "T_ex", "T_minus_Tex"], rows)
    plt = plt_mod()
    if plt is not None:
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        r_ = np.array(rows)
        for pp in np.unique(r_[:, 0]):
            s = r_[:, 0] == pp
            ax[0].plot(r_[s, 1], r_[s, 2], "o", ms=3, label=f"patch {int(pp)}")
            ax[1].plot(r_[s, 1], r_[s, 4], "o", ms=3, label=f"patch {int(pp)}")
        ax[0].plot(r_[:, 1], r_[:, 3], "k-", lw=0.8, label="T_ex")
        ax[0].set_xlabel("y"); ax[0].set_ylabel("T"); ax[0].legend()
        ax[1].set_xlabel("y"); ax[1].set_ylabel("T - T_ex"); ax[1].set_title(f"case {case} {dev}: max |T - T_ex| / dT = {emax:.2e}")
        fig.tight_layout(); fig.savefig(out / f"v3_{tag}.png", dpi=150, facecolor="white"); plt.close(fig)
    print(f"  [V3 {tag}] {n} coarse steps, max |T - T_ex| / (T_h - T_c) = {emax:.3e} (threshold {TH['v3']:g})")
    assert emax <= TH["v3"], f"V3 case {case} {dev}: {emax:.3e}"
    return emax

@pytest.mark.parametrize("dev", ["cpu", "gpu"])
@pytest.mark.parametrize("case", ["A", "B", "A2D"])
def test_v3_conduction_across_interface(lb, case, dev):
    v3_case(lb, dev, case)
