import re
import time
from functools import partial

import numpy as np
import pytest
from pyhelpers import build_output_dir, optional_plt

U = 0.05
RE = 20.0
DEVICES = ("cpu", "gpu")

out_dir = partial(build_output_dir, name="ibb_ref", env=True)
plt_mod = optional_plt

C2 = dict(shape=(160, 40), centre=(50.3, 20.15), R=5.0, patch=((30, 8), (90, 32)))
C2_MIN = ((43, 13), (59, 29))
C3 = dict(shape=(96, 32, 32), centre=(28.3, 16.15, 15.9), R=4.0, patch=((16, 6, 6), (48, 26, 26)))

def build(lb, case, dim, dev, grid, interpolated=True, patch=None):
    s = 2 if grid == "fine" else 1
    shape = tuple(s * n for n in case["shape"])
    R = s * case["R"]
    centre = tuple(s * c + (0.5 if s == 2 else 0.0) for c in case["centre"])
    nu = U * 2.0 * R / RE
    lat = "D2Q9" if dim == 2 else "D3Q19"
    sim = lb.Simulation(shape=shape if dim == 3 else shape + (1,), lattice=lat, collision=lb.TRT(viscosity=nu), storage="f32", devices=dev)
    sim.boundary("x-", lb.EquilibriumBoundary(density=1.0, velocity=(U, 0.0, 0.0)))
    sim.boundary("x+", lb.CharacteristicBoundary())
    if dim == 2:
        body = sim.geometry.add(lb.Cylinder((centre[0], centre[1], 0.0), R, axis="z"), kind="wall", force=True, interpolated=interpolated)
        sim.init("u", f"{U}, 0")
    else:
        body = sim.geometry.add(lb.Sphere(centre, R), kind="wall", force=True, interpolated=interpolated)
        sim.init("u", f"{U}, 0, 0")
    if grid == "refined":
        lo, hi = patch or case["patch"]
        sim.add_refinement(lo, hi)
    sim.finalize()
    return sim, body, 2.0 * R

def cd_cl(sim, body, D, dim):
    f = sim.forces(body)["force"]
    area = D if dim == 2 else np.pi * D * D / 4.0
    k = 2.0 / (U * U * area)
    return k * float(f[0]), k * float(f[1])

def run_2d(lb, dev, grid, interpolated=True, patch=None, tag=""):
    t0 = time.perf_counter()
    sim, body, D = build(lb, C2, 2, dev, grid, interpolated, patch)
    m = 2 if grid == "fine" else 1
    hist = []
    while sim.time < 20000 * m:
        sim.run(1000 * m)
        cd, cl = cd_cl(sim, body, D, 2)
        hist.append((sim.time / m * U / (C2["R"] * 2.0), cd, cl))
        assert np.isfinite(cd)
    d = sim.describe()
    entries = [l for l in d.splitlines() if l.startswith("boundary.interpolated:")]
    np.savetxt(out_dir(lb) / f"cyl2d_{dev}_{grid}{tag}{'' if interpolated else '_stair'}_history.csv", np.array(hist), delimiter=",", header="t_U_over_D,c_D,c_L", comments="")
    return dict(cd=cd, cl=cl, hist=np.array(hist), steps=sim.time, entries=entries, sim=sim, wall=time.perf_counter() - t0,
                drift=cd / hist[-6][1] - 1.0)

_R2 = {}

def case2(lb, dev, key):
    if (dev, key) not in _R2:
        grid, interp = {"fine": ("fine", True), "refined": ("refined", True), "refined_stair": ("refined", False), "coarse": ("coarse", True),
                        "refined_min": ("refined", True), "refined_min_stair": ("refined", False)}[key]
        mn = key.startswith("refined_min")
        _R2[(dev, key)] = run_2d(lb, dev, grid, interp, C2_MIN if mn else None, "_min" if mn else "")
    return _R2[(dev, key)]

T3 = 2000
_R3 = {}

def case3(lb, dev, grid):
    if (dev, grid) not in _R3:
        sim, body, D = build(lb, C3, 3, dev, "refined" if grid == "refined_stair" else grid, grid != "refined_stair")
        m = 2 if grid == "fine" else 1
        hist = []
        for _ in range(T3 // 250):
            sim.run(250 * m)
            cd, cl = cd_cl(sim, body, D, 3)
            hist.append((sim.time / m * U / (C3["R"] * 2.0), cd, cl))
        umax = 0.0
        pids = [0] if grid == "fine" else [p["index"] for p in sim.patches]
        for p in pids:
            u = np.asarray(sim.field("u", patch=p), dtype=np.float64)
            umax = max(umax, float(np.max(np.linalg.norm(u, axis=-1))))
        entries = [l for l in sim.describe().splitlines() if l.startswith("boundary.interpolated:")]
        _R3[(dev, grid)] = dict(cd=cd, cl=cl, hist=np.array(hist), umax=umax, entries=entries)
    return _R3[(dev, grid)]

def test_refined_ibb_declared_and_crossing_refused(lb, device):
    sim = lb.Simulation(shape=(40, 24, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.05), devices=device)
    sim.geometry.add(lb.Cylinder((20.3, 12.15, 0.0), 3.0, axis="z"), kind="wall", interpolated=True)
    sim.add_refinement((10, 4), (30, 20))
    sim.run(4)
    line = [l for l in sim.describe().splitlines() if l.startswith("boundary.interpolated:")]
    assert len(line) == 1 and int(line[0].split()[1]) > 0
    bad = lb.Simulation(shape=(40, 24, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.05), devices=device)
    bad.geometry.add(lb.Cylinder((11.0, 12.15, 0.0), 3.0, axis="z"), kind="wall", interpolated=True)
    bad.add_refinement((10, 4), (30, 20))
    with pytest.raises(lb.ConfigurationError, match="BND-16"):
        bad.finalize()

@pytest.mark.full
@pytest.mark.parametrize("dev", DEVICES)
def test_cylinder_2d_refined_vs_uniform_fine(lb, dev):
    ref = case2(lb, dev, "fine")
    rib = case2(lb, dev, "refined")
    rst = case2(lb, dev, "refined_stair")
    crs = case2(lb, dev, "coarse")
    e_ib = rib["cd"] / ref["cd"] - 1.0
    e_st = rst["cd"] / ref["cd"] - 1.0
    e_cr = crs["cd"] / ref["cd"] - 1.0
    print(f"\n[{dev}] c_D: uniform fine IBB {ref['cd']:.5f}, refined IBB {rib['cd']:.5f} ({100 * e_ib:+.3f} %), refined staircase {rst['cd']:.5f} "
          f"({100 * e_st:+.3f} %), uniform coarse IBB {crs['cd']:.5f} ({100 * e_cr:+.3f} %); |c_L| {abs(ref['cl']):.2e} {abs(rib['cl']):.2e}; "
          f"drift over 25 D/U {ref['drift']:+.1e} {rib['drift']:+.1e} {rst['drift']:+.1e} {crs['drift']:+.1e}; wall s {ref['wall']:.0f} {rib['wall']:.0f} {rst['wall']:.0f} {crs['wall']:.0f}; {rib['entries']}")
    assert rib["entries"] and int(rib["entries"][0].split()[1]) > 0
    assert not rst["entries"] or int(rst["entries"][0].split()[1]) == 0
    assert abs(e_ib) <= 0.010
    assert abs(e_ib) <= 0.5 * abs(e_st)

@pytest.mark.full
def test_cylinder_2d_minimum_clearance(lb):
    ref = case2(lb, "cpu", "fine")
    rmin, smin = case2(lb, "cpu", "refined_min"), case2(lb, "cpu", "refined_min_stair")
    e_ib, e_st = rmin["cd"] / ref["cd"] - 1.0, smin["cd"] / ref["cd"] - 1.0
    e_ib0, e_st0 = case2(lb, "cpu", "refined")["cd"] / ref["cd"] - 1.0, case2(lb, "cpu", "refined_stair")["cd"] / ref["cd"] - 1.0
    print(f"\n[cpu] minimum patch {C2_MIN}: refined IBB {100 * e_ib:+.3f} % (patch of (a): {100 * e_ib0:+.3f} %), refined staircase {100 * e_st:+.3f} % "
          f"(patch of (a): {100 * e_st0:+.3f} %)")
    assert abs(e_ib) <= 0.010
    assert (e_st - e_ib) >= 0.5 * (e_st0 - e_ib0)
    assert abs((e_ib - e_ib0) - (e_st - e_st0)) <= 0.001
    (lo, hi) = C2_MIN
    with pytest.raises(lb.ConfigurationError, match="BND-16"):
        build(lb, C2, 2, "cpu", "refined", True, ((lo[0] + 1, lo[1]), hi))

@pytest.mark.full
def test_cylinder_2d_cpu_vs_gpu(lb):
    rows = []
    for key in ("fine", "refined", "refined_stair", "coarse"):
        a, b = case2(lb, "cpu", key), case2(lb, "gpu", key)
        rows.append((key, a["cd"], b["cd"], a["cd"] / b["cd"] - 1.0))
    print("\n" + "\n".join(f"{k}: cpu {a:.7f} gpu {b:.7f} rel {r:+.2e}" for k, a, b, r in rows))
    for k, a, b, r in rows:
        assert a == b, k

@pytest.mark.full
@pytest.mark.parametrize("dev", DEVICES)
def test_sphere_3d_refined_vs_uniform_fine(lb, dev):
    ref = case3(lb, dev, "fine")
    rib = case3(lb, dev, "refined")
    rst = case3(lb, dev, "refined_stair")
    e = rib["cd"] / ref["cd"] - 1.0
    e_st = rst["cd"] / ref["cd"] - 1.0
    print(f"\n[{dev}] sphere c_D at t U / D = {ref['hist'][-1, 0]:.2f}: uniform fine {ref['cd']:.5f}, refined {rib['cd']:.5f} ({100 * e:+.3f} %), "
          f"refined staircase {rst['cd']:.5f} ({100 * e_st:+.3f} %); max |u| {ref['umax']:.4f} {rib['umax']:.4f}; {rib['entries']}")
    for r in (ref, rib, rst):
        assert np.all(np.isfinite(r["hist"][:, 1])) and r["umax"] < 0.2
    per = dict(re.findall(r" (\d+): (\d+)", rib["entries"][0].split("per patch:")[1]))
    assert int(per["1"]) > 0
    assert not rst["entries"] or int(rst["entries"][0].split()[1]) == 0
    assert abs(e) <= 0.005
    assert abs(e) <= 0.5 * abs(e_st)

@pytest.mark.full
def test_sphere_3d_cpu_vs_gpu_and_plot(lb):
    for g in ("fine", "refined"):
        a, b = case3(lb, "cpu", g), case3(lb, "gpu", g)
        r = a["cd"] / b["cd"] - 1.0
        print(f"\nsphere {g}: cpu {a['cd']:.7f} gpu {b['cd']:.7f} rel {r:+.2e}")
        assert a["cd"] == b["cd"], g
    write_outputs(lb)

def write_outputs(lb):
    d = out_dir(lb)
    names2 = {"fine": "uniform fine IBB", "refined": "refined IBB", "refined_stair": "refined staircase", "coarse": "uniform coarse IBB"}
    rows = []
    for dev in DEVICES:
        ref = case2(lb, dev, "fine")["cd"]
        for k in names2:
            r = case2(lb, dev, k)
            rows.append(f"2d_cylinder,{dev},{k},{r['cd']:.9g},{r['cl']:.9g},{r['cd'] / ref - 1.0:.6e},{r['steps']}")
    for dev in DEVICES:
        ref3 = case3(lb, dev, "fine")["cd"]
        for g in ("fine", "refined"):
            r = case3(lb, dev, g)
            rows.append(f"3d_sphere,{dev},{g},{r['cd']:.9g},{r['cl']:.9g},{r['cd'] / ref3 - 1.0:.6e},{T3 * (2 if g == 'fine' else 1)}")
    (d / "ibb_ref_summary.csv").write_text("case,device,run,c_D,c_L,rel_to_uniform_fine,steps_of_grid\n" + "\n".join(rows) + "\n")
    for dev in DEVICES:
        for k in names2:
            h = case2(lb, dev, k)["hist"]
            np.savetxt(d / f"cyl2d_{dev}_{k}_history.csv", h, delimiter=",", header="t_U_over_D,c_D,c_L", comments="")
    for dev in DEVICES:
        for g in ("fine", "refined"):
            np.savetxt(d / f"sphere3d_{dev}_{g}_history.csv", case3(lb, dev, g)["hist"], delimiter=",", header="t_U_over_D,c_D,c_L", comments="")
    rsim = case2(lb, "gpu", "refined")["sim"]
    ux0 = np.asarray(rsim.field("u", patch=0), dtype=np.float64)[:, :, 0, 0]
    ux1 = np.asarray(rsim.field("u", patch=1), dtype=np.float64)[:, :, 0, 0]
    np.savez_compressed(d / "cyl2d_gpu_refined_ux.npz", ux_patch0=ux0, ux_patch1=ux1, patch1_origin=np.array(rsim.patches[1]["origin"]), patch1_dx=rsim.patches[1]["dx"])

    plt = plt_mod()
    if plt is None:
        return
    fig, ax = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    colors = {"fine": "k", "refined": "tab:blue", "refined_stair": "tab:red", "coarse": "tab:gray"}
    a = ax[0, 0]
    for k, lab in names2.items():
        h = case2(lb, "gpu", k)["hist"]
        a.plot(h[:, 0], h[:, 1], color=colors[k], ls="-" if k != "coarse" else "--", label=lab)
    a.set_xlabel("t U / D")
    a.set_ylabel("$c_D$")
    a.set_title("(a) 2D cylinder, Re 20, GPU: $c_D$ history")
    hs = np.concatenate([case2(lb, "gpu", k)["hist"][:, 1] for k in names2])
    lo_, hi_ = np.percentile(hs, 2), np.max(hs)
    a.set_ylim(lo_ - 0.05 * (hi_ - lo_), hi_ + 0.25 * (hi_ - lo_))
    a.legend(loc="upper right", framealpha=0.9)
    a.grid(alpha=0.3)

    a = ax[0, 1]
    keys = ["refined", "refined_stair", "coarse"]
    x = np.arange(len(keys))
    for i, dev in enumerate(DEVICES):
        ref = case2(lb, dev, "fine")["cd"]
        vals = [100.0 * (case2(lb, dev, k)["cd"] / ref - 1.0) for k in keys]
        bars = a.bar(x + (i - 0.5) * 0.38, vals, 0.36, label=dev.upper(), color=["tab:blue", "tab:red", "tab:gray"], alpha=1.0 if dev == "gpu" else 0.55,
                     edgecolor="k", hatch=None if dev == "gpu" else "//")
        for b, v in zip(bars, vals):
            a.text(b.get_x() + b.get_width() / 2, v, f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    a.axhspan(-1.0, 1.0, color="tab:green", alpha=0.12, label="tolerance $\\pm$1 %")
    a.axhline(0, color="k", lw=0.8)
    a.set_xticks(x, [names2[k] for k in keys])
    a.set_ylabel("$c_D$ / $c_D$(uniform fine IBB) - 1  [%]")
    a.set_title("(b) 2D cylinder: $c_D$ at t U / D = 100 against the uniform fine grid")
    a.legend(loc="upper left", framealpha=0.9)
    a.grid(alpha=0.3, axis="y")
    ylo, yhi = a.get_ylim()
    a.set_ylim(ylo - 0.1 * (yhi - ylo), yhi + 0.2 * (yhi - ylo))

    a = ax[1, 0]
    nx0, ny0 = ux0.shape
    ux0, ux1 = ux0.copy(), ux1.copy()
    xc, yc = np.meshgrid(np.arange(nx0), np.arange(ny0), indexing="ij")
    ux0[(xc - C2["centre"][0]) ** 2 + (yc - C2["centre"][1]) ** 2 <= C2["R"] ** 2] = np.nan
    p1 = rsim.patches[1]
    xf = p1["origin"][0] + np.arange(ux1.shape[0]) * p1["dx"]
    yf = p1["origin"][1] + np.arange(ux1.shape[1]) * p1["dx"]
    xf, yf = np.meshgrid(xf, yf, indexing="ij")
    ux1[(xf - C2["centre"][0]) ** 2 + (yf - C2["centre"][1]) ** 2 <= C2["R"] ** 2] = np.nan
    vmin, vmax = min(np.nanmin(ux0), np.nanmin(ux1)), max(np.nanmax(ux0), np.nanmax(ux1))
    a.imshow(ux0.T, origin="lower", extent=(-0.5, nx0 - 0.5, -0.5, ny0 - 0.5), cmap="viridis", vmin=vmin, vmax=vmax, interpolation="nearest")
    p = rsim.patches[1]
    o, dxp = p["origin"], p["dx"]
    ext = (o[0] - dxp / 2, o[0] - dxp / 2 + ux1.shape[0] * dxp, o[1] - dxp / 2, o[1] - dxp / 2 + ux1.shape[1] * dxp)
    im = a.imshow(ux1.T, origin="lower", extent=ext, cmap="viridis", vmin=vmin, vmax=vmax, interpolation="nearest")
    a.add_patch(plt.Rectangle((ext[0], ext[2]), ext[1] - ext[0], ext[3] - ext[2], fill=False, ec="w", lw=1.2, ls="--"))
    a.add_patch(plt.Circle(C2["centre"], C2["R"], fill=False, ec="r", lw=1.0))
    a.set_xlim(-0.5, nx0 - 0.5)
    a.set_ylim(-0.5, ny0 - 0.5)
    a.set_aspect("equal")
    a.set_xlabel("x (level-0 cells)")
    a.set_ylabel("y")
    a.set_title("(c) refined IBB run, GPU: $u_x$ (root and level-1 patch, dashed)")
    fig.colorbar(im, ax=a, shrink=0.8, label="$u_x$")

    a = ax[1, 1]
    for g, c in (("fine", "k"), ("refined", "tab:blue")):
        h = case3(lb, "gpu", g)["hist"]
        a.plot(h[:, 0], h[:, 1], color=c, ls="-" if g == "fine" else "--", marker="o", ms=3, label=f"{'uniform fine' if g == 'fine' else 'refined'} IBB")
    e3 = case3(lb, "gpu", "refined")["cd"] / case3(lb, "gpu", "fine")["cd"] - 1.0
    a.set_xlabel("t U / D")
    a.set_ylabel("$c_D$")
    a.set_title(f"(d) 3D sphere, D3Q19, Re 20, GPU: $c_D$ history\nfinal: refined / uniform fine - 1 = {100 * e3:+.2f} % (tolerance 2 %)")
    a.legend(loc="upper right", framealpha=0.9)
    a.grid(alpha=0.3)
    fig.savefig(d / "ibb_ref.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
