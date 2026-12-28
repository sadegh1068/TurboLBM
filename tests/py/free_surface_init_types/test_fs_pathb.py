import numpy as np

from pyhelpers import build_output_dir, optional_plt, save_png

TYPES = "1 + 2*(z>=5) - (z==5)*(x>=8)"

def pool(lb, device, path_b, types=TYPES):
    sim = lb.Simulation(shape=(16, 12, 12), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device, modules=[lb.FreeSurface(sigma=0.01)])
    for f in ("x-", "x+", "y-", "y+"):
        sim.boundary(f, lb.Periodic())
    for f in ("z-", "z+"):
        sim.boundary(f, lb.Wall())
    sim.add(lb.BodyForce((0.0, 0.0, -1e-4)))
    sim.fill(lb.Box((-0.5, -0.5, 0.5), (7.5, 11.5, 4.5)))
    sim.fill(lb.Box((7.5, -0.5, 0.5), (15.5, 11.5, 5.25)))
    if path_b:
        sim.init("phase", types)
    return sim

def fields(sim):
    return {n: np.array(sim.fields[n].host()) for n in ("phase", "fill_level", "mass", "excess_mass", "rho", "u")}

def plot(path, a, b, t):
    plt = optional_plt()
    if plt is None:
        return
    fa, fb = a["fill_level"][:, 6, :].T, b["fill_level"][:, 6, :].T
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    for ax, data, title, cmap, lim in ((axes[0], fa, "path A", "viridis", (0, 1)), (axes[1], fb, "path B", "viridis", (0, 1)), (axes[2], fb - fa, "B - A", "coolwarm", (-1e-6, 1e-6))):
        im = ax.imshow(data, origin="lower", aspect="equal", cmap=cmap, vmin=lim[0], vmax=lim[1])
        ax.set_title(f"fill level, y = 6, t = {t}: {title}")
        ax.set_xlabel("x")
        ax.set_ylabel("z")
        fig.colorbar(im, ax=ax, shrink=0.8)
    save_png(path, fig)

def test_path_b_equals_path_a_on_the_pool(lb, device):
    out = build_output_dir(lb, "fs_pathb_py", env=True)
    a, b = pool(lb, device, False), pool(lb, device, True)
    a0, b0 = fields(a), fields(b)
    for k in a0:
        assert np.array_equal(a0[k], b0[k]), k
    assert a0["phase"][3, 6, 4] == 2 and a0["fill_level"][3, 6, 4] == 1.0
    assert a0["phase"][11, 6, 5] == 2 and a0["fill_level"][11, 6, 5] == np.float32(0.75)
    a.run(40)
    b.run(40)
    a1, b1 = fields(a), fields(b)
    for k in a1:
        assert np.array_equal(a1[k], b1[k]), k
    assert not np.array_equal(a0["fill_level"], a1["fill_level"])
    np.savez(out / "pool_y6.npz", **{f"{k}_{p}_t{t}": d[k][:, 6, :] for t, (da, db) in ((0, (a0, b0)), (40, (a1, b1))) for p, d in (("a", da), ("b", db)) for k in ("phase", "fill_level", "mass")})
    plot(out / "pool_y6_t40.png", a1, b1, 40)
    c0 = fields(pool(lb, device, True, types=TYPES + " + (x==11)*(y==6)*(z==2)"))
    assert a0["phase"][11, 6, 2] == 1 and c0["phase"][11, 6, 2] == 2 and c0["fill_level"][11, 6, 2] == np.float32(0.5)
    diff = c0["phase"] != a0["phase"]
    assert int(diff.sum()) == 1

def test_unset_is_gas_and_bad_codes_are_refused(lb, device):
    sim = pool(lb, device, True, types="0")
    ph = np.array(sim.fields["phase"].host())
    assert np.all(ph[:, :, 1:-1] == 3) and float(np.sum(sim.fields["fill_level"].host())) == 0.0
    for expr in ("1.5", "4"):
        bad = pool(lb, device, True, types=expr)
        try:
            bad.fields["fill_level"].host()
        except Exception as e:
            assert "FS-4" in str(e) and "phase" in str(e), str(e)
        else:
            raise AssertionError(f"init('phase', '{expr}') was accepted")
