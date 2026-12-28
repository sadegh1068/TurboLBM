from functools import partial

import numpy as np
import pytest
from pyhelpers import build_output_dir

RHO_L = 1.0 / 833.0

def pf(lb, **kw):
    a = dict(rho_light=RHO_L, rho_heavy=1.0, nu_light=0.15, nu_heavy=0.01, sigma=1e-4, xi=5.0, mobility=0.02)
    a.update(kw)
    return lb.PhaseField(**a)

out_dir = partial(build_output_dir, name="m9_3")

def write_csv(lb, name, header, rows):
    p = out_dir(lb) / name
    with open(p, "w", encoding="ascii") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(repr(float(v)) if not isinstance(v, str) else v for v in r) + "\n")
    return p

def stream(lb, device, shape, lattice, U, streaming=None, **kw):
    sim = lb.Simulation(shape=shape, lattice=lattice, devices=device, streaming=streaming, modules=[pf(lb, **kw)])
    sim.boundary("x-", lb.EquilibriumBoundary(density=1.0, velocity=(U, 0, 0)))
    sim.boundary("x+", lb.Outflow())
    sim.init("u", f"{U}, 0" if lattice == "D2Q9" else f"{U}, 0, 0")
    return sim

def test_t7_accepted_equilibrium_face_shape_and_outflow(lb, device):
    sim = lb.Simulation(shape=(32, 24, 1), lattice="D2Q9", devices=device, modules=[pf(lb)])
    sim.boundary("x-", lb.EquilibriumBoundary(density=1.0, velocity=(0.01, 0, 0)))
    sim.boundary("x+", lb.Outflow())
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.geometry.add(lb.Box((12, 0, 0), (19, 0, 0)), kind="equilibrium", velocity=(0, 0.01, 0))
    sim.run(5)
    d = sim.describe()
    assert "boundary.pf_equilibrium" in d and "boundary.pf_outflow" in d and "pf_outflow_copy" in d
    u = sim.fields["u"].host()
    assert np.isfinite(u).all()
    assert np.allclose(u[14, 0, 0, :], (0.0, 0.01))
    assert np.allclose(u[0, 12, 0, :], (0.01, 0.0))

def refused_cases():
    def eq_in(lb, sim):
        sim.boundary("x-", lb.EquilibriumBoundary(density=1.0, velocity=(0.01, 0, 0)))
    return {
        "PressureOutlet": lambda lb, sim: (eq_in(lb, sim), sim.boundary("x+", lb.PressureOutlet(density=1.0))),
        "CharacteristicBoundary": lambda lb, sim: (sim.boundary("x-", lb.Wall()), sim.boundary("x+", lb.CharacteristicBoundary())),
        "density not 1": lambda lb, sim: sim.boundary("x-", lb.EquilibriumBoundary(density=1.2, velocity=(0.01, 0, 0))),
        "two outflow faces": lambda lb, sim: (eq_in(lb, sim), sim.boundary("x+", lb.Outflow()), sim.boundary("y-", lb.Wall()), sim.boundary("y+", lb.Outflow())),
        "outflow opposite a periodic axis": lambda lb, sim: sim.boundary("x+", lb.Outflow()),
    }

@pytest.mark.parametrize("case", sorted(refused_cases()))
def test_t7_refused(lb, device, case):
    sim = lb.Simulation(shape=(32, 24, 1), lattice="D2Q9", devices=device, modules=[pf(lb)])
    refused_cases()[case](lb, sim)
    with pytest.raises(Exception, match="PF-13") as e:
        sim.run(1)
    if case == "density not 1":
        assert "density 1" in str(e.value)
    if case == "two outflow faces":
        assert "one Outflow face" in str(e.value)
    if case == "outflow opposite a periodic axis":
        assert "opposite the Outflow face" in str(e.value)

def test_t7_refused_outflow_with_blocks(lb, device):
    sim = lb.Simulation(shape=(32, 24, 1), lattice="D2Q9", devices=device, blocks=(1, 2, 1), modules=[pf(lb)])
    sim.boundary("x-", lb.EquilibriumBoundary(density=1.0, velocity=(0.01, 0, 0)))
    sim.boundary("x+", lb.Outflow())
    with pytest.raises(Exception, match="PF-13.*one block"):
        sim.run(1)

def test_t7_refused_without_phase_field(lb, device):
    sim = lb.Simulation(shape=(32, 24, 1), lattice="D2Q9", devices=device)
    sim.boundary("x-", lb.EquilibriumBoundary(density=1.0, velocity=(0.01, 0, 0)))
    sim.boundary("x+", lb.Outflow())
    with pytest.raises(Exception, match="PF-13: an Outflow face needs the phase-field model"):
        sim.run(1)
    with pytest.raises(Exception, match="PF-13: a shape of kind equilibrium needs the phase-field model"):
        sim.geometry.add(lb.Box((12, 0, 0), (19, 0, 0)), kind="equilibrium", velocity=(0, 0.01, 0))

@pytest.mark.parametrize("lattice,shape,streaming", [("D2Q9", (128, 32, 1), None), ("D3Q19", (64, 16, 16), None), ("D2Q9", (128, 32, 1), "two_array")])
def test_t8_uniform_stream_stays_uniform(lb, device, lattice, shape, streaming):
    U = 0.05
    steps = int(3 * shape[0] / U)
    sim = stream(lb, device, shape, lattice, U, streaming)
    rows = []
    chunk = steps // 10
    for i in range(10):
        sim.run(chunk)
        u = sim.fields["u"].host().astype(np.float64)
        phi = sim.fields["phi"].host()
        dev = np.abs(u[..., 0] - U).max()
        for c in range(1, u.shape[-1]):
            dev = max(dev, np.abs(u[..., c]).max())
        rows.append((sim.time, dev / U, float(np.abs(phi).max())))
    name = f"t8_{lattice.lower()}_{streaming or 'inplace'}"
    write_csv(lb, name + ".csv", ["step", "max_dev_over_U", "max_abs_phi"], rows)
    print(f"T8 {lattice} {streaming or 'inplace'}: {steps} steps, max |u - U| / U = {rows[-1][1]:.3e}, max over the run {max(r[1] for r in rows):.3e}")
    assert sim.time >= 3 * shape[0] / U - chunk
    assert all(np.isfinite(r[1]) for r in rows)
    assert max(r[1] for r in rows) < 1e-5
    assert max(r[2] for r in rows) == 0.0

T8B = {
    "d2q9_inplace": dict(lattice="D2Q9", shape=(96, 32, 1), streaming=None, axis=0, start=500),
    "d2q9_two_array": dict(lattice="D2Q9", shape=(96, 32, 1), streaming="two_array", axis=0, start=500),
    "d3q19_zplus": dict(lattice="D3Q19", shape=(24, 16, 64), streaming=None, axis=2, start=250),
}

@pytest.mark.parametrize("variant", sorted(T8B))
def test_t8b_outflow_is_the_convective_update_of_lou13(lb, device, variant):
    U = 0.05
    v = T8B[variant]
    shape, ax = v["shape"], v["axis"]
    face = "xyz"[ax]
    sim = lb.Simulation(shape=shape, lattice=v["lattice"], devices=device, streaming=v["streaming"], modules=[pf(lb, rho_light=1.0, rho_heavy=1.0, nu_light=0.05, nu_heavy=0.05, sigma=0.0)])
    vel = [0.0, 0.0, 0.0]
    vel[ax] = U
    sim.boundary(face + "-", lb.EquilibriumBoundary(density=1.0, velocity=tuple(vel)))
    sim.boundary(face + "+", lb.Outflow())
    c = [s / 2 for s in shape]
    c[ax] = shape[ax] - 36 if ax == 0 else shape[ax] - 24
    r2 = "+".join(f"({q} - {c[i]})*({q} - {c[i]})" for i, q in enumerate("xyz") if shape[i] > 1)
    bump = f"({U} + 0.01*exp(-({r2})/50))"
    comps = ["0"] * (2 if v["lattice"] == "D2Q9" else 3)
    comps[ax] = bump
    sim.init("u", ", ".join(comps))
    sim.init("phi", f"0.5*(1 - tanh((sqrt({r2}) - 8)/2.5))")
    sim.run(v["start"])

    def plane(a, i):
        idx = [slice(None)] * 3
        idx[ax] = i
        return a[tuple(idx)]

    def state():
        phi = sim.fields["phi"].host().astype(np.float64)
        ps = 3.0 * sim.fields["p"].host().astype(np.float64)
        u = sim.fields["u"].host().astype(np.float64)
        return [phi, ps] + [u[..., k] for k in range(u.shape[-1])]

    N, M = shape[ax] - 1, shape[ax] - 2
    names = ["phi", "p*"] + ["u_" + q for q in "xyz"[:len(comps)]]
    worst = dict.fromkeys(names, 0.0)
    ctl_phi = ctl_p = 0.0
    lam_range = [1.0, 0.0]
    rows = []
    for _ in range(40):
        for _ in range(10):
            b = state()
            sim.run(1)
            a = state()
            lam = np.maximum(plane(a[2 + ax], M), 0.0)
            lam_range = [min(lam_range[0], lam.min()), max(lam_range[1], lam.max())]
            for n, xa, xb in zip(names, a, b):
                res = plane(xa, N) * (1.0 + lam) - plane(xb, N) - lam * plane(xa, M)
                worst[n] = max(worst[n], float(np.abs(res).max()))
            ctl_phi = max(ctl_phi, float(np.abs(plane(a[0], N) - plane(a[0], M)).max()))
            ctl_p = max(ctl_p, float(np.abs(plane(a[1], N) - plane(a[1], M)).max()))
        rows.append((sim.time,) + tuple(worst[n] for n in names) + (ctl_phi, ctl_p, float(plane(a[0], N).max())))
        sim.run(10)
    write_csv(lb, f"t8b_{variant}.csv", ["step"] + [f"max_res_{n.replace('*', 's')}" for n in names] + ["ctl_phi", "ctl_ps", "max_phi_outflow"], rows)
    print(f"T8b {variant}: max residuals " + ", ".join(f"{n} {worst[n]:.2e}" for n in names) + f"; controls phi {ctl_phi:.2e}, p* {ctl_p:.2e}; lambda {lam_range[0]:.4f} to {lam_range[1]:.4f}")
    assert max(r[-1] for r in rows) > 0.5
    for n in names:
        assert worst[n] < 1e-6, n
    assert ctl_phi > 1e-5 and ctl_p > 1e-5
    assert lam_range[1] - lam_range[0] > 1e-3

def test_t9_drop_leaves_through_the_outflow(lb, device):
    U = 0.02
    nx, ny = 256, 96
    sim = stream(lb, device, (nx, ny, 1), "D2Q9", U)
    sim.init("phi", "0.5*(1 - tanh((sqrt((x - 64)*(x - 64) + (y - 48)*(y - 48)) - 12)/2.5))")
    rows, snaps, snap_t, lam_rows = [], [], [], []
    phi = sim.fields["phi"].host().astype(np.float64)
    s0 = phi.sum()
    rows.append((0, phi.min(), phi.max(), s0, 0.0))
    crossing_checks = 0

    def sample():
        nonlocal crossing_checks
        p = sim.fields["phi"].host().astype(np.float64)
        tail = p[nx - 8:, :, 0].max()
        rows.append((sim.time, p.min(), p.max(), p.sum(), tail))
        if sim.time % 1000 == 0 and tail > 0.5:
            crossing_checks += 1
        if sim.time in (6000, 9000, 9600, 10200, 14000):
            snaps.append(p[:, :, 0].astype(np.float32))
            snap_t.append(sim.time)

    for _ in range(20):
        sim.run(5)
        sample()
    while sim.time < 14000:
        if 9000 <= sim.time < 10500:
            b = sim.fields["phi"].host().astype(np.float64)[:, :, 0]
            sim.run(1)
            a = sim.fields["phi"].host().astype(np.float64)[:, :, 0]
            ux = sim.fields["u"].host().astype(np.float64)[nx - 2, :, 0, 0]
            den = a[nx - 2] - a[nx - 1]
            m = np.abs(den) > 0.05
            if m.any():
                lam = (a[nx - 1, m] - b[nx - 1, m]) / den[m]
                lam_rows.append((sim.time, int(m.sum()), lam.mean(), ux[m].mean(), float(np.abs(lam - np.maximum(ux[m], 0)).max()), float(np.abs(ux[m] - U).max())))
            sim.run(99)
        else:
            sim.run(100)
        sample()
    write_csv(lb, "t9_drop.csv", ["step", "min_phi", "max_phi", "sum_phi", "max_phi_last8"], rows)
    write_csv(lb, "t9_lambda.csv", ["step", "cells", "mean_lambda_used", "mean_ux_with_F", "max_abs_diff", "max_abs_ux_minus_U"], lam_rows)
    np.savez_compressed(out_dir(lb) / "t9_snapshots.npz", phi=np.array(snaps), step=np.array(snap_t))
    mins = [r[1] for r in rows]
    early = min(r[1] for r in rows if r[0] <= 100)
    dl = max((r[4] for r in lam_rows), default=float("nan"))
    print(f"T9: min phi {min(mins):.3e} (first 100 steps {early:.3e}), max phi {max(r[2] for r in rows):.4f}, sum phi end / start {rows[-1][3] / s0:.3e}, health checks during the crossing {crossing_checks}; "
          f"lambda used vs u_x(N-1): {len(lam_rows)} samples, max |difference| {dl:.3e}")
    assert min(mins) > -RHO_L
    assert rows[-1][3] < 0.02 * s0
    assert crossing_checks >= 1

def test_t10_slot_jet_volume_flux(lb, device):
    uj, w, nx, ny = 0.02, 24, 128, 96
    x0 = nx // 2 - w // 2
    sim = lb.Simulation(shape=(nx, ny, 1), lattice="D2Q9", devices=device, modules=[pf(lb)])
    sim.boundary("x-", lb.Wall())
    sim.boundary("x+", lb.Wall())
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Outflow())
    sim.geometry.add(lb.Box((x0, 0, 0), (x0 + w - 1, 0, 0)), kind="equilibrium", velocity=(0, uj, 0))
    xc = x0 + (w - 1) / 2
    cap = f"0.25*(1 - tanh((y - 1)/2.5))*(1 - tanh((abs(x - {xc}) - {w / 2})/2.5))"
    sim.init("phi", f"max((y < 0.5) * (x >= {x0}) * (x < {x0 + w}), {cap})")
    sim.init("u", f"0, {uj}*{cap}")
    ct = sim.fields["celltype"].host()[:, :, 0] & 7
    xs, ys = np.nonzero(ct == 3)
    assert len(xs) == w and set(ys) == {0} and xs.min() == x0 and xs.max() == x0 + w - 1
    rows = []
    for _ in range(30):
        sim.run(100)
        u = sim.fields["u"].host().astype(np.float64)
        rows.append((sim.time,) + tuple(u[:, y, 0, 1].sum() / (uj * w) for y in (4, 8, 16)))
    phi = sim.fields["phi"].host()
    write_csv(lb, "t10_flux.csv", ["step", "Q4_over_ujw", "Q8_over_ujw", "Q16_over_ujw"], rows)
    np.savez_compressed(out_dir(lb) / "t10_fields.npz", phi=phi[:, :, 0], uy=u[:, :, 0, 1].astype(np.float32), uj=uj, w=w, x0=x0)
    q = rows[-1][1:]
    print("T10: Q / (u_j w) at y = 4, 8, 16, every 100 steps: " + "; ".join(f"{int(r[0])}: {r[1]:.4f} {r[2]:.4f} {r[3]:.4f}" for r in rows))
    assert phi[:, 16, 0].max() > 0.5
    for v in q:
        assert abs(v - 1.0) < 0.03

@pytest.mark.parametrize("streaming", [None, "two_array"])
def test_restart_with_outflow_and_equilibrium_cells(lb, device, tmp_path, streaming):
    cap = "0.25*(1 - tanh((y - 1)/2.5))*(1 - tanh((abs(x - 23.5) - 4)/2.5))"

    def build(ckpt=None):
        sim = lb.Simulation(shape=(64, 32, 1), lattice="D2Q9", devices=device, streaming=streaming, modules=[pf(lb, rho_light=0.1)])
        sim.boundary("x-", lb.EquilibriumBoundary(density=1.0, velocity=(0.02, 0, 0)))
        sim.boundary("x+", lb.Outflow())
        sim.boundary("y-", lb.Wall())
        sim.boundary("y+", lb.Wall())
        sim.geometry.add(lb.Box((20, 0, 0), (27, 0, 0)), kind="equilibrium", velocity=(0, 0.01, 0))
        sim.init("phi", f"0.5*(1 - tanh((sqrt((x - 50)*(x - 50) + (y - 16)*(y - 16)) - 6)/2.5)) + max((y < 0.5) * (x >= 20) * (x < 28), {cap})")
        sim.init("u", f"0.02*(1 - {cap}), 0.01*{cap}")
        if ckpt is not None:
            sim.checkpoint(str(ckpt), 1000000)
        return sim

    def state(sim):
        return {n: sim.fields[n].host() for n in ("phi", "p", "u")}

    ref = build()
    ref.run(600)
    want = state(ref)
    ck = tmp_path / "ck"
    b = build(ck)
    b.run(301)
    b.write_checkpoint()
    del b
    c = lb.Simulation.restart(str(ck))
    assert c.time == 301
    c.run(299)
    got = state(c)
    for n in want:
        assert np.isfinite(want[n]).all() and np.isfinite(got[n]).all(), f"field {n} is not finite"
    assert want["phi"].min() > -0.1
    for n in want:
        assert np.array_equal(want[n].view(np.uint32), got[n].view(np.uint32)), f"field {n} differs after the restart"
