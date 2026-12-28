import numpy as np
import pytest

from pyhelpers import build_output_dir, optional_plt, save_png, savetxt_csv

U, RE = 0.05, 20.0

def sphere(lb, device, grid, lattice="D3Q27", interpolated=True):
    s = 2 if grid == "fine" else 1
    R, c = 4.0 * s, [s * x + (0.5 if s == 2 else 0.0) for x in (20.3, 14.15, 13.9)]
    nu = U * 2.0 * R / RE
    col = lb.Cumulant(viscosity=nu, bulk_rate=1.0 / (0.5 + s * 0.5)) if lattice == "D3Q27" else lb.TRT(viscosity=nu)
    sim = lb.Simulation(shape=(64 * s, 28 * s, 28 * s), lattice=lattice, collision=col, storage="f32", devices=device)
    sim.boundary("x-", lb.EquilibriumBoundary(density=1.0, velocity=(U, 0.0, 0.0)))
    sim.boundary("x+", lb.CharacteristicBoundary())
    body = sim.geometry.add(lb.Sphere(tuple(c), R), kind="wall", force=True, interpolated=interpolated)
    sim.init("u", f"{U}, 0, 0")
    if grid == "refined":
        sim.add_refinement((10, 4, 4), (36, 24, 24))
    return sim, body, np.pi * R * R

def test_sphere_drag(lb, device):
    cases = {"fine": ("fine", "D3Q27", True), "refined": ("refined", "D3Q27", True), "refined_staircase": ("refined", "D3Q27", False), "fine_d3q19": ("fine", "D3Q19", True)}
    hist = {}
    for name, (grid, lattice, interp) in cases.items():
        sim, body, area = sphere(lb, device, grid, lattice, interp)
        m = 2 if grid == "fine" else 1
        h = []
        for _ in range(8):
            sim.run(100 * m)
            h.append((sim.time / m * U / 8.0, 2.0 * float(sim.forces(body)["force"][0]) / (U * U * area)))
        hist[name] = np.array(h)
        assert np.isfinite(h).all()
    out = build_output_dir(lb, "ibb_q27", env=True)
    savetxt_csv(out / "sphere_drag.csv", ["t_U_over_D"] + list(hist), np.column_stack([hist["fine"][:, 0]] + [h[:, 1] for h in hist.values()]))
    plt = optional_plt()
    if plt is not None:
        fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
        for (name, h), st in zip(hist.items(), ("k-", "o", "s", "--")):
            ax.plot(h[:, 0], h[:, 1], st, ms=4, label=name.replace("_", ", "))
        ax.set_xlabel("$t U / D$")
        ax.set_ylabel("$c_D$")
        ax.legend()
        save_png(out / "sphere_drag.png", fig)
    cd = {k: h[-1, 1] for k, h in hist.items()}
    rel = {k: v / cd["fine"] - 1.0 for k, v in cd.items()}
    print("c_D", {k: f"{v:.4f} ({rel[k]:+.2%})" for k, v in cd.items()})
    assert abs(rel["refined"]) < 0.02, rel
    assert abs(rel["refined"]) < abs(rel["refined_staircase"]), rel
    assert abs(rel["fine_d3q19"]) < 0.02, rel

def test_drag_does_not_depend_on_position(lb, device):
    offs = [(0.0, 0.0, 0.0), (0.5, 0.5, 0.5), (0.25, 0.4, 0.1), (0.37, 0.05, 0.45)]
    res = {}
    for name, lattice, interp in (("interpolated", "D3Q27", True), ("staircase", "D3Q27", False), ("interpolated_d3q19", "D3Q19", True)):
        um = []
        for o in offs:
            sim = lb.Simulation(shape=(20, 20, 20), lattice=lattice, collision=lb.Cumulant(viscosity=0.1) if lattice == "D3Q27" else lb.TRT(viscosity=0.1), storage="f32", devices=device)
            sim.add(lb.BodyForce((1e-5, 0.0, 0.0)))
            body = sim.geometry.add(lb.Sphere(tuple(9.0 + q for q in o), 4.3), kind="wall", force=True, interpolated=interp)
            sim.run(5000)
            u = np.array(sim.field("u"), dtype=np.float64)[..., 0]
            X = np.stack(np.meshgrid(*[np.arange(20)] * 3, indexing="ij"), -1) - 9.0 - np.array(o)
            fluid = (X**2).sum(-1) > 4.3**2
            um.append(u[fluid].sum() / 20**3)
            assert abs(float(sim.forces(body)["force"][0]) / (1e-5 * fluid.sum()) - 1.0) < 1e-3
        res[name] = np.array(um)
    spread = {k: np.ptp(v) / v.mean() for k, v in res.items()}
    savetxt_csv(build_output_dir(lb, "ibb_q27", env=True) / "sphere_position.csv", ["dx", "dy", "dz"] + [f"u_mean_{k}" for k in res], np.column_stack([np.array(offs)] + list(res.values())))
    print("spread of the mean velocity over four positions:", {k: f"{v:.2%}" for k, v in spread.items()})
    assert spread["interpolated"] < 0.5 * spread["staircase"], spread
    assert spread["interpolated"] < 1.25 * spread["interpolated_d3q19"], spread
