import re
import shutil
import sys
import tomllib
from pathlib import Path

import h5py
import numpy as np
import pytest

from pyhelpers import build_output_dir, ckpt_dir, ckpt_steps, optional_plt, output_files, savetxt_csv, save_png

BIG = 10**9

def _vortex(sim, xc, yc, U0=0.02, rc=4.0):
    g = f"exp(-0.5*(((x-{xc})/{rc})**2 + ((y-{yc})/{rc})**2))"
    sim.init("u", f"{U0} - 0.03*((y-{yc})/{rc})*{g}, 0.03*((x-{xc})/{rc})*{g}")

def case_trt2(lb, device, storage="f32", collision=None, subgrid=None):
    sim = lb.Simulation(shape=(32, 24), lattice="D2Q9", collision=collision or lb.TRT(viscosity=0.05), storage=storage, devices=device)
    if subgrid is not None:
        sim.add(subgrid)
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.add(lb.BodyForce((2e-5, 0.0, 0.0)))
    _vortex(sim, 14.0, 12.0)
    sim.add_refinement((8, 6), (24, 18))
    return sim

def case_levels3(lb, device):
    sim = lb.Simulation(shape=(40, 32), lattice="D2Q9", collision=lb.SRT(viscosity=0.08), storage="f32", devices=device)
    _vortex(sim, 20.0, 16.0, rc=5.0)
    p1 = sim.add_refinement((8, 8), (32, 24))
    sim.add_refinement((8, 8), (40, 24), parent=p1)
    return sim

def case_thermal(lb, device):
    sim = lb.Simulation(shape=(4, 34), lattice="D2Q9", collision=lb.SRT(viscosity=0.1), storage="f32", devices=device, modules=[lb.Thermal(tau=1.0, T0=1.0, T_ref=1.0)])
    sim.boundary("y-", lb.Wall(temperature=1.5))
    sim.boundary("y+", lb.Wall(temperature=0.5))
    sim.init("T", "1.5 - (y - 0.5) / 32 + 0.1 * sin(pi * (y - 0.5) / 32)")
    sim.add_refinement((0, 12), (4, 22))
    return sim

def case_open(lb, device):
    sim = lb.Simulation(shape=(48, 24), lattice="D2Q9", collision=lb.Regularised(viscosity=0.05, sigma=0.9), storage="f32", devices=device)
    sim.add(lb.Subgrid("wale", 0.5))
    sim.boundary("x-", lb.EquilibriumBoundary(1.0, (0.04, 0.0, 0.0)))
    sim.boundary("x+", lb.CharacteristicBoundary(sigma=0.25))
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.add_refinement((10, 4), (30, 20))
    return sim

def case_d3q19(lb, device):
    sim = lb.Simulation(shape=(16, 12, 12), lattice="D3Q19", collision=lb.TRT(viscosity=0.05), storage="f32", devices=device)
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.add(lb.BodyForce((3e-5, 0.0, 0.0)))
    sim.init("u", "0.02, 0.01*sin(2*pi*x/Nx), 0.01*sin(2*pi*y/Ny)")
    sim.add_refinement((4, 3, 3), (12, 9, 9))
    return sim

def case_ibb(lb, device):
    sim = lb.Simulation(shape=(40, 24), lattice="D2Q9", collision=lb.TRT(viscosity=0.05), storage="f32", devices=device)
    sim.add(lb.BodyForce((2e-5, 0.0, 0.0)))
    sim.init("u", "0.02, 0.002*sin(2*pi*x/Nx)")
    sim.geometry.add(lb.Cylinder((20.3, 12.15, 0.0), 3.0, axis="z"), kind="wall", force=True, interpolated=True)
    sim.add_refinement((10, 4), (30, 20))
    return sim

def case_stg(lb, device):
    u0 = 0.05
    sim = lb.Simulation(shape=(32, 12, 8), lattice="D3Q19", collision=lb.Regularised(viscosity=0.01, sigma=0.9), storage="f32", devices=device)
    sim.add(lb.Subgrid("wale", 0.5))
    sim.boundary("x-", lb.EquilibriumBoundary(1.0, (u0, 0.0, 0.0)))
    sim.boundary("x+", lb.CharacteristicBoundary(sigma=0.25))
    sim.init("u", f"{u0}, 0, 0")
    sim.add_refinement((6, 0, 0), (22, 12, 8))
    sim.add(lb.SyntheticTurbulence(lo=(8, 0, 0), hi=(14, 12, 8), intensity=0.10, length_scale=3.0, convection=(u0, 0.0, 0.0), mode="force", n_modes=24, seed=7))
    return sim

def case_swirler_like(lb, device):
    u0 = 0.03
    sim = lb.Simulation(shape=(32, 32, 32), lattice="D3Q19", collision=lb.Regularised(viscosity=0.01, sigma=0.98), storage="f32", devices=device)
    sim.add(lb.Subgrid("wale", 0.45))
    for face in ("x-", "x+", "y-", "y+", "z-", "z+"):
        sim.boundary(face, lb.CharacteristicBoundary(density=1.0, sigma=0.25))
    sim.init("u", f"{u0}, 0, 0")
    sim.geometry.add(lb.Box((5.0, 10.0, 10.0), (6.0, 22.0, 22.0)), kind="moving_wall", velocity=(u0, 0.0, 0.0), interpolated=False)
    sim.geometry.add(lb.Box((4.0, 10.0, 10.0), (5.0, 22.0, 22.0)), kind="wall", interpolated=False)
    sim.geometry.add(lb.Sphere((16.1, 16.2, 15.9), 1.5), kind="wall", force=True, interpolated=True)
    p1 = sim.add_refinement((8, 8, 8), (26, 26, 26))
    sim.add_refinement((8, 8, 8), (32, 32, 32), parent=p1)
    sim.add(lb.SyntheticTurbulence(lo=(7, 8, 8), hi=(10, 24, 24), intensity=0.05, length_scale=3.0, convection=(u0, 0.0, 0.0), mode="force", n_modes=16, seed=11))
    return sim

def case_cumulant(lb, device, subgrid=None, storage="f32", lattice="D3Q27"):
    sim = lb.Simulation(shape=(16, 16, 12), lattice=lattice, collision=lb.Cumulant(viscosity=0.01, bulk_rate=1.3), storage=storage, devices=device)
    if subgrid is not None:
        sim.add(subgrid)
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.add(lb.BodyForce((3e-5, 0.0, 0.0)))
    sim.init("u", "0.02, 0.01*sin(2*pi*x/Nx), 0.01*sin(2*pi*y/Ny)")
    p1 = sim.add_refinement((4, 4, 3), (12, 12, 9))
    sim.add_refinement((4, 4, 3), (12, 12, 9), parent=p1)
    return sim

def case_cumulant_swirler(lb, device, lattice="D3Q27"):
    u0 = 0.03
    sim = lb.Simulation(shape=(28, 28, 28), lattice=lattice, collision=lb.Cumulant(viscosity=0.01), storage="f32", devices=device)
    sim.add(lb.Subgrid("wale", 0.45))
    for face in ("x-", "x+", "y-", "y+", "z-", "z+"):
        sim.boundary(face, lb.CharacteristicBoundary(density=1.0, sigma=0.25))
    sim.init("u", f"{u0}, 0, 0")
    sim.geometry.add(lb.Box((5.0, 8.0, 8.0), (6.0, 20.0, 20.0)), kind="moving_wall", velocity=(u0, 0.0, 0.0), interpolated=False)
    sim.geometry.add(lb.Box((4.0, 8.0, 8.0), (5.0, 20.0, 20.0)), kind="wall", interpolated=False)
    sim.geometry.add(lb.Sphere((14.1, 14.2, 13.9), 1.5), kind="wall", force=True, interpolated=True)
    p1 = sim.add_refinement((8, 8, 8), (22, 22, 22))
    sim.add_refinement((6, 6, 6), (22, 22, 22), parent=p1)
    sim.add(lb.SyntheticTurbulence(lo=(7, 8, 8), hi=(10, 20, 20), intensity=0.05, length_scale=3.0, convection=(u0, 0.0, 0.0), mode="force", n_modes=16, seed=11))
    return sim

CASES = {
    "trt2": lambda lb, d: case_trt2(lb, d),
    "levels3": case_levels3,
    "smagorinsky": lambda lb, d: case_trt2(lb, d, collision=lb.SRT(viscosity=0.02), subgrid=lb.Subgrid("smagorinsky", 0.15)),
    "wale": lambda lb, d: case_trt2(lb, d, collision=lb.Regularised(viscosity=0.02, sigma=0.9), subgrid=lb.Subgrid("wale", 0.5)),
    "f16s": lambda lb, d: case_trt2(lb, d, storage="f16s"),
    "thermal": case_thermal,
    "open": case_open,
    "d3q19": case_d3q19,
    "set_parameter": lambda lb, d: case_trt2(lb, d),
    "omega": lambda lb, d: case_trt2(lb, d),
    "mrt": lambda lb, d: case_trt2(lb, d, collision=lb.MRT(viscosity=0.05)),
    "ibb_force_body": case_ibb,
    "stg": case_stg,
    "swirler_like": case_swirler_like,
    "cumulant": case_cumulant,
    "cumulant_bulk_rate": case_cumulant,
    "cumulant_f16s_sr": lambda lb, d: case_cumulant(lb, d, storage="f16s_sr"),
    "cumulant_smagorinsky": lambda lb, d: case_cumulant(lb, d, subgrid=lb.Subgrid("smagorinsky", 0.1)),
    "cumulant_swirler": case_cumulant_swirler,
    "cumulant_d3q19": lambda lb, d: case_cumulant(lb, d, lattice="D3Q19"),
    "cumulant_swirler_d3q19": lambda lb, d: case_cumulant_swirler(lb, d, lattice="D3Q19"),
}
HOOKS = {
    "set_parameter": lambda sim: sim.set_parameter("body_force", [5e-5, 1e-5, 0.0]),
    "omega": lambda sim: sim.set_parameter("omega", [1.0 / (3.0 * 0.08 + 0.5)]),
    "cumulant_bulk_rate": lambda sim: sim.set_parameter("cum_omega_bulk", [1.7]),
}

def make(lb, device, name, root, out=None, out_every=4):
    sim = CASES[name](lb, device)
    if out is not None:
        sim.output.add(lb.Fields(str(out), fields=["rho", "u"], every=out_every, formats=("vtkhdf",)))
    sim.checkpoint(str(root), BIG)
    return sim

def run_to(lb, sim, name, n1):
    if name in HOOKS:
        sim.run(n1 // 2)
        HOOKS[name](sim)
        sim.run(n1 - n1 // 2)
    else:
        sim.run(n1)

def h5_items(path):
    data, attrs = {}, {}
    with h5py.File(path, "r") as f:
        attrs["/"] = {k: np.asarray(v).tobytes() for k, v in f.attrs.items()}

        def visit(n, obj):
            if isinstance(obj, h5py.Dataset):
                a = obj[...]
                data[n] = (np.asarray(a).tobytes(), a.dtype.str, a.shape)
                attrs[n] = {k: np.asarray(v).tobytes() for k, v in obj.attrs.items()}
        f.visititems(visit)
    return data, attrs

def differing_datasets(a_dir, b_dir):
    a_files = sorted(p.name for p in Path(a_dir).glob("*.h5"))
    b_files = sorted(p.name for p in Path(b_dir).glob("*.h5"))
    assert a_files == b_files and "block_0.h5" in a_files
    diff, count = [], {}
    for name in a_files:
        da, _ = h5_items(Path(a_dir) / name)
        db, _ = h5_items(Path(b_dir) / name)
        assert sorted(da) == sorted(db), name
        count[name] = sum(1 for k in da if k.startswith("fields/"))
        diff += [f"{name}:{k}" for k in da if da[k] != db[k]]
    return diff, count

def assert_same_checkpoint(a_dir, b_dir):
    diff, count = differing_datasets(a_dir, b_dir)
    assert all(n >= 2 for n in count.values()), count
    assert not diff, diff
    for name in count:
        assert h5_items(Path(a_dir) / name)[1] == h5_items(Path(b_dir) / name)[1], name
    ta = tomllib.loads((Path(a_dir) / "checkpoint.toml").read_text())
    tb = tomllib.loads((Path(b_dir) / "checkpoint.toml").read_text())
    assert ta.get("patch") == tb.get("patch")
    assert ta["model"] == tb["model"] and ta["checkpoint"]["step"] == tb["checkpoint"]["step"]
    return sorted(count)

def patch_fields(sim, names=("rho", "u")):
    out = {}
    for info in sim.patches:
        for n in names:
            out[(info["index"], n)] = np.ascontiguousarray(sim.field(n, patch=info["index"]))
    return out

@pytest.mark.parametrize("name", list(CASES))
def test_restart_bit_for_bit(lb, device, tmp_path, name):
    n1, n2 = 12, 10
    ref_root, a_root = tmp_path / "ref", tmp_path / "a"
    ref = make(lb, device, name, ref_root)
    run_to(lb, ref, name, n1)
    ref.run(n2)
    ref.write_checkpoint()
    ref_fields = patch_fields(ref, ("rho", "u", "T") if name == "thermal" else ("rho", "u"))
    ref_force = ref.forces(lb.Body(1)) if name == "ibb_force_body" else None
    n_patches = len(ref.patches)
    del ref

    a = make(lb, device, name, a_root)
    run_to(lb, a, name, n1)
    a.write_checkpoint()
    assert ckpt_steps(a_root) == [n1]
    files = sorted(p.name for p in ckpt_dir(a_root, n1).glob("*.h5"))
    assert files == ["block_0.h5"] + [f"patch_{p}.h5" for p in range(1, n_patches)]
    t = tomllib.loads((ckpt_dir(a_root, n1) / "checkpoint.toml").read_text())
    assert t["checkpoint"]["format_version"] == 2 and len(t["patch"]) == n_patches - 1
    for p in t["patch"]:
        assert p["step"] == n1 * 2 ** p["level"]
    del a

    c = lb.Simulation.restart(str(a_root))
    assert c.time == n1
    assert [q["step"] for q in c.patches] == [n1 * 2 ** q["level"] for q in c.patches]
    c.run(n2)
    assert c.time == n1 + n2
    c.write_checkpoint()
    got = patch_fields(c, ("rho", "u", "T") if name == "thermal" else ("rho", "u"))
    if name == "ibb_force_body":
        fr, fc = ref_force, c.forces(lb.Body(1))
        assert fr["links"] == fc["links"] > 0 and fr["force"].tobytes() == fc["force"].tobytes()
    assert_same_checkpoint(ckpt_dir(ref_root, n1 + n2), ckpt_dir(a_root, n1 + n2))
    for k, v in ref_fields.items():
        assert v.tobytes() == got[k].tobytes(), k
    last = ref_fields[(n_patches - 1, "T" if name == "thermal" else "u")]
    assert np.all(np.isfinite(last)) and np.ptp(last) > 0

def _wale_ref_and_ckpt(lb, device, tmp_path, n1=12, n2=10):
    ref = make(lb, device, "wale", tmp_path / "ref")
    ref.run(n1 + n2)
    ref.write_checkpoint()
    del ref
    a = make(lb, device, "wale", tmp_path / "a")
    a.run(n1)
    a.write_checkpoint()
    del a
    return ckpt_dir(tmp_path / "ref", n1 + n2), ckpt_dir(tmp_path / "a", n1)

def test_negative_control(lb, device, tmp_path):
    n1, n2 = 12, 10
    ref_dir, a_dir = _wale_ref_and_ckpt(lb, device, tmp_path, n1, n2)
    for tag, fault in (("clean", None), ("nut", "wale_nu_t")):
        d = tmp_path / tag / a_dir.name
        shutil.copytree(a_dir, d)
        if fault:
            with h5py.File(d / "patch_1.h5", "r+") as f:
                ds = f[f"fields/{fault}"]
                assert np.any(ds[...] != 0)
                ds[...] = 0
        c = lb.Simulation.restart(str(d))
        c.run(n2)
        c.write_checkpoint()
        diff, count = differing_datasets(ref_dir, ckpt_dir(tmp_path / tag, n1 + n2))
        assert all(n >= 2 for n in count.values()) and set(count) == {"block_0.h5", "patch_1.h5"}, count
        if fault:
            assert any(k.endswith("fields/f") for k in diff), diff
        else:
            assert not diff, diff

    ref = make(lb, device, "omega", tmp_path / "oref")
    run_to(lb, ref, "omega", n1)
    ref.run(n2)
    ref.write_checkpoint()
    a = make(lb, device, "omega", tmp_path / "oa")
    run_to(lb, a, "omega", n1)
    a.write_checkpoint()
    del a
    c = lb.Simulation.restart(str(tmp_path / "oa"))
    c.set_parameter("omega", [1.0 / (3.0 * 0.05 + 0.5)])
    c.run(n2)
    c.write_checkpoint()
    diff, _ = differing_datasets(ckpt_dir(tmp_path / "oref", n1 + n2), ckpt_dir(tmp_path / "oa", n1 + n2))
    assert any(k.endswith("fields/f") for k in diff), diff

def test_patch_file_version_mismatch(lb, device, tmp_path):
    d = _refined_checkpoint(lb, device, tmp_path / "a")
    with h5py.File(d / "patch_1.h5", "r+") as f:
        assert int(f.attrs["format_version"]) == 2
        f.attrs.modify("format_version", np.int32(1))
    with pytest.raises(ValueError, match="IO-19.*format_version"):
        lb.Simulation.restart(str(d))

def test_ibb_describe_after_restart(lb, device, tmp_path):
    a = CASES["ibb_force_body"](lb, device)
    a.checkpoint(str(tmp_path / "a"), BIG)
    a.run(4)
    a.write_checkpoint()
    line = [l for l in a.describe().splitlines() if l.startswith("boundary.interpolated:")]
    del a
    c = lb.Simulation.restart(str(tmp_path / "a"))
    got = [l for l in c.describe().splitlines() if l.startswith("boundary.interpolated:")]
    assert len(line) == 1 and "per patch" in line[0] and got == line

def test_refined_outputs_across_restart(lb, device, tmp_path):
    ref_root, a_root = tmp_path / "ref", tmp_path / "a"
    ref = make(lb, device, "trt2", ref_root, out=ref_root / "out")
    ref.run(20)
    del ref
    a = make(lb, device, "trt2", a_root, out=a_root / "out")
    a.run(10)
    a.write_checkpoint()
    a.run(6)
    del a
    c = lb.Simulation.restart(str(ckpt_dir(a_root, 10)))
    text0 = next((a_root / "out").glob("*.vtkhdf.series")).read_text()
    assert "_0000000008.vtkhdf" in text0 and "_0000000012.vtkhdf" not in text0 and "_0000000016.vtkhdf" not in text0
    c.run(10)
    rf, af = output_files(ref_root / "out"), output_files(a_root / "out")
    assert sorted(rf) == sorted(af) == [4, 8, 12, 16, 20]
    for s in rf:
        with h5py.File(rf[s], "r") as f, h5py.File(af[s], "r") as g:
            for n in ("rho", "u"):
                assert f[f"VTKHDF/PointData/{n}"][...].tobytes() == g[f"VTKHDF/PointData/{n}"][...].tobytes(), (s, n)
    series = list((a_root / "out").glob("*.vtkhdf.series"))
    assert len(series) == 1
    text = series[0].read_text()
    for s in (4, 8, 12, 16, 20):
        assert text.count(f"_{s:010d}.vtkhdf") == 1

def test_field_profile(lb, device, tmp_path):
    ref = make(lb, device, "trt2", tmp_path / "ref")
    ref.run(24)
    a = make(lb, device, "trt2", tmp_path / "a")
    a.run(12)
    a.write_checkpoint()
    del a
    c = lb.Simulation.restart(str(tmp_path / "a"))
    c.run(12)
    rows = []
    u0r, u0c = ref.field("u", patch=0), c.field("u", patch=0)
    u1r, u1c = ref.field("u", patch=1), c.field("u", patch=1)
    info = ref.patches[1]
    for j in range(u0r.shape[1]):
        rows.append([j + 0.5, 0, u0r[16, j, 0, 0], u0c[16, j, 0, 0]])
    ix = int(round((16.0 - info["origin"][0]) / info["dx"]))
    for j in range(u1r.shape[1]):
        rows.append([info["origin"][1] + (j + 0.5) * info["dx"], 1, u1r[ix, j, 0, 0], u1c[ix, j, 0, 0]])
    rows = np.asarray(rows, dtype=np.float64)
    out = build_output_dir(lb, "ckpt_ref", env=True)
    savetxt_csv(out / "io31_profile.csv", ["y", "level", "ux_uninterrupted", "ux_restarted"], rows)
    plt = optional_plt()
    if plt is not None:
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        for lvl, mk in ((0, "o"), (1, ".")):
            r = rows[rows[:, 1] == lvl]
            ax[0].plot(r[:, 2], r[:, 0], mk, label=f"uninterrupted, level {lvl}")
            ax[0].plot(r[:, 3], r[:, 0], "x" if lvl == 0 else "+", label=f"restarted at 12, level {lvl}")
            ax[1].plot(r[:, 3] - r[:, 2], r[:, 0], mk, label=f"level {lvl}")
        ax[0].set_xlabel("u_x (lattice units of level 0)")
        ax[0].set_ylabel("y (coarse cells)")
        ax[0].legend(fontsize=7)
        ax[1].set_xlabel("restarted minus uninterrupted")
        ax[1].legend(fontsize=7)
        fig.suptitle("IO-31: refined channel with vortex, step 24")
        save_png(out / "io31_profile.png", fig)
    assert np.array_equal(rows[:, 2], rows[:, 3])
    assert np.any(rows[:, 2] != 0)

def read_manifest(directory):
    with open(Path(directory) / "run_manifest.toml", "rb") as f:
        return tomllib.load(f)

def single_level(lb, device, out):
    sim = lb.Simulation(shape=(24, 16), lattice="D2Q9", collision=lb.TRT(viscosity=0.05), storage="f32", devices=device)
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.add(lb.BodyForce((2e-5, 0.0, 0.0)))
    body = sim.geometry.add(lb.Cylinder((8.5, 7.5, 0.0), 2.5, axis="z"), kind="wall", force=True)
    sim.diagnostics.add(lb.BodyForce(body, every=5, flush=2))
    sim.output.add(lb.Fields(str(out), fields=["rho", "u"], every=10, formats=("vtkhdf",)))
    return sim, body

def assert_same_outputs(a_dir, b_dir, steps):
    fa, fb = output_files(a_dir), output_files(b_dir)
    assert sorted(fa) == sorted(fb) == steps
    for s in steps:
        with h5py.File(fa[s], "r") as f, h5py.File(fb[s], "r") as g:
            for n in ("rho", "u"):
                assert f[f"VTKHDF/PointData/{n}"][...].tobytes() == g[f"VTKHDF/PointData/{n}"][...].tobytes(), (s, n)
    series = list(Path(a_dir).glob("*.vtkhdf.series"))
    assert len(series) == 1
    text = series[0].read_text()
    for s in steps:
        assert text.count(f"_{s:010d}.vtkhdf") == 1

def test_run_until_single_level(lb, device, tmp_path):
    ref, body = single_level(lb, device, tmp_path / "ref")
    ref.run(50)
    a, body_a = single_level(lb, device, tmp_path / "a")
    a.run(20)
    assert read_manifest(tmp_path / "a")["run"]["status"] == "completed"
    a.run(until=50)
    assert a.time == 50
    assert np.array_equal(a.fields["u"].host(), ref.fields["u"].host())
    assert np.array_equal(a.fields["rho"].host(), ref.fields["rho"].host())
    assert_same_outputs(tmp_path / "ref", tmp_path / "a", [10, 20, 30, 40, 50])
    ra = np.asarray(a.diagnostics[f"force_{body_a.id}"].values())
    rr = np.asarray(ref.diagnostics[f"force_{body.id}"].values())
    assert ra.shape == rr.shape == (10, 7) and ra.tobytes() == rr.tobytes()
    m = read_manifest(tmp_path / "a")
    assert m["run"]["status"] == "completed" and m["run"]["last_step"] == 50

def test_run_until_refined(lb, device, tmp_path):
    ref = make(lb, device, "trt2", tmp_path / "ref", out=tmp_path / "ref" / "out")
    ref.run(24)
    a = make(lb, device, "trt2", tmp_path / "a", out=tmp_path / "a" / "out")
    a.run(10)
    a.run(until=24)
    assert a.time == 24
    fr, fa = patch_fields(ref), patch_fields(a)
    for k in fr:
        assert fr[k].tobytes() == fa[k].tobytes(), k
    assert_same_outputs(tmp_path / "ref" / "out", tmp_path / "a" / "out", [4, 8, 12, 16, 20, 24])
    m = read_manifest(tmp_path / "a" / "out")
    assert m["run"]["status"] == "completed" and m["run"]["last_step"] == 24

def test_extend_from_end_checkpoint(lb, device, tmp_path):
    ref = make(lb, device, "trt2", tmp_path / "ref", out=tmp_path / "ref" / "out")
    ref.run(30)
    ref.write_checkpoint()
    del ref
    a = make(lb, device, "trt2", tmp_path / "a", out=tmp_path / "a" / "out")
    a.run(16)
    a.write_checkpoint()
    del a
    c = lb.Simulation.restart(str(tmp_path / "a"))
    c.run(until=30)
    assert c.time == 30
    c.write_checkpoint()
    assert_same_checkpoint(ckpt_dir(tmp_path / "ref", 30), ckpt_dir(tmp_path / "a", 30))
    assert_same_outputs(tmp_path / "ref" / "out", tmp_path / "a" / "out", [4, 8, 12, 16, 20, 24, 28])

def test_run_until_frames(lb, device, tmp_path):
    if not lb._turbolbm.graphics:
        pytest.skip("build without graphics")
    from image_output.gfx_helpers import cams

    def box(d):
        sim = lb.Simulation(shape=(16, 12, 12), lattice="D3Q19", collision=lb.TRT(viscosity=0.05), storage="f32", devices=device, health=False)
        sim.init("u", "0.03*sin(2*pi*z/Nz), 0.02*sin(2*pi*x/Nx), 0")
        sim.output.add(lb.Fields(str(d), fields=["rho"], every=1000))
        sim.geometry.add(lb.Sphere((7.5, 5.5, 5.5), 2.5), kind="wall")
        sim.output.add(lb.Images(str(d / "img"), 10, cameras=cams(lb, ("front",)), size=(64, 48)))
        return sim
    ref = box(tmp_path / "ref")
    ref.run(50)
    a = box(tmp_path / "a")
    a.run(20)
    a.run(until=50)
    fr = sorted(p.name for p in (tmp_path / "ref" / "img").rglob("*.png"))
    fa = sorted(p.name for p in (tmp_path / "a" / "img").rglob("*.png"))
    assert fr == fa and len(fa) == 5
    for n in fa:
        assert next((tmp_path / "ref" / "img").rglob(n)).read_bytes() == next((tmp_path / "a" / "img").rglob(n)).read_bytes(), n
    ft = read_manifest(tmp_path / "a")["frame_time"]
    assert sum(e["frames"] for e in ft) == 5

def test_run_until_refusals(lb, device, tmp_path):
    sim, _ = single_level(lb, device, tmp_path / "o")
    sim.run(10)
    with pytest.raises(ValueError, match="IO-32"):
        sim.run(until=5)
    assert sim.time == 10
    sim.run(until=10)
    assert sim.time == 10
    with pytest.raises(TypeError):
        sim.run(5, until=20)
    with pytest.raises(TypeError):
        sim.run()
    sim.run(until=15)
    assert sim.time == 15

def _refined_checkpoint(lb, device, root):
    a = make(lb, device, "trt2", root)
    a.run(4)
    a.write_checkpoint()
    return ckpt_dir(root, 4)

def test_restart_refusals(lb, device, tmp_path):
    d = _refined_checkpoint(lb, device, tmp_path / "a")
    with pytest.raises(ValueError, match="IO-31"):
        lb.Simulation.restart(str(d), blocks=(2, 1, 1))
    cam = lb.Camera("front", (16.0, -40.0, 20.0), (16.0, 12.0, 0.0))
    with pytest.raises(lb.ConfigurationError, match="image outputs are not yet supported with mesh refinement"):
        lb.Simulation.restart(str(d), images=[lb.Images(str(tmp_path / "img"), 4, cameras=[cam], size=(64, 48))])
    if lb._turbolbm.graphics and sys.platform == "win32":
        with pytest.raises(lb.ConfigurationError, match="GFX-35"):
            lb.Simulation.restart(str(d), window=lb.Window(headless=True))
    ok = lb.Simulation.restart(str(d), images=[])
    assert ok.time == 4

    edited = tmp_path / "edited" / d.name
    shutil.copytree(d, edited)
    toml_path = edited / "checkpoint.toml"
    text = toml_path.read_text()
    toml_path.write_text(re.sub(r"(\[\[patch\]\][^\[]*?lo = )\[8, 6, 0\]", r"\1[8, 4, 0]", text, count=1))
    assert toml_path.read_text() != text
    with pytest.raises(ValueError, match="IO-19"):
        lb.Simulation.restart(str(edited))

    missing = tmp_path / "missing" / d.name
    shutil.copytree(d, missing)
    (missing / "patch_1.h5").unlink()
    with pytest.raises(OSError, match="IO-19"):
        lb.Simulation.restart(str(missing))

def test_single_level_format_unchanged(lb, device, tmp_path):
    sim, _ = single_level(lb, device, tmp_path / "o")
    sim.checkpoint(str(tmp_path / "ck"), BIG)
    sim.run(5)
    sim.write_checkpoint()
    d = ckpt_dir(tmp_path / "ck", 5)
    t = tomllib.loads((d / "checkpoint.toml").read_text())
    assert t["checkpoint"]["format_version"] == 1 and "patch" not in t and "patches" not in t["checkpoint"]
    assert sorted(p.name for p in d.glob("*.h5")) == ["block_0.h5"]

def test_periodic_checkpoints_refined(lb, device, tmp_path):
    ref = make(lb, device, "trt2", tmp_path / "ref")
    ref.run(20)
    ref.write_checkpoint()
    a = CASES["trt2"](lb, device)
    a.checkpoint(str(tmp_path / "a"), 5, keep=2)
    a.run(17)
    assert ckpt_steps(tmp_path / "a") == [10, 15]
    del a
    c = lb.Simulation.restart(str(tmp_path / "a"))
    assert c.time == 15
    c.run(5)
    c.write_checkpoint()
    assert_same_checkpoint(ckpt_dir(tmp_path / "ref", 20), ckpt_dir(tmp_path / "a", 20))

def test_stop_refined(lb, device, tmp_path):
    ref = make(lb, device, "trt2", tmp_path / "ref")
    ref.run(150)
    ref.write_checkpoint()
    a = make(lb, device, "trt2", tmp_path / "a", out=tmp_path / "a" / "out", out_every=1000)
    a.finalize()
    (tmp_path / "a" / "STOP").write_text("stop\n")
    a.run(1000)
    assert a.stopped is True and a.time == 100
    assert ckpt_steps(tmp_path / "a") == [100]
    assert read_manifest(tmp_path / "a")["run"]["status"] == "stopped"
    del a
    c = lb.Simulation.restart(str(tmp_path / "a"))
    c.run(50)
    assert read_manifest(tmp_path / "a")["run"]["status"] == "completed"
    c.write_checkpoint()
    assert_same_checkpoint(ckpt_dir(tmp_path / "ref", 150), ckpt_dir(tmp_path / "a", 150))
