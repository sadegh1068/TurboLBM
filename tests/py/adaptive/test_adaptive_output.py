# Fields(levels="all"), amr_slice and amr_sample: the VTKHDF file with every level, read back with h5py (and with VTK if it is installed), against field(name, patch), amr_field and amr_tiles bit for bit.
from pathlib import Path

import h5py
import numpy as np
import pytest

NEVER = 10**8
NAMES = ("rho", "u")

# reading
def read_amr(path):
    """(attributes of /VTKHDF, [level: {"dx": spacing, "boxes": [(lo, n, {name: (nx, ny, nz[, C])})]}]). lo and n in cells of the level, 2 or 3 entries by the dimension.
    In 2D the boxes of level l are 2^l layers thick: the layers are checked to be equal and layer 0 is returned."""
    with h5py.File(path, "r") as f:
        r = f["VTKHDF"]
        att = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in r.attrs.items()}
        assert att["Type"] == "OverlappingAMR", att["Type"]
        dim = int(att["turbolbm_dim"])
        levels = []
        while f"Level{len(levels)}" in r:
            level, g = len(levels), r[f"Level{len(levels)}"]
            data = {k: np.array(v) for k, v in g["CellData"].items()}
            boxes, off = [], 0
            for b in np.array(g["AMRBox"]):
                lo, n = b[0::2], b[1::2] - b[0::2] + 1
                cells = int(np.prod(n))
                arrays = {}
                for k, v in data.items():
                    a = v[off:off + cells].reshape((n[2], n[1], n[0]) + v.shape[1:])
                    a = a.transpose((2, 1, 0) + tuple(range(3, a.ndim)))
                    if dim == 2:
                        assert n[2] == 2**level and lo[2] == 0, (level, lo, n)
                        assert all(a[:, :, k2].tobytes() == a[:, :, 0].tobytes() for k2 in range(a.shape[2])), (k, level)
                        a = a[:, :, :1]
                    arrays[k] = np.ascontiguousarray(a)
                boxes.append((tuple(int(x) for x in lo[:dim]), tuple(int(x) for x in n[:dim]), arrays))
                off += cells
            for k, v in data.items():
                assert len(v) == off, (k, level, len(v), off)
            levels.append({"dx": float(g.attrs["Spacing"][0]), "boxes": boxes})
    return att, levels

def check_cover(levels, shape):
    """vtkGhostType is 8 exactly in the cells that a box of the next level covers, and the cells that are not covered fill the domain once: no gap, no cell twice."""
    dim = len(shape)
    seen = np.zeros(tuple(n * 2 ** (len(levels) - 1) for n in shape), int)   # in cells of the finest level
    for level, L in enumerate(levels):
        finer = levels[level + 1]["boxes"] if level + 1 < len(levels) else []
        step = 2 ** (len(levels) - 1 - level)
        for lo, n, a in L["boxes"]:
            covered = np.zeros(n, bool)
            for flo, fn, _ in finer:
                at = tuple(slice(max(flo[d] // 2 - lo[d], 0), max((flo[d] + fn[d]) // 2 - lo[d], 0)) for d in range(dim))
                covered[at] = True
            ghost = a["vtkGhostType"].reshape(n)
            assert np.array_equal(ghost, np.where(covered, 8, 0)), (level, lo)
            for cell in np.argwhere(~covered):
                seen[tuple(slice((lo[d] + cell[d]) * step, (lo[d] + cell[d] + 1) * step) for d in range(dim))] += 1
    assert (seen == 1).all(), ("gap or doubled cell", np.unique(seen))

def same(a, b, what):
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    assert a.shape == b.shape and a.dtype == b.dtype, (what, a.shape, b.shape, a.dtype, b.dtype)
    assert a.tobytes() == b.tobytes(), (what, float(np.nanmax(np.abs(a.astype(float) - b))))

def of_field(sim, name, shape, patch=0):
    """field(name, patch) as (nx, ny[, nz][, C]), the axes of `shape`."""
    a = np.asarray(sim.field(name, patch))
    return a[:, :, 0] if len(shape) == 2 else a

def of_box(arrays, name, dim):
    return arrays[name][:, :, 0] if dim == 2 else arrays[name]

def check_root(path, sim, shape):
    att, levels = read_amr(path)
    assert levels[0]["boxes"][0][:2] == ((0,) * len(shape), tuple(shape)) and len(levels[0]["boxes"]) == 1
    assert int(att["turbolbm_step"]) == sim.time and int(att["turbolbm_valid_time"]) == sim.time
    assert [L["dx"] for L in levels] == [0.5**l for l in range(len(levels))]
    assert np.array_equal(att["Origin"], [-0.5] * 3)
    for name in NAMES:
        same(of_box(levels[0]["boxes"][0][2], name, len(shape)), of_field(sim, name, shape), name)
    check_cover(levels, shape)
    return levels

def outputs(lb, sim, tmp_path, every, names=NAMES, root_too=False):
    sim.output.add(lb.Fields(str(tmp_path / "all"), list(names), every, levels="all"))
    if root_too:
        sim.output.add(lb.Fields(str(tmp_path / "root"), list(names), every))

def file_at(tmp_path, step, sub="all"):
    return tmp_path / sub / f"fields_{step:010d}.vtkhdf"

def waves(sim, shape):
    if len(shape) == 2:
        sim.init("u", "0.03*sin(2*pi*y/Ny) + 0.01*cos(4*pi*x/Nx), 0.02*sin(2*pi*x/Nx + 0.7)")
    else:
        sim.init("u", "0.03*sin(2*pi*y/Ny) + 0.01*sin(2*pi*z/Nz), 0.02*sin(2*pi*x/Nx + 0.7), 0.01*cos(2*pi*x/Nx)")

def make(lb, device, shape, **kw):
    sim = lb.Simulation(shape=shape, lattice="D2Q9" if len(shape) == 2 else "D3Q19", collision=lb.TRT(viscosity=1 / 64), storage="f32", devices=device, **kw)
    return sim

# boxes of add_refinement: (lo, hi, parent)
STATIC = {
    "2d": ((32, 24), [((8, 6), (20, 18), 0), ((24, 4), (28, 12), 0), ((4, 6), (14, 16), 1)]),
    "3d": ((20, 16, 12), [((4, 3, 2), (14, 12, 9), 0), ((2, 2, 2), (12, 12, 10), 1), ((16, 3, 2), (19, 8, 6), 0)]),
}

# static patches
def patch_box(info, dim):
    """(lo, n) of a patch in the cells of its level, from the centre of its first cell in root coordinates."""
    return tuple(round((info["origin"][d] + 0.5) / info["dx"] - 0.5) for d in range(dim)), info["interior"][:dim]

@pytest.mark.parametrize("name", list(STATIC))
def test_static_patches(lb, device, tmp_path, name):
    shape, patches = STATIC[name]
    dim = len(shape)
    sim = make(lb, device, shape)
    for lo, hi, parent in patches:
        sim.add_refinement(lo, hi, parent=parent)
    waves(sim, shape)
    outputs(lb, sim, tmp_path, 4, root_too=True)
    for step in (4, 8):
        sim.run(4)
        levels = check_root(file_at(tmp_path, step), sim, shape)
        assert len(levels) == 3
        found = 0
        for p, info in enumerate(sim.patches[1:], 1):
            lo, n = patch_box(info, dim)
            (box,) = [b for b in levels[info["level"]]["boxes"] if b[0] == lo]
            assert box[1] == n
            for f in NAMES:
                same(of_box(box[2], f, dim), of_field(sim, f, shape, p), (f, p))
            found += 1
        assert found == sum(len(L["boxes"]) for L in levels[1:]) == len(patches)
        # The root level and the root output of today: the same values, at the same places (cell centres of one, points of the other).
        with h5py.File(file_at(tmp_path, step, "root"), "r") as f:
            r = f["VTKHDF"]
            assert r.attrs["Type"] == b"ImageData" and np.array_equal(r.attrs["Origin"], [0, 0, 0]) and np.array_equal(r.attrs["Spacing"], [1, 1, 1])
            for fname in NAMES:
                a = np.array(r[f"PointData/{fname}"])
                a = a.reshape(shape[::-1] + a.shape[dim:]).transpose(tuple(range(dim))[::-1] + tuple(range(dim, a.ndim)))
                same(of_box(levels[0]["boxes"][0][2], fname, dim), a, ("root file", fname))
    series = (tmp_path / "all" / "fields.vtkhdf.series").read_text()
    assert "fields_0000000004.vtkhdf" in series and "fields_0000000008.vtkhdf" in series

# adaptive tiles
AMR = {
    "2d": ((32, 24), dict(levels=2, block=4), {1: [(1, 1), (2, 1), (6, 4)], 2: [(2, 2), (3, 2)]}),
    "3d": ((16, 16, 16), dict(levels=2, block=4), {1: [(1, 1, 1), (2, 2, 2)], 2: [(2, 2, 2)]}),
}

def vortex(sim, shape):
    r2 = "(((x-0.4*Nx)/2.5)**2 + ((y-0.45*Ny)/2.5)**2" + (" + ((z-0.5*Nz)/2.5)**2" if len(shape) == 3 else "") + ")"
    u = f"0.08 - 0.04*((y-0.45*Ny)/2.5)*exp(-0.5*{r2}), 0.01 + 0.04*((x-0.4*Nx)/2.5)*exp(-0.5*{r2})"
    sim.init("u", u + (", 0" if len(shape) == 3 else ""))

def check_tiles(levels, sim, shape, names=NAMES):
    """Every level of the file holds the blocks of amr_tiles with the values of amr_field; returns the sets of tiles."""
    dim, w = len(shape), 2 * sim.amr_info()["block"]
    sets = []
    for l in range(1, sim.amr_info()["levels"][-1]["level"] + 1):
        tiles = [tuple(int(v) for v in t) for t in sim.amr_tiles(l)]
        sets.append(tiles)
        if not tiles:
            assert len(levels) <= l
            continue
        boxes = levels[l]["boxes"]
        assert [b[0] for b in boxes] == [tuple(t[d] * w for d in range(dim)) for t in tiles] and all(b[1] == (w,) * dim for b in boxes), l
        for f in names:
            t, a = sim.amr_field(f, l)
            for i, box in enumerate(boxes):
                same(of_box(box[2], f, dim), a[i][:, :, 0] if dim == 2 else a[i], (f, l, i))
    return sets

@pytest.mark.parametrize("name", list(AMR))
def test_tiles_that_change(lb, device, tmp_path, name):
    shape, par, chosen = AMR[name]
    sim = make(lb, device, shape)
    vortex(sim, shape)
    sim.amr(sensor="vorticity", u_ref=0.05, refine=0.1, every=NEVER, buffer=2, fill=False, **par)
    outputs(lb, sim, tmp_path, 2)
    sim.run(2)
    levels = check_root(file_at(tmp_path, 2), sim, shape)
    first = check_tiles(levels, sim, shape)
    assert len(levels) == 3 and all(first)   # the sensor refines both levels
    sim.amr_regrid(tiles=chosen)
    sim.run(2)
    levels = check_root(file_at(tmp_path, 4), sim, shape)
    second = check_tiles(levels, sim, shape)
    assert second != first and set(chosen[2]) <= set(t[:len(shape)] for t in second[1])
    sim.amr_regrid(tiles={})   # no tile at all: the file holds the root alone
    sim.run(2)
    assert len(check_root(file_at(tmp_path, 6), sim, shape)) == 1

def test_the_vtk_reader(lb, device, tmp_path):
    """The reader of VTK (the one of ParaView) finds the boxes, hides the covered cells and gives the values; in 2D and 3D."""
    vtk = pytest.importorskip("vtk")
    from vtk.util.numpy_support import vtk_to_numpy
    for name, (shape, par, _) in AMR.items():
        dim = len(shape)
        sim = make(lb, device, shape)
        vortex(sim, shape)
        sim.amr(sensor="vorticity", u_ref=0.05, refine=0.1, every=NEVER, buffer=2, fill=False, **par)
        outputs(lb, sim, tmp_path / name, 2)
        sim.run(2)
        _, levels = read_amr(file_at(tmp_path / name, 2))
        reader = vtk.vtkHDFReader()
        reader.SetFileName(str(file_at(tmp_path / name, 2)))
        reader.Update()
        amr = reader.GetOutputDataObject(0)
        assert amr.GetNumberOfLevels() == len(levels)
        volume = 0.0
        for l, L in enumerate(levels):
            count = amr.GetNumberOfDataSets(l) if hasattr(amr, "GetNumberOfDataSets") else amr.GetNumberOfBlocks(l)
            assert count == len(L["boxes"])
            for i, (lo, n, arrays) in enumerate(L["boxes"]):
                grid = amr.GetDataSetAsCartesianGrid(l, i) if hasattr(amr, "GetDataSetAsCartesianGrid") else amr.GetDataSet(l, i)
                bounds = grid.GetBounds()
                for d in range(dim):
                    assert bounds[2 * d] == -0.5 + lo[d] * 0.5**l and bounds[2 * d + 1] == -0.5 + (lo[d] + n[d]) * 0.5**l
                ghost = vtk_to_numpy(grid.GetCellData().GetArray("vtkGhostType"))
                layers = 2**l if dim == 2 else 1
                assert np.array_equal(ghost.reshape((layers,) + n[::-1]) if dim == 2 else ghost.reshape(n[::-1]),
                                      np.broadcast_to(arrays["vtkGhostType"].reshape(n).T, (layers,) + n[::-1]) if dim == 2 else arrays["vtkGhostType"].T), (l, i)
                rho = vtk_to_numpy(grid.GetCellData().GetArray("rho"))[:int(np.prod(n))]
                same(rho.reshape(n[::-1]).T, of_box(arrays, "rho", dim), (l, i))
                s = grid.GetSpacing()
                volume += (ghost == 0).sum() * s[0] * s[1] * s[2]
        assert volume == float(np.prod(shape))   # exact: every cell volume is a power of two

# no refinement
def test_without_refinement(lb, device, tmp_path):
    shape = (16, 12, 8)
    sim = make(lb, device, shape)
    waves(sim, shape)
    outputs(lb, sim, tmp_path, 3, root_too=True)
    sim.run(3)
    levels = check_root(file_at(tmp_path, 3), sim, shape)
    assert len(levels) == 1
    with h5py.File(file_at(tmp_path, 3, "root"), "r") as f:
        same(levels[0]["boxes"][0][2]["rho"], np.array(f["VTKHDF/PointData/rho"]).T, "rho")

# units, refusals, restart
@pytest.mark.parametrize("si", [False, True])
def test_units_and_temperature(lb, device, tmp_path, si):
    """rho, u and T of every level in SI units, or unchanged without units: the same conversion as the root file."""
    shape, patches = STATIC["2d"]
    units = lb.Units(length=(0.003, 1.0), velocity=(1.7, 0.1), density=(1.2, 1.0)) if si else None
    sim = make(lb, device, shape, units=units, modules=[lb.Thermal(tau=0.6, T0=1.0, T_ref=1.0)])
    for lo, hi, parent in patches:
        sim.add_refinement(lo, hi, parent=parent)
    waves(sim, shape)
    sim.init("T", "1 + 0.2*sin(2*pi*x/Nx)*cos(2*pi*y/Ny)")
    names = ("rho", "u", "T")
    outputs(lb, sim, tmp_path, 2, names=names, root_too=True)
    sim.run(2)
    att, levels = read_amr(file_at(tmp_path, 2))
    m, kg, s = (units.m, units.kg, units.s) if si else (1.0, 1.0, 1.0)
    assert int(att["turbolbm_si"]) == int(si) and np.array_equal(att["turbolbm_units"], [m, kg, s])
    assert [L["dx"] for L in levels] == [m * 0.5**l for l in range(len(levels))] and len(levels) == 3
    assert np.array_equal(att["Origin"], [-0.5 * m] * 3)
    for name, (a, b, c) in {"rho": (-3, 1, 0), "u": (1, 0, -1), "T": (0, 0, 0)}.items():
        k = m**a * kg**b * s**c
        for p, info in enumerate(sim.patches):
            lo = (0, 0) if p == 0 else patch_box(info, 2)[0]
            (box,) = [x for x in levels[info["level"]]["boxes"] if x[0] == lo]
            v = of_field(sim, name, shape, p)
            want = v if k == 1.0 else (v.astype(np.float64) * k).astype(np.float32)
            same(of_box(box[2], name, 2), want, (name, p))
        with h5py.File(file_at(tmp_path, 2, "root"), "r") as f:   # the root level converts as the file of today does
            r = np.array(f[f"VTKHDF/PointData/{name}"])
        same(of_box(levels[0]["boxes"][0][2], name, 2), np.ascontiguousarray(r.reshape(shape[::-1] + r.shape[2:]).swapaxes(0, 1)), ("root file", name))

@pytest.mark.parametrize("kw", [dict(box=((0, 0, 0), (8, 8, 1))), dict(stride=2), dict(formats=("vtk",)), dict(formats=("vtkhdf", "vtk")), dict(levels="finest"), dict(levels="All")])
def test_refusals(lb, device, tmp_path, kw):
    sim = make(lb, device, (16, 12))
    with pytest.raises(Exception, match="[56]"):
        sim.output.add(lb.Fields(str(tmp_path), ["rho"], 2, **({"levels": "all"} | kw)))
        sim.run(2)
    assert not list(Path(tmp_path).glob("*.vtkhdf"))

def test_restart(lb, device, tmp_path):
    shape, par, _ = AMR["2d"]

    def build(folder):
        sim = make(lb, device, shape)
        vortex(sim, shape)
        sim.amr(sensor="vorticity", u_ref=0.05, refine=0.1, every=4, buffer=2, fill=False, **par)
        outputs(lb, sim, folder, 4)
        sim.checkpoint(str(folder / "ck"), 4)
        return sim

    build(tmp_path / "whole").run(8)
    build(tmp_path / "half").run(4)
    lb.Simulation.restart(str(tmp_path / "half" / "ck")).run(4)
    a, b = read_amr(file_at(tmp_path / "whole", 8)), read_amr(file_at(tmp_path / "half", 8))
    assert len(a[1]) == len(b[1]) == 3
    for x, y in zip(a[1], b[1]):
        assert [box[:2] for box in x["boxes"]] == [box[:2] for box in y["boxes"]]
        for bx, by in zip(x["boxes"], y["boxes"]):
            for name in bx[2]:
                same(bx[2][name], by[2][name], name)

# amr_slice and amr_sample
@pytest.mark.parametrize("name", list(AMR))
def test_slice_and_sample_of_tiles(lb, device, tmp_path, name):
    """The uncovered cells of a slice paint the plane of amr_composite once; a sampled point reads the finest cell that holds it."""
    shape, par, _ = AMR[name]
    dim = len(shape)
    sim = make(lb, device, shape)
    vortex(sim, shape)
    sim.amr(sensor="vorticity", u_ref=0.05, refine=0.1, every=NEVER, buffer=2, fill=False, **par)
    sim.run(2)
    whole = {f: sim.amr_composite(f) for f in NAMES}
    if dim == 2:
        whole = {f: v[:, :, 0] for f, v in whole.items()}
    fine = 4   # two levels
    planes = [(2, 0.0)] if dim == 2 else [(0, 6.3), (1, 7.1), (2, 8.0)]
    for axis, position in planes:
        out = sim.amr_slice(axis, position, NAMES, path=tmp_path / "slice.npz")
        plane = [d for d in range(dim) if d != axis]
        assert max(e["level"] for e in out) == 2
        seen = np.zeros([shape[d] * fine for d in plane], int)
        got = {f: np.zeros(seen.shape + whole[f].shape[dim:], np.float32) for f in NAMES}
        for e in out:
            r = fine >> e["level"]
            at = tuple(slice(round((o + 0.5) / e["dx"]) * r, (round((o + 0.5) / e["dx"]) + n) * r) for o, n in zip(e["origin"], e["covered"].shape))
            mask = np.kron(~e["covered"], np.ones((r,) * len(plane))).astype(bool)
            seen[at][mask] += 1
            for f in NAMES:
                v = e[f]
                for d in range(len(plane)):
                    v = np.repeat(v, r, axis=d)
                got[f][at][mask] = v[mask]
        assert (seen == 1).all(), np.unique(seen)
        for f in NAMES:
            want = whole[f] if axis >= dim else np.take(whole[f], int(np.floor((position + 0.5) * fine)), axis=axis)
            same(got[f], want, (f, axis))
        saved = np.load(tmp_path / "slice.npz")
        assert len(saved["level"]) == len(out) and list(saved["axes"]) == [("x", "y", "z")[d] for d in plane]
        for i, e in enumerate(out):
            same(saved[f"u_{i}"], e["u"], i)
    points = np.random.default_rng(1).uniform(-0.5, np.array(shape) - 0.5 - 1e-9, size=(400, dim))
    cell = tuple(np.floor((points + 0.5) * fine).astype(int).T)
    finest = np.zeros([n * fine for n in shape], int)
    for l in (1, 2):
        w = 2 * sim.amr_info()["block"] * (fine >> l)
        for t in sim.amr_tiles(l):
            finest[tuple(slice(int(t[d]) * w, (int(t[d]) + 1) * w) for d in range(dim))] = l
    for f in NAMES:
        values, levels = sim.amr_sample(points, f)
        same(values, whole[f][cell], f)
        assert np.array_equal(levels, finest[cell]) and set(levels) == {0, 1, 2}
    with pytest.raises(ValueError):
        sim.amr_sample(np.full((1, dim), -0.6), "rho")
    with pytest.raises(ValueError):
        sim.amr_slice(0, shape[0], "rho")

def test_slice_of_static_patches(lb, device):
    shape, patches = STATIC["3d"]
    sim = make(lb, device, shape)
    for lo, hi, parent in patches:
        sim.add_refinement(lo, hi, parent=parent)
    waves(sim, shape)
    sim.run(2)
    infos = sim.patches
    for z, levels in ((5.2, [0, 1, 1, 2]), (7.2, [0, 1])):   # all patches hold z = 5.2; one holds z = 7.2
        out = sim.amr_slice("z", z, "u")
        assert [e["level"] for e in out] == levels
        for e in out:
            dx, layer = e["dx"], int(np.floor((z + 0.5) / e["dx"]))
            (p,) = [i for i, info in enumerate(infos) if info["level"] == e["level"] and tuple(info["origin"][:2]) == tuple(o + 0.5 * dx for o in e["origin"])]
            lo = round((infos[p]["origin"][2] + 0.5) / dx - 0.5)
            same(e["u"], np.asarray(sim.field("u", p))[:, :, layer - lo], p)
            assert e["covered"].any() == (e["level"] + 1 in levels and any(infos[c]["parent"] == p for c in range(1, len(infos))))

def refine_box(sim, kind):
    if kind == "patch":
        sim.add_refinement((8, 8), (20, 16))
    else:
        sim.amr(levels=1, block=4, u_ref=0.05, refine=1e6, every=0, buffer=1, fill=False)
        sim.amr_regrid({1: [(i, j) for i in range(2, 5) for j in range(2, 4)]})

@pytest.mark.parametrize("kind", ["patch", "tiles"])
def test_sample_of_a_known_field(lb, device, kind):
    """A linear velocity at the start: every sampled value is that of the centre of the cell, worked out by hand."""
    sim = make(lb, device, (32, 24))
    sim.init("u", "0.001*x + 0.002*y, 0.03 - 0.001*x")
    refine_box(sim, kind)
    points = np.random.default_rng(2).uniform(-0.5, np.array([32, 24]) - 0.5 - 1e-9, size=(300, 2))
    fine = ((points >= [7.5, 7.5]) & (points < [19.5, 15.5])).all(axis=1)
    dx = np.where(fine, 0.5, 1.0)[:, None]
    x, y = ((np.floor((points + 0.5) / dx) + 0.5) * dx - 0.5).T
    values, levels = sim.amr_sample(points, "u")
    assert np.array_equal(levels, fine.astype(int)) and 0 < fine.sum() < 300
    assert np.abs(values[:, :2] - np.stack([0.001 * x + 0.002 * y, 0.03 - 0.001 * x], axis=1)).max() < 1e-6

@pytest.mark.parametrize("kind", ["patch", "tiles"])
def test_units_in_slice_and_sample(lb, device, kind):
    """The eddy viscosity has the unit of the unrefined grid on every level; a name without a known conversion is refused, as in amr_composite."""
    sim = lb.Simulation(shape=(32, 24), lattice="D2Q9", collision=lb.TRT(viscosity=0.002), devices=device)
    sim.add(lb.Subgrid("wale"))
    vortex(sim, (32, 24))
    refine_box(sim, kind)
    sim.run(2)
    out = sim.amr_slice("z", 0, "wale_nu_t")
    raw = {0: np.asarray(sim.field("wale_nu_t"))[:, :, 0]}
    for e in out:
        if e["level"] == 1 and kind == "tiles":
            tiles, a = sim.amr_field("wale_nu_t", 1)
            (i,) = [i for i, t in enumerate(tiles) if tuple(-0.5 + 4 * t) == e["origin"]]
            v = a[i][:, :, 0]
        else:
            v = raw[0] if e["level"] == 0 else np.asarray(sim.field("wale_nu_t", 1))[:, :, 0]
        assert v.max() > 0
        same(e["wale_nu_t"], (v / 2 ** e["level"]).astype(np.float32), e["level"])
        at = [(e["origin"][d] + 0.25 * e["dx"]) for d in range(2)]
        assert e["covered"][0, 0] or sim.amr_sample([at], "wale_nu_t")[0][0] == e["wale_nu_t"][0, 0]
    for call in (lambda: sim.amr_slice("z", 0, ["u", "flags"]), lambda: sim.amr_sample([(1, 1)], "reg_s")):
        with pytest.raises(ValueError, match="no conversion between the units"):
            call()

def test_outputs_of_long_runs(lb, device, tmp_path):
    """Outputs more than 100 steps apart, two in one call of run."""
    shape, par, _ = AMR["2d"]

    def build(folder):
        sim = make(lb, device, shape)
        vortex(sim, shape)
        sim.amr(sensor="vorticity", u_ref=0.05, refine=0.1, every=NEVER, buffer=2, fill=False, **par)
        outputs(lb, sim, folder, 250)
        return sim

    two = build(tmp_path / "two")
    two.run(500)
    levels = check_root(file_at(tmp_path / "two", 500), two, shape)
    check_tiles(levels, two, shape)
    one = build(tmp_path / "one")
    one.run(250)
    check_tiles(check_root(file_at(tmp_path / "one", 250), one, shape), one, shape)
    for x, y in zip(read_amr(file_at(tmp_path / "one", 250))[1], read_amr(file_at(tmp_path / "two", 250))[1], strict=True):
        assert [b[:2] for b in x["boxes"]] == [b[:2] for b in y["boxes"]]
        for bx, by in zip(x["boxes"], y["boxes"]):
            for name in bx[2]:
                same(bx[2][name], by[2][name], name)

def test_run_record(lb, device, tmp_path):
    """run_manifest.toml holds the settings of sim.amr."""
    import tomllib
    for amr in (True, False):
        out = tmp_path / str(amr)
        sim = lb.Simulation(shape=(64, 32), lattice="D2Q9", collision=lb.TRT(viscosity=1 / 64), storage="f32", devices=device)
        sim.init("u", "0.04 + 0.01*sin(2*pi*y/32), 0.01*sin(2*pi*x/64)")
        if amr:
            sim.amr(levels=2, block=8, buffer=3, u_ref=0.04, refine=0.07, region=((32, 0), (64, 32)), max_tiles=[5, 6])
        sim.output.add(lb.Fields(str(out), every=4, fields=["u"]))
        sim.run(4)
        files = list(out.rglob("run_manifest.toml"))
        assert len(files) == 1
        record = tomllib.loads(files[0].read_text(encoding="utf8"))
        if not amr:
            assert "amr" not in record
            continue
        amr = record["amr"]
        assert (amr["levels"], amr["block"], amr["buffer"], amr["sensor"], amr["refine"], amr["u_ref"], amr["max_tiles"]) == (2, 8, 3, "vorticity", 0.07, 0.04, [5, 6])
        assert amr["region"] == [[32, 0, 0], [64, 32, 1]] and amr["coarsen"] < amr["refine"] and amr["every"] > 0
