# sim.amr: given sets of tiles, thin walls, walls in tiles against the uniform fine grid, units and limits of the readers, and the state between two run() calls.
import numpy as np
import pytest

from adaptive.reference import tiles_of

UREF = 0.05

def make(lb, device, shape=(32, 24), shapes=(), **kw):
    sim = lb.Simulation(shape=shape, lattice="D2Q9", collision=lb.TRT(viscosity=1 / 64), storage="f32", devices=device)
    for s in shapes:
        sim.geometry.add(s, kind="wall")
    sim.init("u", "0.03*sin(2*pi*y/24) - 0.04*((y-11)/3)*exp(-0.5*(((x-12)/3)**2 + ((y-11)/3)**2)), 0.04*((x-12)/3)*exp(-0.5*(((x-12)/3)**2 + ((y-11)/3)**2))")
    sim.amr(**({"levels": 2, "block": 4, "buffer": 2, "u_ref": UREF, "refine": 0.12, "every": 6, "max_tiles": 10**6} | kw))
    return sim

def fields(sim):
    return [np.asarray(sim.field("u")).tobytes()] + [np.asarray(sim.amr_field(n, l)[1]).tobytes() for l in (1, 2) for n in ("rho", "u")] + [np.asarray(sim.amr_tiles(l)).tobytes() for l in (1, 2)]

def test_a_given_set_holds_until_the_next_multiple(lb, device):
    sim = make(lb, device)
    sim.run(6)
    before = sim.amr_info()["regrids"]
    sim.amr_regrid(tiles={1: [(7, 5)]})   # at step 6, whose scheduled regrid has not run yet
    sim.run(6)
    assert tiles_of(sim, 1, 2) == [(7, 5, 0)] and sim.amr_info()["regrids"] == before + 1
    sim.run(1)
    assert tiles_of(sim, 1, 2) != [(7, 5, 0)] and sim.amr_info()["regrids"] == before + 2

@pytest.mark.parametrize("why_not", [None, "region", "given tiles"])
def test_the_cost_warning_names_filling_where_it_can_take_the_whole_domain(lb, device, why_not):
    """The sensor wants the blocks of one colour of a chess board, which costs more than the uniform fine grid."""
    if "cpu" in str(device).lower():
        pytest.skip("the estimate holds for a GPU")
    sim = lb.Simulation(shape=(512, 512), lattice="D2Q9", collision=lb.TRT(viscosity=0.01), storage="f32", devices=device)
    sim.init("u", "0.02*sin(2*pi*(y - 3.5)/16), 0.02*sin(2*pi*(x - 3.5)/16)")
    sim.amr(levels=1, block=8, u_ref=UREF, refine=9.0 if why_not == "given tiles" else 0.21, every=0, buffer=1, fill=False, region=((0, 0), (512, 504)) if why_not == "region" else None)
    if why_not == "given tiles":
        sim.amr_regrid(tiles={1: [(i, j) for i in range(64) for j in range(64) if (i + j) % 2 == 1]})
    assert {(t[0] + t[1]) % 2 for t in sim.amr_tiles(1)} == {1} and len(sim.amr_tiles(1)) == (2016 if why_not == "region" else 2048)
    text = [w for w in sim.warnings() if "uniform grid of the finest cells" in w]
    assert len(text) == 1 and ("Or leave `fill` on" in text[0]) == (why_not is None), sim.warnings()

def test_every_0_never_regrids(lb, device):
    sim = make(lb, device, every=0)
    sim.run(3)
    sim.amr_regrid(tiles={1: [(1, 1)]})
    sim.run(40)
    assert tiles_of(sim, 1, 2) == [(1, 1, 0)] and sim.amr_info()["regrids"] == 1

@pytest.mark.parametrize("y,refused", [(9.75, set()), (10.0, {(2, 2), (3, 2)})])
def test_a_plate_thinner_than_a_cell(lb, device, y, refused):
    """At y = 9.75, a cell centre of level 1 only, the plate is a wall of the tiles that the root does not have: allowed. At y = 10, a root centre only, the flow of a tile would cross it: the blocks above it or
    with it below a ghost cell are refused."""
    sim = make(lb, device, levels=1, every=0, shapes=[lb.Box((8.9, y - 0.05, -1), (14.1, y + 0.05, 1))])
    sim.finalize()
    everything = {(i, j) for i in range(8) for j in range(6)}
    before = sim.amr_info()["blocked"]
    sim.amr_regrid(tiles={1: sorted(everything)})
    assert everything - {t[:2] for t in tiles_of(sim, 1, 2)} == refused and sim.amr_info()["blocked"] == before + len(refused)

@pytest.mark.parametrize("lo,hi", [(40.0, 40.0), (39.8, 40.2)])
def test_a_plate_on_one_root_column_refuses_its_block(lb, device, lo, hi):
    """Block 16, also a plate without thickness: a wall of the root at x = 40 only, between the cell centres of level 1."""
    sim = make(lb, device, levels=1, block=16, every=0, shape=(96, 32), shapes=[lb.Box((lo, 8.9, -1), (hi, 14.1, 1))])
    sim.finalize()
    before = sim.amr_info()["blocked"]
    everything = {(i, j) for i in range(6) for j in range(2)}
    sim.amr_regrid(tiles={1: sorted(everything)})
    assert everything - {t[:2] for t in tiles_of(sim, 1, 2)} == {(2, 0)} and sim.amr_info()["blocked"] == before + 1

def test_the_raster_of_level_1_decides_for_level_2(lb, device):
    """A plate at y = 9.75 is a wall of level 1 only. The blocks of level 2 with its cells in them (y 9.5 to 11.5) or below their ghost cells (7.5 to 9.5) are refused, those of level 1 are not."""
    sim = make(lb, device, every=0, shapes=[lb.Box((8.9, 9.7, -1), (14.1, 9.8, 1))])
    sim.finalize()
    first, second = ({(i, j) for i in range(8 * n) for j in range(6 * n)} for n in (1, 2))
    sim.amr_regrid(tiles={1: sorted(first), 2: sorted(second)})
    assert {t[:2] for t in tiles_of(sim, 1, 2)} == first
    assert second - {t[:2] for t in tiles_of(sim, 2, 2)} == {(i, j) for i in (4, 5, 6, 7) for j in (4, 5)}

def test_eddy_viscosity_of_the_composite_is_in_root_units(lb, device):
    sim = lb.Simulation(shape=(16, 16, 16), lattice="D3Q19", collision=lb.TRT(viscosity=1 / 64), storage="f32", devices=device)
    sim.add(lb.Subgrid("wale"))
    sim.init("u", "0.04*sin(2*pi*(y+0.5)/16), 0.02*sin(2*pi*(z+0.5)/16), 0.03*sin(2*pi*(x+0.5)/16)")
    sim.amr(levels=1, block=4, buffer=2, every=0, max_tiles=10**6)
    sim.run(4)
    sim.amr_regrid(tiles={1: [(1, 1, 1), (2, 1, 1)]})
    sim.run(4)
    whole, root = np.asarray(sim.amr_composite("wale_nu_t")), np.asarray(sim.field("wale_nu_t"))
    tiles, a = sim.amr_field("wale_nu_t", 1)
    assert len(tiles) == 2 and a.max() > 0
    for t, block in zip(tiles, a):
        x, y, z = 8 * t
        assert np.array_equal(whole[x:x + 8, y:y + 8, z:z + 8], block / 2)
    assert np.array_equal(whole[::2, ::2, ::2][12:], root[12:])
    with pytest.raises(ValueError, match="units"):
        sim.amr_composite("celltype")

def test_readers_refuse(lb, device):
    plain = lb.Simulation(shape=(16, 16), lattice="D2Q9", collision=lb.TRT(viscosity=1 / 64), storage="f32", devices=device)
    with pytest.raises(ValueError, match="amr"):
        plain.amr_info()
    sim = make(lb, device)
    for call, text in ((lambda: sim.amr_tiles(3), "no level 3 of tiles"), (lambda: sim.amr_field("u", 0), "no level 0 of tiles"), (lambda: sim.field("u", patch=1), "patch"), (lambda: sim.amr_regrid(tiles={1: [(8, 0)]}), "no block"),
                       (lambda: sim.amr_regrid(tiles={3: []}), "no level 3 of tiles")):
        with pytest.raises(ValueError, match=text):
            call()
    with pytest.raises(TypeError, match="must be an integer"):
        sim.amr_regrid(tiles={1: [(1.5, 0)]})
    cube = lb.Simulation(shape=(8, 8, 8), lattice="D3Q19", collision=lb.TRT(viscosity=1 / 64), storage="f32", devices=device)
    cube.amr(levels=1, block=4, buffer=2, every=0)
    with pytest.raises(ValueError, match="3 .3D. indices"):
        cube.amr_regrid(tiles={1: [(1, 0)]})

def open_box_stl(path, lo, hi):
    """box_stl without the face x = hi."""
    box_stl(path, lo, hi)
    text = path.read_text()
    facets = text.split("facet normal")
    keep = [f for f in facets[1:] if sum(abs(float(line.split()[1]) - hi[0]) < 1e-6 for line in f.splitlines() if line.split()[:1] == ["vertex"]) < 3]
    assert len(keep) == len(facets) - 3
    path.write_text(facets[0] + "".join("facet normal" + f for f in keep) + ("" if keep[-1].rstrip().endswith("endsolid") or "endsolid" in keep[-1] else "endsolid\n"))

@pytest.mark.parametrize("repair", [False, True])
def test_an_open_mesh_is_that_of_the_fine_grid(lb, device, tmp_path, repair):
    """Without repair the rays through the missing face stay inside the mesh up to the end of the domain, far beyond its vertices: those cells are walls of the tiles too."""

    def cells(sim):
        a = np.asarray(sim.field("celltype"))
        return a.reshape(a.shape[:3])

    def run(level, **amr):
        k = 2 ** level
        sim = lb.Simulation(shape=(32 * k, 16 * k, 16 * k), lattice="D3Q19", collision=lb.TRT(viscosity=k / 64), storage="f32", devices=device)
        open_box_stl(tmp_path / f"open{level}.stl", *(tuple(k * x + 0.5 * (k - 1) for x in c) for c in ((6.3, 5.3, 5.3), (13.7, 9.2, 9.2))))
        sim.geometry.add(lb.Mesh(str(tmp_path / f"open{level}.stl"), repair=repair), kind="wall")
        if amr:
            sim.amr(levels=1, block=4, buffer=2, u_ref=UREF, refine=TINY, every=0, **amr)
            sim.finalize()
            sim.amr_regrid(tiles={1: [tuple(b) for b in np.ndindex(8, 4, 4)]})
        else:
            sim.finalize()
        return sim
    fine, tiled = run(1), run(0, max_tiles=10**6)
    solid = cells(fine) & 1
    ids, a = tiled.amr_field("celltype", 1)
    assert len(ids) > 60
    beyond = 0
    for (i, j, k), v in zip(np.asarray(ids), np.asarray(a)):
        want = solid[8 * i:8 * i + 8, 8 * j:8 * j + 8, 8 * k:8 * k + 8]
        assert np.array_equal(v.reshape(8, 8, 8) & 1, want), (i, j, k)
        beyond += int(want.any() and 4 * i > 13)
    assert (beyond > 0) == (not repair)
    text = [w for w in tiled.warnings() if "level 1 cross" in w]
    assert len(text) == 1 and ("repair=True resolves" in text[0]) == (not repair) and ("(repair)" in text[0]) == repair, tiled.warnings()

def test_the_composite_has_a_memory_limit(lb, device):
    """1024 x 1024 cells on level 5 are 2^30 cells of 4 bytes, above 2 GiB. No tiles, so that the run itself is small."""
    sim = lb.Simulation(shape=(1024, 1024), lattice="D2Q9", collision=lb.TRT(viscosity=1 / 64), storage="f32", devices=device)
    sim.amr(levels=5, block=16, max_tiles=4)
    with pytest.raises(ValueError, match="2 GiB"):
        sim.amr_composite("rho")
    assert sim.amr_composite("rho", level=1).shape == (2048, 2048, 1)

TINY = 1e-7   # every block with a gradient is wanted

def with_cylinder(lb, device, rest=False, **kw):
    """32 x 24 cells, walls at y = 0 and 23, a staircase cylinder of radius 3.3."""
    sim = lb.Simulation(shape=(32, 24), lattice="D2Q9", collision=lb.TRT(viscosity=1 / 64), storage="f32", devices=device)
    sim.geometry.add(lb.Cylinder((12.3, 11.6, 0.0), 3.3, axis="z"), kind="wall")
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    if not rest:
        sim.init("u", "0.04*sin(pi*(y-0.5)/22), 0")
    sim.amr(**({"levels": 2, "block": 4, "buffer": 2, "u_ref": UREF, "refine": 0.12, "every": 6, "max_tiles": 10**6} | kw))
    return sim

@pytest.mark.parametrize("dim", [2, 3])
def test_a_channel_of_tiles_is_the_fine_grid(lb, device, dim):
    """All tiles on: bit for bit the uniform fine grid. The wall layer of a face is one root cell thick, so the fine grid has walls of two cells."""
    lattice, shape = ("D2Q9", (32, 16)) if dim == 2 else ("D3Q19", (16, 16, 8))
    u = "0.04*(1 - (2*(y+0.5)/{n} - 1)**2) + 0.004*sin(2*pi*(x+0.5)/{m}), 0.004*sin(2*pi*(x+0.5)/{m})" + (", 0.002*sin(2*pi*(z+0.5)/{k})" if dim == 3 else "")
    runs = []
    for f in (1, 2):
        size = tuple(f * n for n in shape)
        sim = lb.Simulation(shape=size, lattice=lattice, collision=lb.TRT(viscosity=f / 64), storage="f32", devices=device)
        sim.init("u", u.format(n=size[1], m=size[0], k=size[-1]))
        if f == 1:
            sim.boundary("y-", lb.Wall())
            sim.boundary("y+", lb.Wall())
            sim.amr(levels=1, block=4, buffer=2, u_ref=UREF, refine=TINY, every=5, max_tiles=10**6)
        else:
            sim.geometry.add(lb.Box((-9, -9, -9), (99, 1.5, 99)), kind="wall")
            sim.geometry.add(lb.Box((-9, size[1] - 2.5, -9), (99, 99, 99)), kind="wall")
        runs.append(sim)
    tiles, fine = runs
    fluid = slice(2, 2 * shape[1] - 2)
    for steps in (0, 1, 16):
        if steps:
            tiles.run(steps)
            fine.run(2 * steps)
        assert tiles.amr_info()["levels"][0]["tiles"] == int(np.prod(shape)) // 4 ** dim
        for name in ("rho", "u"):
            a, b = np.asarray(tiles.amr_composite(name))[:, fluid], np.asarray(fine.field(name))[:, fluid]
            assert np.array_equal(a, b), (steps, name, np.abs(a - b).max())
    assert np.abs(b).max() > 0.01

def box_stl(path, lo, hi):
    p = [[(hi if i >> a & 1 else lo)[a] for a in range(3)] for i in range(8)]
    faces = [(0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6), (0, 1, 4), (1, 5, 4), (2, 6, 3), (3, 6, 7), (0, 4, 2), (2, 4, 6), (1, 3, 5), (3, 7, 5)]
    path.write_text("solid s\n" + "".join("facet normal 0 0 0\nouter loop\n" + "".join("vertex {} {} {}\n".format(*p[i]) for i in t) + "endloop\nendfacet\n" for t in faces) + "endsolid s\n")
    return path

@pytest.mark.parametrize("case", ["mesh", "mesh 3D", "wale", "si"])
def test_a_body_in_tiles_is_that_of_the_fine_grid(lb, device, tmp_path, case):
    """All tiles on, bit for bit the uniform fine grid: a mesh with faces on cell centres (the class of such a cell depends on the axis of the voxeliser), WALE beside walls, a body in SI units."""
    dim = 3 if case in ("mesh 3D", "wale") else 2
    shape = (32, 16) if dim == 2 else (16, 16, 16)
    u = "0.04 + 0.01*sin(2*pi*(y+0.5)/{n}), 0.01*sin(2*pi*(x+0.5)/{m})" + (", 0.01*sin(2*pi*(y+0.5)/{n})" if dim == 3 else "")
    runs = []
    for f in (1, 2):
        size = tuple(f * n for n in shape)
        at = (lambda v: v) if f == 1 else (lambda v: 2 * v + 0.5)   # a root coordinate in cells of this grid
        units = {"units": lb.Units(length=(0.3 / f, 1.0), velocity=(2.0, 0.1), density=(4.0, 1.0))} if case == "si" else {}
        sim = lb.Simulation(shape=size, lattice="D2Q9" if dim == 2 else "D3Q19", collision=lb.TRT(viscosity=f / 64), storage="f32", devices=device, **units)
        if case == "wale":
            sim.add(lb.Subgrid("wale"))
        if case.startswith("mesh"):
            lo, hi = ((10.25, 4.25, -1.0), (20.25, 9.25, 1.0)) if dim == 2 else ((5.25, 5.25, 5.25), (10.25, 12.25, 9.25))
            body = lb.Mesh(box_stl(tmp_path / f"box{f}.stl", *([at(v) if a < dim else v for a, v in enumerate(c)] for c in (lo, hi))))
        elif case == "wale":
            body = lb.Sphere(tuple(at(v) for v in (7.3, 8.1, 7.6)), 3.2 * f)
        else:
            m = 0.3 / f
            body = lb.Cylinder((at(12.3) * m, at(7.6) * m, 0.0), 3.1 * 0.3, axis="z")
        sim.geometry.add(body, kind="wall", **({"si": True} if case == "si" else {}))
        sim.init("u", u.format(n=size[1], m=size[0]))
        if f == 1:
            sim.amr(levels=1, block=4, buffer=2, u_ref=UREF, refine=TINY, every=0)
        runs.append(sim)
    tiles, fine = runs
    for steps in (0, 1, 12):
        if steps:
            tiles.run(steps)
            fine.run(2 * steps)
        assert tiles.amr_info()["levels"][0]["tiles"] == int(np.prod(shape)) // 4 ** dim
        types = np.asarray(fine.field("celltype")).reshape(tuple(2 * n for n in shape))
        inside = {"mesh": (30, 14), "mesh 3D": (16, 18, 15), "wale": (15, 16, 15), "si": (25, 15)}[case]
        fluid = types != types[inside]
        assert 20 < (~fluid).sum() < fluid.size / 2
        for name in ("rho", "u"):
            a, b = (np.asarray(v).reshape(types.shape + (-1,))[fluid] for v in (tiles.amr_composite(name), fine.field(name)))
            assert np.array_equal(a, b), (steps, name, np.abs(a - b).max())
    assert np.abs(b).max() > 0.01

def test_a_thin_plate_at_a_periodic_face(lb, device):
    """The plate is the root column x = 0, seen by the last blocks through their ghost cells too."""
    sim = make(lb, device, levels=1, every=0, shapes=[lb.Box((-0.1, 8.9, -1), (0.1, 14.1, 1))])
    sim.finalize()
    everything = {(i, j) for i in range(8) for j in range(6)}
    sim.amr_regrid(tiles={1: sorted(everything)})
    assert everything - {t[:2] for t in tiles_of(sim, 1, 2)} == {(0, 2), (0, 3), (7, 2), (7, 3)}

def test_rest_beside_a_cylinder_stays_at_rest(lb, device):
    sim = with_cylinder(lb, device, rest=True, every=0)
    sim.finalize()
    rng, on = np.random.default_rng(3), 0
    for _ in range(12):
        sim.amr_regrid(tiles={1: [(i, j) for i in range(8) for j in range(6) if rng.random() < 0.6], 2: [(i, j) for i in range(16) for j in range(12) if rng.random() < 0.1]})
        on += len(sim.amr_tiles(2))
        sim.run(3)
        rho, u = np.asarray(sim.amr_composite("rho")), np.asarray(sim.amr_composite("u"))
        assert np.abs(u).max() < 1e-6 and np.abs(rho - 1).max() < 1e-6, (np.abs(u).max(), np.abs(rho - 1).max())
    assert on > 50 and sim.amr_info()["removed"] > 50

def test_a_wall_tile_switched_on_later_has_the_same_cell_types(lb, device):
    start = with_cylinder(lb, device, refine=TINY, every=0)
    later = with_cylinder(lb, device, refine=TINY, every=0)
    later.finalize()
    later.amr_regrid(tiles={})
    assert len(later.amr_tiles(1)) == 0
    later.run(2)
    later.amr_regrid(tiles={l: [tuple(t) for t in start.amr_tiles(l)] for l in (1, 2)})
    for l in (1, 2):
        (ta, a), (tb, b) = (s.amr_field("celltype", l) for s in (start, later))
        assert len(ta) > 0 and np.array_equal(ta, tb) and np.array_equal(a, b) and len(np.unique(a)) >= 3   # fluid, wall, fluid beside a wall
        x = (ta[:, :1] * 4 / 2 ** (l - 1) - 0.5 + (np.arange(8) + 0.5) / 2 ** l)[:, :, None]
        y = (ta[:, 1:] * 4 / 2 ** (l - 1) - 0.5 + (np.arange(8) + 0.5) / 2 ** l)[:, None, :]
        solid = ((x - 12.3) ** 2 + (y - 11.6) ** 2 <= 3.3 ** 2) | (y < 0.5) | (y > 22.5)
        fluid = a[solid[..., None] == 0]
        assert not np.isin(a[solid[..., None]], fluid).any()

def test_the_result_does_not_depend_on_the_free_slots(lb, device):
    """The capacity changes what lies beyond the last tile in use."""
    runs = []
    for spare in (0, 1, 40):
        sim = with_cylinder(lb, device, every=0, fill=False)   # with filling every block is in use and no slot is free
        sim.finalize()
        n = [len(sim.amr_tiles(l)) for l in (1, 2)]
        sim = with_cylinder(lb, device, every=0, fill=False, max_tiles=[min(k + spare, m) for k, m in zip(n, (48, 192))])
        sim.run(25)
        runs.append(fields(sim))
    assert runs[0] == runs[1] == runs[2] and 0 < n[0] < 48 and 0 < n[1] < 192

def test_a_gap_that_the_root_does_not_resolve(lb, device):
    """Two cells of level 1 of fluid in a block of wall. Inside one tile they are no ghost cells; across the edge of two blocks both blocks are refused."""
    for lo, hi, refused in ((9.2, 9.8, set()), (11.2, 11.8, {(2, 2), (3, 2)})):
        sim = lb.Simulation(shape=(32, 24), lattice="D2Q9", collision=lb.TRT(viscosity=1 / 64), storage="f32", devices=device)
        for x0, x1, y0, y1 in ((5.6, 17.4, 5.6, 9.7), (5.6, 17.4, 9.8, 14.4), (5.6, lo, 9.6, 9.9), (hi, 17.4, 9.6, 9.9)):
            sim.geometry.add(lb.Box((x0, y0, -1), (x1, y1, 1)), kind="wall")
        sim.amr(levels=1, block=4, buffer=2, every=0, max_tiles=10**6)
        sim.finalize()
        everything = {(i, j) for i in range(8) for j in range(6)}
        sim.amr_regrid(tiles={1: sorted(everything)})
        assert everything - {t[:2] for t in tiles_of(sim, 1, 2)} == refused

@pytest.mark.parametrize("all_tiles", [False, True])
def test_every_reader_after_calls_of_one_step(lb, device, all_tiles):
    """run() leaves the cells below the tiles old, and the first reader after it renews them. Every reader gives as the first one what it gives after field(), and the calls give the bits of one long run.
    all_tiles: ten calls of 20 steps with every block in use."""
    def statistics(sim):
        sim.spanwise_stats_reset()
        sim.spanwise_stats_accum()
        return list(sim.spanwise_stats_read().values())

    readers = {
        "field": lambda s: s.field("u"),
        "field_slice": lambda s: s.field_slice("u", 0),
        "probe_lines_z": lambda s: s.probe_lines_z("u", [(x, y) for x in range(32) for y in range(24)]),
        "statistics": statistics,
        "amr_field": lambda s: s.amr_field("u", 1)[1],
        "amr_field of the finest level": lambda s: s.amr_field("u", 2)[1],
        "amr_composite": lambda s: s.amr_composite("u", 1),
    }

    def raw(value):
        return [np.asarray(v).tobytes() for v in (value if isinstance(value, list) else [value])]

    sim, twin = (make(lb, device, every=0, fill=False) for _ in range(2))
    calls = [20] * 10 if all_tiles else [1] * 3
    if all_tiles:
        for s in (sim, twin):
            s.amr_regrid(tiles={l: [(i, j) for j in range(6 * l) for i in range(8 * l)] for l in (1, 2)})
    for name, read in readers.items():
        for n in calls:
            sim.run(n)
        twin.run(sum(calls))
        got = raw(read(sim))   # before any other reader
        reference = raw(sim.field("u"))
        assert reference == raw(twin.field("u")), name
        assert np.isfinite(np.asarray(sim.field("u"))).all() and got == raw(read(sim)), name
        if name == "field":
            assert got == reference, name
    if all_tiles:
        assert len(sim.amr_tiles(1)) == 48 and len(sim.amr_tiles(2)) == 192
        return
    whole, parts = (with_cylinder(lb, device, levels=1, every=0) for _ in range(2))
    for sim in (whole, parts):
        sim.amr_regrid(tiles={1: [(5, 1), (6, 1), (5, 2), (6, 2)]})
    whole.run(7)
    for n in (1, 1, 2, 3):
        parts.run(n)
    assert raw(whole.field("u")) == raw(parts.field("u"))
    for sim, read_first in ((whole, True), (parts, False)):   # the relaxation time is an input of the restriction that is due
        sim.run(1)
        if read_first:
            sim.field("u")
        sim.set_parameter("omega", 1.2)
    assert raw(whole.field("u")) == raw(parts.field("u"))

@pytest.mark.parametrize("buffer,n", [(1, 1), (2, 1), (3, 0), (4, 0)])
def test_small_buffer_warns(lb, device, buffer, n):
    """Once, at finalisation: an edge of the refined region closer than 3 cells to a thin layer disturbs it."""
    sim = lb.Simulation(shape=(32, 32), lattice="D2Q9", collision=lb.TRT(viscosity=0.05), devices=device)
    sim.amr(levels=1, block=8, buffer=buffer, every=0)
    sim.finalize()
    sim.run(2)
    sim.amr_regrid()
    assert len([w for w in sim.warnings() if "buffer" in w and "below 3" in w]) == n, sim.warnings()
