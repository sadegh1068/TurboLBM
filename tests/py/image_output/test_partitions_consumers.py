import tomllib

import numpy as np

from wiring import STEP, add_tracers, box_sim, drop_sim, frame, images, run_frame, surface_px, tracer_px

BLOCKS = (2, 2, 2)

def drop_files(lb, device, tmp_path, sub, blocks, **kw):
    sim = drop_sim(lb, device, blocks=blocks)
    sim.output.add(images(lb, tmp_path / sub, **kw))
    sim.run(STEP)
    return sim, tmp_path / sub

def box_files(lb, device, tmp_path, sub, blocks, **kw):
    sim = box_sim(lb, device, blocks=blocks)
    add_tracers(sim, 40)
    sim.init("u", "0.05, 0, 0")
    sim.output.add(images(lb, tmp_path / sub, tracers="particles", **kw))
    sim.run(STEP)
    return sim, tmp_path / sub

def fname(cam="front", step=STEP):
    return f"frame_{cam}_{step:010d}.png"

def test_raster_iso_files_are_byte_identical_on_one_and_on_2x2x2_blocks(gfx, device, tmp_path):
    s1, d1 = drop_files(gfx, device, tmp_path, "b1", (1, 1, 1))
    s8, d8 = drop_files(gfx, device, tmp_path, "b8", BLOCKS)
    for f in ("fill_level", "rho", "u"):
        assert np.array_equal(np.array(s1.fields[f].host()), np.array(s8.fields[f].host())), f"precondition: {f} differs between the partitions"
    assert surface_px(frame(d1, step=STEP)).sum() > 100, "precondition: the file of the run on 1 block shows no surface"
    assert surface_px(frame(d8, step=STEP)).sum() > 100, "precondition: the file of the run on 2 x 2 x 2 blocks shows no surface"
    assert (d1 / fname()).read_bytes() == (d8 / fname()).read_bytes()

def test_raster_tracer_files_are_byte_identical_on_one_and_on_2x2x2_blocks(gfx, device, tmp_path):
    s1, d1 = box_files(gfx, device, tmp_path, "b1", (1, 1, 1))
    s8, d8 = box_files(gfx, device, tmp_path, "b8", BLOCKS)
    assert np.array_equal(s1.particles("particles").positions(), s8.particles("particles").positions()), "precondition: the particles differ between the partitions"
    assert tracer_px(frame(d1, step=STEP)).sum() >= 20, "precondition: the file of the run on 1 block shows no tracers"
    assert tracer_px(frame(d8, step=STEP)).sum() >= 20, "precondition: the file of the run on 2 x 2 x 2 blocks shows no tracers"
    assert (d1 / fname()).read_bytes() == (d8 / fname()).read_bytes()

def test_secondary_rays_are_stated_on_more_blocks_only(gfx, device, tmp_path):
    def go(blocks, mode, sub):
        sim = drop_sim(gfx, device, blocks=blocks)
        sim.output.add(images(gfx, tmp_path / sub / "img", every=1000, mode=mode))
        sim.checkpoint(str(tmp_path / sub / "ck"), 1000000)
        sim.run(2)
        m = tomllib.loads((tmp_path / sub / "ck" / "run_manifest.toml").read_text())
        return sim.describe(), m
    d8, m8 = go(BLOCKS, "raytrace", "ray8")
    assert "end at block faces" in d8, "describe() of a raytraced output on 2 x 2 x 2 blocks does not state that secondary rays end at block faces"
    assert m8.get("images", {}).get("secondary_rays") == "end at block faces", m8.get("images")
    d1, m1 = go((1, 1, 1), "raytrace", "ray1")
    assert "end at block faces" not in d1 and "secondary_rays" not in m1.get("images", {}), (m1.get("images"), d1)
    dr, mr = go(BLOCKS, "raster", "rast8")
    assert "end at block faces" not in dr and "secondary_rays" not in mr.get("images", {}), mr.get("images")
    assert m1["images"]["png"] in ("zlib", "stored"), "control: the [images] table exists"

def image_halo_line(describe):
    lines = [ln for ln in describe.splitlines() if ln.startswith("image halo:")]
    assert len(lines) == 1, lines
    return lines[0]

def halo_fields(line):
    return set(line[len("image halo: "):].split(" at width")[0].split(", "))

def test_iso_requests_the_scalar_halo_and_tracers_only_the_cell_types(gfx, device, tmp_path):
    sim = drop_sim(gfx, device, blocks=BLOCKS)
    sim.output.add(images(gfx, tmp_path / "a", every=1000))
    sim.checkpoint(str(tmp_path / "cka"), 1000000)
    sim.run(1)
    line = image_halo_line(sim.describe())
    assert halo_fields(line) == {"fill_level", "celltype"} and "width 2" in line, line
    assert {b["halo"] for b in tomllib.loads((tmp_path / "cka" / "run_manifest.toml").read_text())["block"]} == {2}
    box = box_sim(gfx, device, blocks=BLOCKS)
    add_tracers(box, 10)
    box.output.add(images(gfx, tmp_path / "b", every=1000, tracers="particles", colour_by="T"))
    box.run(1)
    line = image_halo_line(box.describe())
    assert halo_fields(line) == {"celltype"} and "width 2" in line, line

def snapshot(sim, particles):
    out = {f: np.array(sim.fields[f].host()) for f in ("rho", "u")}
    if particles:
        h = sim.particles("particles")
        out.update(T=np.array(sim.fields["T"].host()), pos=h.positions(), ids=h.ids(), active=h.active())
        c = h.counters()
        out["counters"] = np.concatenate([np.atleast_1d(np.asarray(c[k] if isinstance(c, dict) else getattr(c, k), dtype=float)) for k in ("lost_count", "lost_force", "next_id")])
    else:
        out["fill_level"] = np.array(sim.fields["fill_level"].host())
    return out

def test_i7_the_image_outputs_change_no_field_and_no_particle(gfx, device, tmp_path):
    for kind in ("drop", "box"):
        snaps = []
        for with_images in (False, True):
            if kind == "drop":
                sim = drop_sim(gfx, device, blocks=BLOCKS)
            else:
                sim = box_sim(gfx, device, blocks=BLOCKS)
                add_tracers(sim, 40)
                sim.init("u", "0.05, 0, 0")
            sub = tmp_path / f"{kind}{int(with_images)}"
            if with_images:
                sim.output.add(images(gfx, sub, every=5, **({} if kind == "drop" else dict(tracers="particles", colour_by="u"))))
            sim.run(20)
            snaps.append(snapshot(sim, kind == "box"))
        for k in snaps[0]:
            assert np.array_equal(snaps[0][k], snaps[1][k]), f"{kind}: {k} differs with the image output on"
        files = sorted((tmp_path / f"{kind}1").glob("*.png"))
        assert [f.name for f in files] == [fname(step=s) for s in (5, 10, 15, 20)], [f.name for f in files]
        for f in files:
            a = frame(f)
            grey = (a[..., 0] == a[..., 1]) & (a[..., 1] == a[..., 2]) & (a[..., 0] > 0)
            n = surface_px(a).sum() if kind == "drop" else grey.sum()
            assert n > (100 if kind == "drop" else 20), f"{f.name}: the frame shows {n} pixels of the feature"
