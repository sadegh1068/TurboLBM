M6_4B_MERGED = True

import tomllib

import numpy as np
import pytest

from wiring import pool_sim, STEP, add_tracers, box_sim, camera, dilate, differs, drop_sim, frame, images, run_frame, sphere_mask, surface_px, tracer_px, wall_px

pytestmark = pytest.mark.skipif(not M6_4B_MERGED, reason="ray tracing is not available: the ray shading and the raytraced file output do not exist yet")

SKY = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))

def ray_frame(lb, device, tmp_path, sub, **kw):
    kw.setdefault("mode", "raytrace")
    kw.setdefault("sky", SKY)
    sim = drop_sim(lb, device)
    sim.output.add(images(lb, tmp_path / sub, **kw))
    return run_frame(sim, tmp_path / sub)

def test_raytrace_file_shows_the_surface(gfx, device, tmp_path):
    ref = sphere_mask()
    on = ray_frame(gfx, device, tmp_path, "on", depth=1)
    off = ray_frame(gfx, device, tmp_path, "off", depth=1, iso=2.0)
    d = differs(on, off)
    assert d.sum() >= 0.5 * ref.sum(), f"the surface changes {d.sum()} pixels, the reference sphere has {ref.sum()}"
    assert not (d & ~dilate(ref, 1)).any(), "pixels outside the reference sphere changed"

def pool_frame(lb, device, tmp_path, sub, **kw):
    kw.setdefault("mode", "raytrace")
    kw.setdefault("sky", SKY)
    sim = pool_sim(lb, device)
    sim.output.add(images(lb, tmp_path / sub, **kw))
    return run_frame(sim, tmp_path / sub)

def test_depth_matters_where_a_secondary_ray_meets_the_surface_again(gfx, device, tmp_path):
    d0, d1 = pool_frame(gfx, device, tmp_path, "p0", depth=0), pool_frame(gfx, device, tmp_path, "p1", depth=1)
    n_pool = differs(d0, d1).sum()
    assert n_pool >= 40, f"pool scene: depth 0 and 1 differ in {n_pool} pixels (second hits of secondary rays are expected in dozens of pixels)"
    assert not differs(d1, pool_frame(gfx, device, tmp_path, "p1b", depth=1)).any(), "control: the same depth twice gives the same frame"
    s0, s1 = ray_frame(gfx, device, tmp_path, "s0", depth=0), ray_frame(gfx, device, tmp_path, "s1", depth=1)
    n_single = differs(s0, s1).sum()
    assert n_single <= 5 and n_pool >= 8 * max(n_single, 1), f"single drop: depth 0 and 1 differ in {n_single} pixels, pool scene {n_pool}"

def test_terminal_colour_is_what_the_last_level_shows(gfx, device, tmp_path):
    a = pool_frame(gfx, device, tmp_path, "a", depth=0)
    b = pool_frame(gfx, device, tmp_path, "b", depth=0, terminal_colour=(1.0, 0.0, 0.0))
    second = differs(a, pool_frame(gfx, device, tmp_path, "d1", depth=1))
    t = differs(a, b)
    assert (t & second).sum() >= 0.5 * second.sum() and (t & second).sum() >= 40, f"terminal_colour changes {(t & second).sum()} of the {second.sum()} second-hit pixels"
    assert (t & ~second).sum() <= 20, f"terminal_colour changes {(t & ~second).sum()} pixels that are no second hit"
    sa, sb = ray_frame(gfx, device, tmp_path, "sa", depth=0), ray_frame(gfx, device, tmp_path, "sb", depth=0, terminal_colour=(1.0, 0.0, 0.0))
    assert differs(sa, sb).sum() <= 20, f"single drop: terminal_colour changes {differs(sa, sb).sum()} pixels"

def test_refractive_index_changes_the_surface_pixels(gfx, device, tmp_path):
    ref = sphere_mask()
    for depth in (0, 2):
        a = ray_frame(gfx, device, tmp_path, f"n1_{depth}", depth=depth, refractive_index=1.0)
        b = ray_frame(gfx, device, tmp_path, f"n133_{depth}", depth=depth, refractive_index=1.333)
        d = differs(a, b)
        assert d.sum() >= max(10, 0.1 * ref.sum()), f"depth {depth}: n = 1.0 and n = 1.333 differ in {d.sum()} pixels ({ref.sum()} pixels of the reference sphere)"
        assert not (d & ~dilate(ref, 1)).any(), f"depth {depth}: pixels outside the surface changed with the refractive index"
        assert not differs(b, ray_frame(gfx, device, tmp_path, f"n133b_{depth}", depth=depth, refractive_index=1.333)).any(), "control: the same index twice gives the same frame"

def test_tracers_are_visible_in_a_raytraced_frame(gfx, device, tmp_path):
    sim = box_sim(gfx, device)
    add_tracers(sim, 40)
    sim.output.add(images(gfx, tmp_path / "t", mode="raytrace", tracers="particles"))
    a = run_frame(sim, tmp_path / "t")
    assert wall_px(a).sum() > 300, "precondition: the walls are in the raytraced frame"
    assert tracer_px(a).sum() >= 20, f"{tracer_px(a).sum()} tracer pixels for 40 particles in view"
    sim2 = box_sim(gfx, device)
    add_tracers(sim2, 40)
    sim2.output.add(images(gfx, tmp_path / "n", mode="raytrace"))
    assert tracer_px(run_frame(sim2, tmp_path / "n")).sum() == 0

def test_walls_false_leaves_the_walls_out_of_a_raytraced_frame(gfx, device, tmp_path):
    def go(mode, walls, sub):
        sim = drop_sim(gfx, device)
        sim.output.add(images(gfx, tmp_path / sub, mode=mode, iso=2.0, walls=walls))
        return run_frame(sim, tmp_path / sub)
    on, off = go("raytrace", True, "on"), go("raytrace", False, "off")
    assert wall_px(on).sum() > 300, f"precondition: {wall_px(on).sum()} wall pixels with walls = true"
    assert wall_px(off).sum() == 0 and not (off != 0).any(), f"walls = false leaves {wall_px(off).sum()} wall pixels in the raytraced frame"
    assert wall_px(go("raster", True, "ron")).sum() > 300 and wall_px(go("raster", False, "roff")).sum() == 0

def test_frame_time_has_the_depth_of_a_raytraced_output(gfx, device, tmp_path):
    sim = drop_sim(gfx, device)
    sim.output.add(images(gfx, tmp_path / "img", mode="raytrace", depth=2))
    sim.checkpoint(str(tmp_path / "ck"), 1000000)
    sim.run(STEP)
    m = tomllib.loads((tmp_path / "ck" / "run_manifest.toml").read_text())
    entries = [e for e in m.get("frame_time", []) if e.get("mode") == "raytrace"]
    assert len(entries) == 1, m.get("frame_time")
    assert entries[0].get("depth") == 2, entries[0]
    sim2 = drop_sim(gfx, device)
    sim2.output.add(images(gfx, tmp_path / "img2"))
    sim2.checkpoint(str(tmp_path / "ck2"), 1000000)
    sim2.run(STEP)
    m2 = tomllib.loads((tmp_path / "ck2" / "run_manifest.toml").read_text())
    assert [e["mode"] for e in m2["frame_time"]] == ["raster"] and "depth" not in m2["frame_time"][0], m2["frame_time"]
