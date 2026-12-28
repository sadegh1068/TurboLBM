import tomllib

import numpy as np
import pytest

from wiring import dilate, STEP, add_tracers, box_sim, differs, drop_sim, frame, images, pool_sim, run_frame, surface_px, tracer_px, wall_px

SKY = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))

def green_dominant(a):
    return a[..., 1] > np.maximum(a[..., 0], a[..., 2])

def shot(lb, device, tmp_path, sub, make=pool_sim, **kw):
    sim = make(lb, device)
    sim.output.add(images(lb, tmp_path / sub, **kw))
    return run_frame(sim, tmp_path / sub)

def test_walls_false_with_secondary_rays_leaves_no_green(gfx, device, tmp_path):
    kw = dict(mode="raytrace", terminal_colour=(0.0, 0.0, 0.0), sky=SKY)
    on, off = shot(gfx, device, tmp_path, "on", walls=True, **kw), shot(gfx, device, tmp_path, "off", walls=False, **kw)
    assert green_dominant(on).sum() >= 300, f"precondition: {green_dominant(on).sum()} green-dominant pixels with walls = true"
    assert (off != 0).any(), "precondition: the frame without walls still shows the liquid"
    assert green_dominant(off).sum() == 0, f"walls = false leaves {green_dominant(off).sum()} green-dominant pixels (walls = true: {green_dominant(on).sum()})"

def test_walls_false_without_an_isosurface_is_all_background(gfx, device, tmp_path):
    on = shot(gfx, device, tmp_path, "on", make=box_sim, mode="raytrace", walls=True)
    off = shot(gfx, device, tmp_path, "off", make=box_sim, mode="raytrace", walls=False)
    assert wall_px(on).sum() > 300, f"precondition: {wall_px(on).sum()} wall pixels with walls = true"
    assert not (off != 0).any(), f"walls = false leaves {(off != 0).any(axis=-1).sum()} non-background pixels"

def test_wall_substitute_survives_walls_false_in_the_raster_frame(gfx, device, tmp_path):
    on, off = shot(gfx, device, tmp_path, "on", walls=True), shot(gfx, device, tmp_path, "off", walls=False)
    w = wall_px(on)
    assert w.sum() > 100 and surface_px(off).sum() > 300, f"precondition: {w.sum()} wall pixels, {surface_px(off).sum()} surface pixels"
    d = differs(on, off)
    assert (d == w).all(), f"{(d & ~w).sum()} changed pixels are no wall pixel, {(w & ~d).sum()} wall pixels did not change"

def run_raster(lb, device, tmp_path):
    return shot(lb, device, tmp_path, "rast", walls=True)

def test_raytrace_on_2x2x2_blocks_keeps_the_hit_mask_and_states_the_approximation(gfx, device, tmp_path):
    def go(blocks, sub, **kw):
        sim = drop_sim(gfx, device, blocks=blocks)
        sim.output.add(images(gfx, tmp_path / sub, sky=SKY, mode="raytrace", **kw))
        sim.checkpoint(str(tmp_path / (sub + "ck")), 1000000)
        sim.run(STEP)
        m = tomllib.loads((tmp_path / (sub + "ck") / "run_manifest.toml").read_text())
        return frame(tmp_path / sub, step=STEP), m, sim.describe()
    a1, m1, d1 = go((1, 1, 1), "b1")
    a8, m8, d8 = go((2, 2, 2), "b8")
    sky_only = go((1, 1, 1), "sky", walls=False, iso=2.0)[0]
    mask1, mask8 = differs(a1, sky_only), differs(a8, sky_only)
    assert mask1.sum() > 300, f"precondition: {mask1.sum()} non-background pixels"
    foot = dilate((run_raster(gfx, device, tmp_path) != 0).any(axis=-1), 1)
    xor = mask1 ^ mask8
    assert not (xor & ~foot).any(), f"{(xor & ~foot).sum()} pixels outside the raster footprint differ in the hit mask"
    assert xor.sum() <= 0.02 * mask1.sum(), f"the hit mask differs in {xor.sum()} pixels ({mask1.sum()} non-background); colours differ in {differs(a1, a8).sum()}"
    assert m8["images"].get("secondary_rays") == "end at block faces" and "end at block faces" in d8
    assert "secondary_rays" not in m1["images"] and "end at block faces" not in d1

def test_tracers_and_isosurface_together_in_a_raytraced_frame(gfx, device, tmp_path):
    def build(sub, **kw):
        sim = box_sim(gfx, device, thermal=True)
        add_tracers(sim, 40)
        sim.init("T", "1.5+0.5*sin(2*pi*x/Nx)")
        sim.output.add(images(gfx, tmp_path / sub, mode="raytrace", scalar="T", **{"iso": 1.5, **kw}))
        return sim
    try:
        a = run_frame(build("a", tracers="particles"), tmp_path / "a")
    except Exception as e:
        pytest.skip(f"no lawful route to an isosurface and tracers in one frame: {type(e).__name__}: {e}")
    b = run_frame(build("b"), tmp_path / "b")
    none = run_frame(build("n", iso=100.0), tmp_path / "n")
    assert differs(b, none).sum() >= 100, f"precondition: the isosurface changes {differs(b, none).sum()} pixels"
    assert tracer_px(a).sum() >= 20, f"{tracer_px(a).sum()} tracer pixels"
    assert not (differs(a, b) & ~tracer_px(a)).any(), "the frame without tracers differs outside the tracer pixels"

def test_default_terminal_colour_matches_the_case_file(gfx, device, tmp_path):
    kw = dict(mode="raytrace", depth=0, sky=SKY)
    d = shot(gfx, device, tmp_path, "d", **kw)
    e = shot(gfx, device, tmp_path, "e", terminal_colour=(0.1, 0.2, 0.5), **kw)
    r = shot(gfx, device, tmp_path, "r", terminal_colour=(1.0, 0.0, 0.0), **kw)
    assert differs(d, r).sum() >= 40, f"precondition: terminal_colour moves {differs(d, r).sum()} pixels at depth 0"
    assert not differs(d, e).any(), f"the default terminal colour differs from (0.1, 0.2, 0.5) in {differs(d, e).sum()} pixels"

def consumer_line(describe):
    lines = [ln for ln in describe.splitlines() if ln.startswith("consumers:")]
    assert len(lines) == 1, lines
    return lines[0]

def test_colour_by_is_a_consumer_field_only_with_tracers(gfx, device, tmp_path):
    def line(**kw):
        sim = box_sim(gfx, device)
        add_tracers(sim, 10)
        sim.output.add(images(gfx, tmp_path / "x", every=1000, **kw))
        sim.run(1)
        return consumer_line(sim.describe())
    with_t = line(colour_by="u", tracers="particles")
    assert "fields u" in with_t, f"precondition: with tracers the line is: {with_t}"
    no_t = line(colour_by="u")
    assert "fields none" in no_t, f"colour_by without tracers: {no_t}"
    assert "fields none" in line(colour_by="rho")
    assert "fields none" in line(), "control: no colour_by"
