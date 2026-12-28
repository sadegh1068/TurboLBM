import numpy as np

from wiring import STEP, box_sim, drop_sim, frame, images, sphere_mask, surface_px, tracer_px, wall_px, dilate, differs, run_frame, SIZE

def surface_frame(lb, device, tmp_path, sub, **kw):
    sim = drop_sim(lb, device)
    sim.output.add(images(lb, tmp_path / sub, **kw))
    return run_frame(sim, tmp_path / sub)

def test_iso_draws_the_fill_level_surface_where_the_sphere_is_seen(gfx, device, tmp_path):
    ref = sphere_mask()
    assert ref.sum() > 150, f"the reference geometry: the camera sees the drop in only {ref.sum()} pixels"
    a = surface_frame(gfx, device, tmp_path, "default")
    s = surface_px(a)
    assert wall_px(a).sum() > 300, "precondition: the wall faces are in the frame"
    assert 0.5 * ref.sum() <= s.sum() <= 2.0 * ref.sum(), f"surface pixels {s.sum()} against {ref.sum()} pixels of the reference sphere"
    assert (s & ~dilate(ref, 2)).sum() <= 0.1 * s.sum(), "more than 10 % of the surface pixels lie farther than 2 pixels from the reference sphere"
    assert not (s & wall_px(a)).any()

def test_iso_above_the_fill_level_has_no_surface_control(gfx, device, tmp_path):
    ref = sphere_mask()
    on = surface_frame(gfx, device, tmp_path, "on", iso=0.5)
    off = surface_frame(gfx, device, tmp_path, "off", iso=2.0)
    assert surface_px(on).sum() >= 0.5 * ref.sum(), f"precondition: iso = 0.5 draws {surface_px(on).sum()} surface pixels, the reference sphere has {ref.sum()}"
    assert surface_px(off).sum() == 0, f"iso = 2.0 still draws {surface_px(off).sum()} surface pixels"
    assert wall_px(off).sum() > 300, "control: the frame without the surface still has its walls"
    assert not (differs(on, off) & ~surface_px(on)).any()

def test_iso_value_moves_the_surface(gfx, device, tmp_path):
    lo = surface_frame(gfx, device, tmp_path, "lo", iso=0.2)
    hi = surface_frame(gfx, device, tmp_path, "hi", iso=0.8)
    assert surface_px(lo).sum() > 100 and surface_px(hi).sum() > 100, f"precondition: surface pixels {surface_px(lo).sum()} (iso 0.2) and {surface_px(hi).sum()} (iso 0.8)"
    assert differs(lo, hi).sum() > 0, "iso 0.2 and iso 0.8 give the same frame"
    assert surface_px(hi).sum() <= surface_px(lo).sum()

def test_no_fill_level_no_isosurface_control(gfx, device, tmp_path):
    sim = box_sim(gfx, device)
    sim.output.add(images(gfx, tmp_path / "box"))
    a = run_frame(sim, tmp_path / "box")
    assert surface_px(a).sum() == 0 and tracer_px(a).sum() == 0
    assert wall_px(a).sum() > 300

def test_surface_colour_changes_exactly_the_surface_pixels(gfx, device, tmp_path):
    ref = sphere_mask()
    a = surface_frame(gfx, device, tmp_path, "red", surface_colour=(1.0, 0.0, 0.0))
    b = surface_frame(gfx, device, tmp_path, "blue", surface_colour=(0.0, 0.0, 1.0))
    s = surface_px(a)
    assert s.sum() >= 0.5 * ref.sum(), f"precondition: {s.sum()} red surface pixels, the reference sphere has {ref.sum()}"
    d = differs(a, b)
    assert not (d & ~s).any(), f"{(d & ~s).sum()} pixels outside the surface pixels of the first frame changed"
    assert d.sum() >= 0.9 * s.sum(), f"only {d.sum()} of {s.sum()} surface pixels changed"
    assert tracer_px(b)[s].mean() >= 0.9, "the surface pixels of the second frame are not in the blue family"
    c = surface_frame(gfx, device, tmp_path, "red2", surface_colour=(1.0, 0.0, 0.0))
    assert not differs(a, c).any()
