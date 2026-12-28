import math

import numpy as np
import pytest

from wiring import add_tracers, box_sim, frame, images, project, run_frame, tracer_px, wall_px, SIZE, STEP

N = 40

def tracer_run(lb, device, tmp_path, sub, n=N, kind="tracer", walls=True, init=(), **kw):
    sim = box_sim(lb, device, walls=walls)
    add_tracers(sim, n, kind=kind)
    for name, expr in init:
        sim.init(name, expr)
    sim.output.add(images(lb, tmp_path / sub, **kw))
    a = run_frame(sim, tmp_path / sub)
    return sim, a

def in_view(sim):
    x, y, z, ok = project(sim.particles("particles").positions())
    return x[ok], y[ok]

def test_tracers_are_drawn_one_pixel_each(gfx, device, tmp_path):
    sim, a = tracer_run(gfx, device, tmp_path, "on", tracers="particles")
    x, y = in_view(sim)
    assert len(x) == N, f"precondition: {len(x)} of {N} particles are in view"
    t = tracer_px(a)
    assert wall_px(a).sum() > 300, "precondition: the walls are in the frame"
    assert math.ceil(len(x) / 2) <= t.sum() <= len(x), f"{t.sum()} tracer pixels for {len(x)} particles in view (at least {math.ceil(len(x) / 2)} expected, at most {len(x)})"
    py, px = np.nonzero(t)
    for r, c in zip(py, px):
        assert np.hypot(x - (c + 0.5), y - (r + 0.5)).min() <= 1.5, f"tracer pixel ({c}, {r}) is no particle"
    assert (a[t] == (0, 0, 255)).all(), "tracer pixels are not the tracer colour"

def test_no_tracers_key_no_tracer_pixels_control(gfx, device, tmp_path):
    sim, a = tracer_run(gfx, device, tmp_path, "off")
    assert tracer_px(a).sum() == 0
    assert wall_px(a).sum() > 300
    sim2, b = tracer_run(gfx, device, tmp_path, "on", tracers="particles")
    assert tracer_px(b).sum() >= N // 2, f"precondition: {tracer_px(b).sum()} tracer pixels with the key"
    assert not ((a != b).any(axis=-1) & ~tracer_px(b)).any()

def test_force_carrying_particles_are_drawn_too(gfx, device, tmp_path):
    sim, a = tracer_run(gfx, device, tmp_path, "force", kind="force", tracers="particles")
    x, y = in_view(sim)
    assert len(x) == N, f"precondition: {len(x)} of {N} force particles are in view"
    assert math.ceil(len(x) / 2) <= tracer_px(a).sum() <= len(x), f"{tracer_px(a).sum()} tracer pixels for {len(x)} force particles in view"

FIELDS = [
    ("u", (("u", "0.05, 0, 0"),), (0.0, 0.1)),
    ("u", (("u", "0.05, 0, 0"),), (0.0, 1.0)),
    ("rho", (("rho", "1.2"),), (1.0, 2.0)),
    ("T", (("T", "1.5"),), (1.0, 2.0)),
]

def field_value(sim, name):
    f = np.array(sim.fields[name].host(), dtype=float)
    v = np.linalg.norm(f, axis=-1) if name == "u" else f
    assert v.max() - v.min() < 1e-4, f"precondition: the {name} field is not uniform ({v.min()} to {v.max()})"
    return float(np.median(v))

@pytest.mark.parametrize("name, init, rng", FIELDS, ids=[f"{f[0]}-{f[2][0]}-{f[2][1]}" for f in FIELDS])
def test_colour_by_maps_the_field_through_the_range(gfx, device, tmp_path, name, init, rng):
    sim, a = tracer_run(gfx, device, tmp_path, "c", walls=False, init=init, tracers="particles", colour_by=name, range=rng)
    nonblack = (a != 0).any(axis=-1)
    assert nonblack.sum() >= N // 2, f"precondition: {nonblack.sum()} tracer pixels"
    s = field_value(sim, name)
    want = 255.0 * min(max((s - rng[0]) / (rng[1] - rng[0]), 0.0), 1.0)
    px = a[nonblack]
    assert (px[:, 0] == px[:, 1]).all() and (px[:, 1] == px[:, 2]).all(), "a mapped tracer is not grey"
    assert np.abs(px[:, 0] - want).max() <= 2, f"grey {np.unique(px[:, 0])} against the expected {want:.1f} for {name} = {s:.5f} in range {rng}"

def test_range_changes_the_mapped_colours_control_is_the_tracer_colour(gfx, device, tmp_path):
    kw = dict(walls=False, init=(("u", "0.05, 0, 0"),), tracers="particles", colour_by="u")
    _, a = tracer_run(gfx, device, tmp_path, "r1", range=(0.0, 0.1), **kw)
    _, b = tracer_run(gfx, device, tmp_path, "r2", range=(0.0, 1.0), **kw)
    _, c = tracer_run(gfx, device, tmp_path, "none", walls=False, init=(("u", "0.05, 0, 0"),), tracers="particles")
    assert (a != 0).any(axis=-1).sum() >= N // 2
    same_px = (a != 0).any(axis=-1) == (b != 0).any(axis=-1)
    assert same_px.all(), "the range moved the tracers"
    assert (a != b).any(), "range (0, 0.1) and (0, 1) give the same colours"
    assert a.max() > 2 * b.max(), f"brightest grey {a.max()} against {b.max()}: the smaller range must map |u| = 0.05 to a brighter grey"
    assert tracer_px(c).sum() >= N // 2 and (c[tracer_px(c)] == (0, 0, 255)).all(), "control: without colour_by the tracers have the tracer colour"
