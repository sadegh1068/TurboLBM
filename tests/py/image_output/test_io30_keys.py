import inspect
import math

import pytest

from gfx_helpers import cams, check_refusal, declare_and_run, drop, images, plain, refused

IO30_IMAGES = ["path", "every", "cameras", "name", "size", "mode", "scalar", "iso", "walls", "tracers", "colour_by", "range", "depth", "refractive_index", "surface_colour", "wall_colour", "tracer_colour",
               "terminal_colour", "sky", "format"]
IO30_DEFAULTS = {"name": "frame", "size": (640, 480), "mode": "raster", "scalar": None, "iso": 0.5, "walls": True, "tracers": None, "colour_by": None, "range": (0.0, 1.0), "depth": 1, "refractive_index": 1.333,
                 "surface_colour": (0.3, 0.5, 0.9), "wall_colour": (0.6, 0.6, 0.6), "tracer_colour": (1.0, 1.0, 1.0), "terminal_colour": (0.1, 0.2, 0.5), "sky": ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), "format": "png"}

def as_tuple(v):
    return tuple(as_tuple(x) for x in v) if isinstance(v, (list, tuple)) else v

def test_images_signature_matches_the_case_file(gfx):
    p = inspect.signature(gfx.Images).parameters
    names = list(p)
    assert names[:len(IO30_IMAGES)] == IO30_IMAGES, f"IO-30 names and order: {names}"
    rest = names[len(IO30_IMAGES):]
    assert set(rest) <= {"outline", "slices", "q_criterion", "smooth_bodies"} | {n for n in rest if p[n].kind is inspect.Parameter.VAR_KEYWORD}, f"keywords beyond IO-30 and the reserved ones of R-12: {rest}"
    for k, v in IO30_DEFAULTS.items():
        assert as_tuple(p[k].default) == v, f"default of {k}: {p[k].default!r}, IO-30 says {v!r}"
    for k in ("path", "every", "cameras"):
        assert p[k].default is inspect.Parameter.empty, f"{k} has a default"

def test_camera_signature_matches_the_case_file(gfx):
    p = inspect.signature(gfx.Camera).parameters
    assert list(p) == ["name", "position", "look_at", "up", "fov", "near"]
    assert (as_tuple(p["up"].default), p["fov"].default, p["near"].default) == ((0, 0, 1), 60.0, 0.5)
    for k in ("name", "position", "look_at"):
        assert p[k].default is inspect.Parameter.empty

def test_names_equal_the_case_file_keys(gfx):
    from turbolbm import _turbolbm as ext
    keys = set(ext._schema_keys())
    for k in IO30_IMAGES:
        assert f"output.{k}" in keys, f"case-file key output.{k} is missing"
    for k in ("name", "position", "look_at", "up", "fov", "near"):
        assert f"output.cameras.{k}" in keys, f"case-file key output.cameras.{k} is missing"

VALID = [dict(name="snap"), dict(size=(32, 24)), dict(size=(1, 1)), dict(mode="raytrace"), dict(scalar="fill_level"), dict(iso=0.25), dict(walls=False), dict(range=(0.0, 2.0)), dict(depth=0), dict(depth=4),
         dict(refractive_index=1.2), dict(surface_colour=(0.1, 0.2, 0.3)), dict(wall_colour=(0.4, 0.5, 0.6)), dict(tracer_colour=(0.7, 0.8, 0.9)), dict(terminal_colour=(0.0, 0.1, 0.2)),
         dict(sky=((0.2, 0.2, 0.2), (0.9, 0.9, 1.0))), dict(format="qoi"), dict(format="png"), dict(colour_by="u"), dict(colour_by="rho"), dict(every=1000), dict(outline=None), dict(slices=None)]

@pytest.mark.parametrize("kw", VALID, ids=str)
def test_images_key_accepted(gfx, device, tmp_path, kw):
    sim = drop(gfx, device)
    declare_and_run(gfx, sim, images(gfx, tmp_path / "img", **kw))
    assert sim.time == 1

@pytest.mark.parametrize("cam", [dict(up=(0.0, 1.0, 0.0)), dict(fov=90.0), dict(fov=1.0), dict(near=2.0), dict(near=0.01), dict(up=(1.0, 0.0, 0.0), fov=30.0, near=1.0)], ids=str)
def test_camera_key_accepted(gfx, device, tmp_path, cam):
    sim = drop(gfx, device)
    c = gfx.Camera("one", (40.0, -30.0, 25.0), (8.0, 6.0, 6.0), **cam)
    declare_and_run(gfx, sim, gfx.Images(str(tmp_path / "img"), 1000, [c], size=(64, 48)))
    assert "one" in sim.describe()

def test_colour_by_T_and_tracers_accepted_where_the_model_has_them(gfx, device, tmp_path):
    sim = plain(gfx, device)
    declare_and_run(gfx, sim, images(gfx, tmp_path / "img", colour_by="T", tracers="particles"))
    assert sim.time == 1

@pytest.mark.parametrize("make", [lambda lb: lb.Images("p", 1, cams(lb), bogus=1), lambda lb: lb.Images("p", 1, cams(lb), sizes=(1, 1)), lambda lb: lb.Images("p", 1, cams(lb), fields=["rho"]),
                                  lambda lb: lb.Camera("c", (1, 2, 3), (4, 5, 6), near_distance=1.0), lambda lb: lb.Camera("c", (1, 2, 3), (4, 5, 6), fovy=30.0)], ids=str)
def test_unknown_keyword_is_a_type_error(gfx, make):
    with pytest.raises(TypeError):
        make(gfx)

BAD = [
    ("depth 5", dict(depth=5), dict(depth=4), ["depth", "GFX-5"], (), False),
    ("depth 100", dict(depth=100), dict(depth=4), ["GFX-5"], (), False),
    ("depth -1", dict(depth=-1), dict(depth=0), ["depth"], (), False),
    ("depth 1.5", dict(depth=1.5), dict(depth=1), ["depth"], (), False),
    ("every 0", dict(every=0), dict(every=1), ["every"], (), False),
    ("every -3", dict(every=-3), dict(every=3), ["every"], (), False),
    ("every 2.5", dict(every=2.5), dict(every=2), ["every"], (), False),
    ("size (0, 48)", dict(size=(0, 48), name="shots"), dict(size=(1, 48), name="shots"), ["size", "shots"], (), False),
    ("size (64, 0)", dict(size=(64, 0), name="shots"), dict(size=(64, 1), name="shots"), ["size", "shots"], (), False),
    ("size (-1, 48)", dict(size=(-1, 48)), dict(size=(1, 48)), ["size"], (), False),
    ("size with three numbers", dict(size=(64, 48, 1)), dict(size=(64, 48)), ["size"], (), False),
    ("mode unknown", dict(mode="bogus"), dict(mode="raytrace"), ["mode"], (), False),
    ("format unknown", dict(format="jpg"), dict(format="qoi"), ["format"], (), False),
    ("iso nan", dict(iso=math.nan), dict(iso=0.3), ["iso"], (), False),
    ("iso inf", dict(iso=math.inf), dict(iso=0.3), ["iso"], (), False),
    ("range with one number", dict(range=(0.0,)), dict(range=(0.0, 1.0)), ["range"], (), False),
    ("surface_colour above 1", dict(surface_colour=(1.5, 0.0, 0.0)), dict(surface_colour=(1.0, 0.0, 0.0)), ["surface_colour"], (), False),
    ("wall_colour below 0", dict(wall_colour=(0.0, -0.1, 0.0)), dict(wall_colour=(0.0, 0.0, 0.0)), ["wall_colour"], (), False),
    ("tracer_colour with two numbers", dict(tracer_colour=(0.1, 0.2)), dict(tracer_colour=(0.1, 0.2, 0.3)), ["tracer_colour"], (), False),
    ("terminal_colour above 1", dict(terminal_colour=(0.0, 0.0, 1.5)), dict(terminal_colour=(0.0, 0.0, 1.0)), ["terminal_colour"], (), False),
    ("sky with one colour", dict(sky=((0.0, 0.0, 0.0),)), dict(sky=((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))), ["sky"], (), False),
    ("sky above 1", dict(sky=((0.0, 0.0, 0.0), (2.0, 0.0, 0.0))), dict(sky=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))), ["sky"], (), False),
    ("colour_by unknown", dict(colour_by="nonsense"), dict(colour_by="u"), ["colour_by"], (), False),
    ("colour_by a field the model lacks (T)", dict(colour_by="T"), dict(colour_by="rho"), ["colour_by"], ("T",), False),
    ("scalar a derived field (rho)", dict(scalar="rho"), dict(scalar="fill_level"), ["scalar", "derived"], (), True),
    ("scalar a derived vector field (u)", dict(scalar="u"), dict(scalar="fill_level"), ["scalar"], (), True),
    ("scalar without a read halo (mass)", dict(scalar="mass"), dict(scalar="excess_mass"), ["scalar"], ("halo",), False),
    ("scalar the model lacks", dict(scalar="no_such_field"), dict(scalar="fill_level"), ["scalar", "no_such_field"], (), False),
    ("tracers naming no set", dict(tracers="ghost"), dict(tracers=None), ["tracers", "ghost"], (), False),
]

@pytest.mark.parametrize("what, bad, good, all_of, any_of, sec7", BAD, ids=[b[0] for b in BAD])
def test_invalid_value_is_refused_naming_the_key_and_its_control_passes(gfx, device, tmp_path, what, bad, good, all_of, any_of, sec7):
    def go(kw, sub):
        sim = drop(gfx, device)
        declare_and_run(gfx, sim, images(gfx, tmp_path / sub, **kw))
    check_refusal(gfx, lambda: go(bad, "bad"), all_of, any_of, sec7, what)
    assert refused(gfx, lambda: go(good, "good")) is None, f"{what}: the control (nearest accepted declaration) is refused"

CAMERA_BAD = [
    ("up parallel to the view direction", dict(up=(-32.0, 36.0, -19.0)), dict(up=(0.0, 0.0, 1.0)), ("parallel", "up")),
    ("up antiparallel to the view direction", dict(up=(32.0, -36.0, 19.0)), dict(up=(0.0, 0.0, 1.0)), ("parallel", "up")),
    ("fov 0", dict(fov=0.0), dict(fov=30.0), ("fov",)),
    ("fov 180", dict(fov=180.0), dict(fov=120.0), ("fov",)),
    ("fov negative", dict(fov=-10.0), dict(fov=10.0), ("fov",)),
    ("near 0", dict(near=0.0), dict(near=0.1), ("near",)),
    ("near negative", dict(near=-1.0), dict(near=0.1), ("near",)),
]

@pytest.mark.parametrize("what, bad, good, words", CAMERA_BAD, ids=[b[0] for b in CAMERA_BAD])
def test_camera_refusal_names_the_camera_and_the_condition(gfx, device, tmp_path, what, bad, good, words):
    def go(kw, sub):
        sim = drop(gfx, device)
        c = gfx.Camera("rear", (40.0, -30.0, 25.0), (8.0, 6.0, 6.0), **kw)
        declare_and_run(gfx, sim, gfx.Images(str(tmp_path / sub), 1000, [c], size=(64, 48)))
    check_refusal(gfx, lambda: go(bad, "bad"), ["rear"], words, False, what)
    assert refused(gfx, lambda: go(good, "good")) is None, f"{what}: the control is refused"

def test_camera_look_at_equal_to_position_is_refused(gfx, device, tmp_path):
    def go(look, sub, up=(0.0, 1.0, 0.0)):
        sim = drop(gfx, device)
        c = gfx.Camera("rear", (8.0, 6.0, 40.0), look, up=up)
        declare_and_run(gfx, sim, gfx.Images(str(tmp_path / sub), 1000, [c], size=(64, 48)))
    check_refusal(gfx, lambda: go((8.0, 6.0, 40.0), "bad"), ["rear"], ("look_at", "position"), False, "look_at == position")
    assert refused(gfx, lambda: go((8.0, 6.0, 6.0), "good")) is None
    check_refusal(gfx, lambda: go((8.0, 6.0, 6.0), "parallel", up=(0.0, 0.0, 1.0)), ["rear"], ("parallel", "up"), False, "up parallel to the view direction (default up, camera above the box)")

def test_duplicate_camera_names_are_refused(gfx, device, tmp_path):
    def go(second, sub):
        sim = drop(gfx, device)
        a = gfx.Camera("front", (40.0, -30.0, 25.0), (8.0, 6.0, 6.0))
        b = gfx.Camera(second, (8.0, 6.0, 40.0), (8.0, 6.0, 6.0), up=(0.0, 1.0, 0.0))
        declare_and_run(gfx, sim, gfx.Images(str(tmp_path / sub), 1000, [a, b], size=(64, 48)))
    check_refusal(gfx, lambda: go("front", "bad"), ["front"], ("unique", "duplicate", "twice", "more than once"), False, "two cameras named front")
    assert refused(gfx, lambda: go("top", "good")) is None

def test_camera_names_are_unique_per_output_not_across_outputs(gfx, device, tmp_path):
    sim = drop(gfx, device)
    sim.output.add(images(gfx, tmp_path / "a", name="a"))
    sim.output.add(images(gfx, tmp_path / "b", name="b"))
    sim.run(1)

def test_declaration_after_finalisation_is_refused(gfx, device, tmp_path):
    sim = drop(gfx, device)
    sim.run(1)
    msg = refused(gfx, lambda: sim.output.add(images(gfx, tmp_path / "late")))
    assert msg is not None and "IO-1" in msg, msg
