import math

import pytest

from gfx_helpers import cams, drop, images, refused

def at_declaration(lb, device, tmp_path, **kw):
    sim = drop(lb, device)
    sim.output.add(images(lb, tmp_path / "img", **kw))

def view_up(angle):
    d = (8.0 - 40.0, 6.0 + 30.0, 6.0 - 25.0)
    n = math.sqrt(sum(c * c for c in d))
    f = tuple(c / n for c in d)
    p = (f[1], -f[0], 0.0)
    pn = math.hypot(p[0], p[1])
    p = (p[0] / pn, p[1] / pn, 0.0)
    return tuple(f[k] * math.cos(angle) + p[k] * math.sin(angle) for k in range(3))

ROWS = [
    ("no camera", dict(cameras=[]), None, ["IO-30", "camera"]),
    ("refractive_index 0.9", dict(refractive_index=0.9), dict(refractive_index=1.0), ["IO-30", "refractive_index"]),
    ("refractive_index 0", dict(refractive_index=0.0), dict(refractive_index=1.333), ["IO-30", "refractive_index"]),
    ("range lo == hi", dict(range=(1.0, 1.0)), dict(range=(0.0, 1.0)), ["IO-30", "range"]),
    ("range lo > hi", dict(range=(2.0, 1.0)), dict(range=(0.0, 1.0)), ["IO-30", "range"]),
    ("name empty", dict(name=""), dict(name="shots"), ["IO-30", "name"]),
    ("name with a slash", dict(name="a/b"), dict(name="shots"), ["IO-30", "name"]),
    ("name with a backslash", dict(name="a\\b"), dict(name="shots"), ["IO-30", "name"]),
    ("name with a drive colon", dict(name="a:b"), dict(name="shots"), ["IO-30", "name"]),
]

@pytest.mark.parametrize("what, bad, good, frags", ROWS, ids=[r[0] for r in ROWS])
def test_refused_at_the_declaration_naming_the_key(gfx, device, tmp_path, what, bad, good, frags):
    msg = refused(gfx, lambda: at_declaration(gfx, device, tmp_path, **bad))
    assert msg is not None, f"accepted at the declaration: {what}"
    for f in frags:
        assert f in msg, f"{what}: the message lacks {f!r}: {msg}"
    assert refused(gfx, lambda: at_declaration(gfx, device, tmp_path, **(good or {}))) is None, f"{what}: the control is refused at the declaration"

def test_up_vector_at_1e_7_rad_is_refused_at_the_declaration_and_1e_2_passes(gfx, device, tmp_path):
    def go(angle):
        c = gfx.Camera("front", (40.0, -30.0, 25.0), (8.0, 6.0, 6.0), up=view_up(angle))
        at_declaration(gfx, device, tmp_path, cameras=[c])
    msg = refused(gfx, lambda: go(1e-7))
    assert msg is not None and "IO-30" in msg and "front" in msg, msg
    assert refused(gfx, lambda: go(1e-2)) is None
    assert view_up(1e-7) != view_up(1e-2)

WRONG_TYPES = [dict(walls="no"), dict(name=5), dict(iso="0.5"), dict(depth="1"), dict(every="3"), dict(format=1), dict(mode=None), dict(size="64x48"), dict(colour_by=3), dict(surface_colour="red")]

@pytest.mark.parametrize("kw", WRONG_TYPES, ids=str)
def test_wrong_types_are_refused_not_coerced(gfx, device, tmp_path, kw):
    sim = drop(gfx, device)
    kw = dict(kw)
    every = kw.pop("every", 1000)
    with pytest.raises(TypeError):
        sim.output.add(images(gfx, tmp_path / "img", every=every, **kw))
    assert refused(gfx, lambda: at_declaration(gfx, device, tmp_path)) is None

def test_wrong_camera_types_are_refused(gfx):
    for bad in (dict(fov="60"), dict(near="0.5"), dict(name=5), dict(up="z")):
        kw = dict(name="c", position=(1.0, 2.0, 3.0), look_at=(4.0, 5.0, 6.0))
        kw.update(bad)
        with pytest.raises(TypeError):
            gfx.Camera(**kw)
    gfx.Camera("c", (1.0, 2.0, 3.0), (4.0, 5.0, 6.0), fov=60.0)

def test_the_same_key_gives_the_same_error_class_for_every_bad_value(gfx, device, tmp_path):
    def cls(kw):
        try:
            at_declaration(gfx, device, tmp_path, **kw)
        except Exception as e:
            return type(e)
        return None
    pairs = [(dict(every=-3), dict(every=0)), (dict(depth=-1), dict(depth=100)), (dict(refractive_index=0.5), dict(refractive_index=-1.0))]
    for a, b in pairs:
        ca, cb = cls(a), cls(b)
        assert ca is not None and cb is not None, (a, b)
        assert ca is cb, f"{a} gives {ca.__name__}, {b} gives {cb.__name__}"
