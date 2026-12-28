import pytest

from gfx_helpers import check_refusal, declare_and_run, drop, images, refused

DEFERRED = [
    ("mode streamlines", dict(mode="streamlines"), dict(mode="raster"), ["GFX-33"], ("streamlines",)),
    ("colour_by force", dict(colour_by="force"), dict(colour_by="u"), ["GFX-33"], ("force",)),
    ("sky as an image path", dict(sky="clouds.hdr"), dict(sky=((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))), ["GFX-33"], ("sky",)),
    ("outline", dict(outline=True), dict(outline=None), [], ("outline",)),
    ("isosurface of a derived field (rho): section 2.6", dict(scalar="rho"), dict(scalar="fill_level"), ["derived"], ("scalar",)),
    ("isosurface of the speed (u)", dict(scalar="u"), dict(scalar="fill_level"), [], ("scalar",)),
]

@pytest.mark.parametrize("what, bad, good, frags, words", DEFERRED, ids=[d[0] for d in DEFERRED])
def test_deferred_feature_is_refused_naming_section_7(gfx, device, tmp_path, what, bad, good, frags, words):
    def go(kw, sub):
        sim = drop(gfx, device)
        declare_and_run(gfx, sim, images(gfx, tmp_path / sub, **kw))
    msg = check_refusal(gfx, lambda: go(bad, "bad"), frags, words, True, what)
    assert "unknown" not in msg.lower() or "deferred" in msg.lower(), f"{what}: refused as an unknown key, not as a deferred feature: {msg}"
    assert refused(gfx, lambda: go(good, "good")) is None, f"{what}: the control is refused"

def test_other_unknown_keywords_stay_unknown_key_errors(gfx):
    with pytest.raises(TypeError):
        gfx.Images("p", 1, [], outlines=True)
    with pytest.raises(TypeError):
        gfx.Images("p", 1, [], slice=True)

def test_window_exists_and_refuses_unknown_keywords(gfx):
    import sys
    if sys.platform != "win32":
        with pytest.raises(NotImplementedError, match="Windows"):
            gfx.Window()
        return
    assert gfx.Window(headless=True) is not None
    with pytest.raises(TypeError):
        gfx.Window(640, 480, title="x")
    with pytest.raises(NotImplementedError, match="IO-11"):
        gfx.Probes([(1.0, 1.0, 1.0)], fields=["u"], every=10, flush=1000)
    assert gfx.Images is not None
