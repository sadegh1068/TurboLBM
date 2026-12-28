import pytest

from wiring import box_sim, drop_sim, images, refused

def declare_and_run(sim, img):
    sim.output.add(img)
    sim.run(1)

@pytest.mark.parametrize("what, make, bad, good, words", [
    ("iso scalar fill_level in a model without a free surface", lambda lb, d: box_sim(lb, d), dict(scalar="fill_level", iso=0.3), dict(), ("scalar", "fill_level")),
    ("tracers in a model without a particle set", lambda lb, d: drop_sim(lb, d), dict(tracers="particles"), dict(), ("tracers", "particles")),
    ("colour_by T in a model without the thermal module", lambda lb, d: drop_sim(lb, d), dict(colour_by="T"), dict(colour_by="rho"), ("colour_by", "T")),
], ids=["iso-scalar", "tracers", "colour_by"])
def test_wired_key_without_its_precondition_is_refused_and_the_control_passes(gfx, device, tmp_path, what, make, bad, good, words):
    msg = refused(gfx, lambda: declare_and_run(make(gfx, device), images(gfx, tmp_path / "bad", every=1000, **bad)))
    assert msg is not None, f"accepted: {what}"
    assert "IO-30" in msg or "GFX-" in msg, f"{what}: the message names neither IO-30 nor a GFX requirement: {msg}"
    for w in words:
        assert w in msg, f"{what}: the message lacks {w!r}: {msg}"
    assert refused(gfx, lambda: declare_and_run(make(gfx, device), images(gfx, tmp_path / "good", every=1000, **good))) is None, f"{what}: the control is refused"

def test_control_the_preconditions_hold_in_the_right_models(gfx, device, tmp_path):
    declare_and_run(drop_sim(gfx, device), images(gfx, tmp_path / "a", every=1000, scalar="fill_level", iso=0.3))
    sim = box_sim(gfx, device)
    sim.particles("particles").add([[3.0, 3.0, 3.0]])
    declare_and_run(sim, images(gfx, tmp_path / "b", every=1000, tracers="particles", colour_by="T"))
