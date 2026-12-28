from functools import partial

import pytest
from pyhelpers import channel

channel = partial(channel, u_init="0.01*sin(2*pi*z/Nz), 0.004*sin(2*pi*x/Nx), 0.006*sin(2*pi*y/Ny)")

def cam(lb):
    return lb.Camera("view", (40.0, -14.0, 22.0), (11.5, 7.5, 5.5))

Q = dict(value=5e-7, range=(0.0, 0.02))

def test_images_with_q_write_frames_that_differ_from_frames_without(gfx, device, tmp_path):
    sim = channel(gfx, device)
    sim.output.add(gfx.Images(str(tmp_path / "with"), 5, [cam(gfx)], size=(96, 72), q_criterion=gfx.QCriterion(**Q)))
    sim.output.add(gfx.Images(str(tmp_path / "ray"), 5, [cam(gfx)], size=(96, 72), mode="raytrace", q_criterion=gfx.QCriterion(**Q)))
    sim.output.add(gfx.Images(str(tmp_path / "without"), 5, [cam(gfx)], size=(96, 72)))
    sim.run(5)
    a, r, b = (tmp_path / d / "frame_view_0000000005.png" for d in ("with", "ray", "without"))
    assert a.exists() and r.exists() and b.exists()
    assert a.read_bytes() != b.read_bytes(), "the Q surface changes nothing in the file"
    assert "Q-criterion buffers" in sim.describe()

def test_headless_window_with_q_renders_and_leaves_the_fields_unchanged(gfx, device, tmp_path):
    import numpy as np

    def run(with_window):
        sim = channel(gfx, device)
        sim.output.add(gfx.Images(str(tmp_path / ("w" if with_window else "n")), 10 ** 9, [cam(gfx)], size=(32, 24)))
        if with_window:
            sim.output.add(gfx.Window(size=(48, 36), every=3, q_criterion=gfx.QCriterion(**Q), headless=True))
        sim.run(12)
        if with_window:
            assert "4 frames shown" in sim.describe()
        return {n: np.array(sim.fields[n].host(), copy=True) for n in ("rho", "u")}
    a, b = run(False), run(True)
    for n in a:
        assert a[n].tobytes() == b[n].tobytes(), f"{n} differs with the Q window"

def test_q_is_stored_in_the_checkpoint(gfx, device, tmp_path):
    sim = channel(gfx, device)
    sim.output.add(gfx.Images(str(tmp_path / "img"), 10, [cam(gfx)], size=(64, 48), q_criterion=gfx.QCriterion(**Q, colormap="coolwarm")))
    sim.checkpoint(str(tmp_path / "ck"), 10, keep=3)
    sim.run(20)
    frame = tmp_path / "img" / "frame_view_0000000020.png"
    first = frame.read_bytes()
    ck = sorted(p for p in (tmp_path / "ck").iterdir() if p.is_dir() and p.name.endswith("10"))
    assert ck, list((tmp_path / "ck").iterdir())
    r = gfx.Simulation.restart(str(ck[0]))
    r.run(10)
    assert frame.read_bytes() == first, "the frame after the restart differs: the Q surface was not restored"
    del r
    c = gfx.Simulation.restart(str(ck[0]), images=[gfx.Images(str(tmp_path / "img"), 10, [cam(gfx)], size=(64, 48))])
    c.run(10)
    assert frame.read_bytes() != first, "control: the frame without Q equals the frame with it"

DECLARATION = [
    ("value 0", dict(value=0.0), ["GFX-36", "value"]),
    ("negative value", dict(value=-1e-5), ["GFX-36", "value"]),
    ("value not finite", dict(value=float("nan")), ["GFX-36", "value"]),
    ("value below 1e-12", dict(value=1e-13), ["GFX-36", "value"]),
    ("value above 1e3", dict(value=1e4), ["GFX-36", "value"]),
    ("unknown colour map", dict(colormap="jet"), ["GFX-36", "colormap"]),
    ("empty range", dict(range=(0.1, 0.0)), ["GFX-36", "range"]),
]

@pytest.mark.parametrize("what, kw, words", DECLARATION, ids=[d[0] for d in DECLARATION])
def test_q_key_refused_at_declaration(gfx, device, tmp_path, what, kw, words):
    for make in (lambda q: gfx.Images(str(tmp_path / "i"), 5, [cam(gfx)], size=(32, 24), q_criterion=q), lambda q: gfx.Window(q_criterion=q, headless=True)):
        sim = channel(gfx, device)
        with pytest.raises(gfx.ConfigurationError) as e:
            sim.output.add(make(gfx.QCriterion(**kw)))
        for w in words:
            assert w in str(e.value), f"{what}: {e.value}"
    sim = channel(gfx, device)
    sim.output.add(gfx.Images(str(tmp_path / "ok"), 5, [cam(gfx)], size=(32, 24), q_criterion=gfx.QCriterion()))
    sim.run(1)

def test_q_refused_in_a_free_surface_run_with_a_scalar_and_on_a_flat_grid(gfx, device, tmp_path):
    drop = gfx.Simulation(shape=(16, 12, 12), lattice="D3Q19", collision=gfx.TRT(viscosity=0.1), storage="f32", devices=device, health=False, modules=[gfx.FreeSurface(sigma=0.01)])
    for f in ("x-", "x+", "y-", "y+", "z-", "z+"):
        drop.boundary(f, gfx.Wall())
    drop.fill(gfx.Sphere((7.5, 5.5, 5.0), 3.5))
    drop.output.add(gfx.Window(q_criterion=gfx.QCriterion(), headless=True))
    with pytest.raises(gfx.ConfigurationError, match="GFX-36.*free-surface|free-surface.*GFX-36"):
        drop.run(1)
    sim = channel(gfx, device)
    sim.output.add(gfx.Images(str(tmp_path / "s"), 5, [cam(gfx)], scalar="rho", q_criterion=gfx.QCriterion()))
    with pytest.raises(gfx.ConfigurationError, match="GFX-36"):
        sim.run(1)
    flat = gfx.Simulation(shape=(16, 12), lattice="D2Q9", collision=gfx.SRT(viscosity=0.05), devices=device, health=False)
    flat.output.add(gfx.Window(q_criterion=gfx.QCriterion(), headless=True))
    with pytest.raises(gfx.ConfigurationError, match="GFX-36"):
        flat.run(1)
    with pytest.raises(TypeError, match="GFX-36"):
        gfx.Images(str(tmp_path / "t"), 5, [cam(gfx)], q_criterion=1e-5)._to_cpp()
    assert "q_criterion" in gfx.Window._DRAWING
