import numpy as np
import pytest
from pyhelpers import channel

def cam(lb):
    return lb.Camera("view", (40.0, -14.0, 22.0), (11.5, 7.5, 5.5))

def test_images_with_slices_write_frames_that_differ_from_frames_without(gfx, device, tmp_path):
    sim = channel(gfx, device)
    sl = [gfx.Slice("z", 0.5, "u", range=(0.0, 0.01)), gfx.Slice("x", 18, "ux", range=(-0.01, 0.01), colormap="coolwarm", opacity=0.5), gfx.Slice("y", 4, "rho", colormap="grey")]
    sim.output.add(gfx.Images(str(tmp_path / "with"), 5, [cam(gfx)], size=(96, 72), slices=sl))
    sim.output.add(gfx.Images(str(tmp_path / "without"), 5, [cam(gfx)], size=(96, 72)))
    sim.run(5)
    a, b = tmp_path / "with" / "frame_view_0000000005.png", tmp_path / "without" / "frame_view_0000000005.png"
    assert a.exists() and b.exists()
    assert a.read_bytes() != b.read_bytes(), "the slices change nothing in the file"
    assert "image output" in sim.describe()

def test_headless_window_renders_at_its_steps_and_is_described(gfx, device):
    sim = channel(gfx, device)
    sim.output.add(gfx.Window(size=(64, 48), every=2, mode="ray", slices=[gfx.Slice("z", 0.5, "u", range=(0.0, 0.01))], headless=True))
    assert sim.window_open is False
    sim.run(6)
    assert sim.window_open is True
    d = sim.describe()
    assert "live window: 64 x 48, every 2 steps, raytrace, 3 frames shown (headless" in d, d

def test_headless_window_leaves_the_fields_unchanged(gfx, device, tmp_path):
    def run(with_window):
        sim = channel(gfx, device)
        sim.output.add(gfx.Images(str(tmp_path / ("w" if with_window else "n")), 10 ** 9, [cam(gfx)], size=(32, 24)))
        if with_window:
            sim.output.add(gfx.Window(size=(48, 36), every=3, slices=[gfx.Slice("z", 0.5, "u"), gfx.Slice("y", 0.5, "rho", colormap="grey")], headless=True))
        sim.run(12)
        return {n: np.array(sim.fields[n].host(), copy=True) for n in ("rho", "u")}
    a, b = run(False), run(True)
    for n in a:
        assert a[n].tobytes() == b[n].tobytes(), f"{n} differs with the window"

def drop(lb, device):
    sim = lb.Simulation(shape=(16, 12, 12), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device, health=False, modules=[lb.FreeSurface(sigma=0.01)])
    for f in ("x-", "x+", "y-", "y+"):
        sim.boundary(f, lb.Periodic())
    for f in ("z-", "z+"):
        sim.boundary(f, lb.Wall())
    sim.add(lb.BodyForce((0.0, 0.0, -1e-4)))
    sim.fill(lb.Sphere((7.5, 5.5, 5.0), 3.5))
    return sim

def thermal(lb, device):
    sim = lb.Simulation(shape=(16, 12, 12), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device, health=False, modules=[lb.Thermal(tau=0.8)])
    for f in ("x-", "x+", "y-", "y+", "z-", "z+"):
        sim.boundary(f, lb.Periodic())
    sim.init("T", "x / Nx")
    return sim

def phase(lb, device):
    sim = lb.Simulation(shape=(16, 12, 12), lattice="D3Q19", devices=device, health=False,
                        modules=[lb.PhaseField(rho_light=0.1, rho_heavy=1.0, nu_light=0.1, nu_heavy=0.1, sigma=1e-3, xi=3.0, mobility=0.1)])
    for f in ("x-", "x+", "y-", "y+", "z-", "z+"):
        sim.boundary(f, lb.Periodic())
    sim.init("phi", "0.5 + 0.5 * tanh((4 - sqrt((x - 7.5)**2 + (y - 5.5)**2 + (z - 5.5)**2)) / 1.5)")
    return sim

MODELS = [
    ("free surface: fill", drop, "fill", ("raster", "ray")),
    ("thermal: T", thermal, "T", ("raster",)),
    ("phase field: phi", phase, "phi", ("raster",)),
]

@pytest.mark.parametrize("what, make, field, modes", MODELS, ids=[m[0] for m in MODELS])
def test_every_slice_field_of_a_model_class_is_drawn(gfx, device, tmp_path, what, make, field, modes):
    c = gfx.Camera("view", (8.0, 6.0, 40.0), (7.5, 5.5, 5.5), up=(0.0, 1.0, 0.0), fov=40.0)
    for mode in modes:
        sim = make(gfx, device)
        sim.output.add(gfx.Images(str(tmp_path / mode / "with"), 2, [c], size=(64, 48), mode="raytrace" if mode == "ray" else mode, slices=[gfx.Slice("z", 5, field, range=(0.0, 1.0))]))
        sim.output.add(gfx.Images(str(tmp_path / mode / "without"), 2, [c], size=(64, 48), mode="raytrace" if mode == "ray" else mode))
        sim.output.add(gfx.Window(size=(48, 36), every=2, mode=mode, slices=[gfx.Slice("z", 5, field, range=(0.0, 1.0))], headless=True))
        sim.run(4)
        a, b = tmp_path / mode / "with" / "frame_view_0000000004.png", tmp_path / mode / "without" / "frame_view_0000000004.png"
        assert a.read_bytes() != b.read_bytes(), f"{what} {mode}: the slice changes nothing"
        assert "2 frames shown" in sim.describe(), f"{what} {mode}"

def test_slices_are_stored_in_the_checkpoint(gfx, device, tmp_path):
    sim = channel(gfx, device)
    sl = [gfx.Slice("z", 0.5, "u", range=(0.0, 0.01)), gfx.Slice("x", 18, "ux", range=(-0.01, 0.01), colormap="coolwarm", opacity=0.5)]
    sim.output.add(gfx.Images(str(tmp_path / "img"), 10, [cam(gfx)], size=(64, 48), slices=sl))
    sim.checkpoint(str(tmp_path / "ck"), 10, keep=3)
    sim.run(20)
    frame = tmp_path / "img" / "frame_view_0000000020.png"
    first = frame.read_bytes()
    ck = sorted(p for p in (tmp_path / "ck").iterdir() if p.is_dir() and p.name.endswith("10"))
    assert ck, list((tmp_path / "ck").iterdir())
    r = gfx.Simulation.restart(str(ck[0]))
    r.run(10)
    assert frame.read_bytes() == first, "the frame after the restart differs: the slices were not restored"
    del r
    c = gfx.Simulation.restart(str(ck[0]), images=[gfx.Images(str(tmp_path / "img"), 10, [cam(gfx)], size=(64, 48))])
    c.run(10)
    assert frame.read_bytes() != first, "control: the frame without slices equals the frame with them"
    del c
    w = gfx.Simulation.restart(str(ck[0]), images=[], window=gfx.Window(size=(32, 24), every=5, slices=sl, headless=True))
    w.run(10)
    assert "2 frames shown" in w.describe() and w.window_open

DECLARATION = [
    ("unknown field", dict(field="vorticity"), ["GFX-34", "vorticity"]),
    ("bad axis", dict(axis="w"), ["GFX-34", "axis"]),
    ("fraction above 1", dict(position=1.5), ["GFX-34", "fraction"]),
    ("negative cell index", dict(position=-2), ["GFX-34", "cell index"]),
    ("unknown colour map", dict(colormap="jet"), ["GFX-34", "colormap"]),
    ("opacity above 1", dict(opacity=2.0), ["GFX-34", "opacity"]),
    ("empty range", dict(range=(1.0, 0.0)), ["GFX-34", "range"]),
]

@pytest.mark.parametrize("what, kw, words", DECLARATION, ids=[d[0] for d in DECLARATION])
def test_slice_key_refused_at_declaration(gfx, device, tmp_path, what, kw, words):
    for make in (lambda s: gfx.Images(str(tmp_path / "i"), 5, [cam(gfx)], size=(32, 24), slices=[s]), lambda s: gfx.Window(slices=[s], headless=True)):
        sim = channel(gfx, device)
        with pytest.raises(gfx.ConfigurationError) as e:
            sim.output.add(make(gfx.Slice(**kw)))
        for w in words:
            assert w in str(e.value), f"{what}: {e.value}"
    sim = channel(gfx, device)
    sim.output.add(gfx.Images(str(tmp_path / "ok"), 5, [cam(gfx)], size=(32, 24), slices=[gfx.Slice()]))
    sim.run(1)

MODEL = [
    ("T without Thermal", dict(field="T"), ["GFX-34", "'T'", "Thermal"]),
    ("phi without PhaseField", dict(field="phi"), ["GFX-34", "'phi'", "PhaseField"]),
    ("fill without FreeSurface", dict(field="fill"), ["GFX-34", "'fill'", "FreeSurface"]),
    ("cell index outside the grid", dict(axis="z", position=12), ["GFX-34", "outside the grid"]),
]

@pytest.mark.parametrize("what, kw, words", MODEL, ids=[d[0] for d in MODEL])
def test_slice_refused_at_finalisation(gfx, device, tmp_path, what, kw, words):
    for make in (lambda s: gfx.Images(str(tmp_path / "i"), 5, [cam(gfx)], size=(32, 24), slices=[s]), lambda s: gfx.Window(slices=[s], headless=True)):
        sim = channel(gfx, device)
        sim.output.add(make(gfx.Slice(**kw)))
        with pytest.raises(gfx.ConfigurationError) as e:
            sim.run(1)
        for w in words:
            assert w in str(e.value), f"{what}: {e.value}"

def test_other_refusals(gfx, device, tmp_path):
    sim = channel(gfx, device)
    with pytest.raises(gfx.ConfigurationError, match="GFX-34"):
        sim.output.add(gfx.Images(str(tmp_path / "i"), 5, [cam(gfx)], slices=[gfx.Slice()] * 4))
    with pytest.raises(TypeError):
        gfx.Images(str(tmp_path / "i"), 5, [cam(gfx)], slices=[(0, 0.5)])._to_cpp()
    with pytest.raises(TypeError):
        gfx.Slice(position="middle")._to_cpp()
    with pytest.raises(TypeError):
        gfx.Window(bogus=1)
    with pytest.raises(TypeError):
        gfx.Window(camera="view")
    with pytest.raises(gfx.ConfigurationError, match="mode"):
        sim.output.add(gfx.Window(mode="wire", headless=True))
    sim.output.add(gfx.Window(headless=True))
    with pytest.raises(gfx.ConfigurationError, match="at most one live window"):
        sim.output.add(gfx.Window(headless=True))
    sim.run(1)
    with pytest.raises(Exception):
        sim.output.add(gfx.Window(headless=True))

def test_window_refused_with_mesh_refinement(gfx, device):
    def make():
        sim = gfx.Simulation(shape=(32, 32), lattice="D2Q9", collision=gfx.Regularised(viscosity=0.05, sigma=0.9), devices=device, health=False)
        sim.add_refinement((8, 8), (24, 24))
        return sim
    sim = make()
    sim.output.add(gfx.Window(headless=True))
    with pytest.raises(gfx.ConfigurationError, match="GFX-35.*mesh refinement"):
        sim.run(1)
    make().run(1)

def test_show_returns_at_once_without_a_window_and_headless(gfx, device):
    import time
    plain = channel(gfx, device)
    plain.run(2)
    t0 = time.time()
    plain.show()
    sim = channel(gfx, device)
    sim.output.add(gfx.Window(size=(32, 24), every=2, headless=True))
    sim.run(4)
    before = sim.describe()
    sim.show()
    assert time.time() - t0 < 30.0
    assert plain.time == 2 and sim.time == 4
    assert "2 frames shown" in before and "2 frames shown" in sim.describe()

def test_show_after_an_interrupted_run_does_not_raise(gfx, device):
    import signal
    import threading
    sim = channel(gfx, device)
    sim.output.add(gfx.Window(size=(32, 24), every=2, headless=True))
    sim.run(2)
    timer = threading.Timer(0.5, signal.raise_signal, (signal.SIGINT,))
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            sim.run(10 ** 8)
    finally:
        timer.cancel()
    assert sim.stopped
    sim.show()
