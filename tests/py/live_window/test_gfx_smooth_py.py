from functools import partial

import pytest
from pyhelpers import channel

channel = partial(channel, radius=3.6)

def cam(lb):
    return lb.Camera("view", (30.0, -10.0, 16.0), (9.0, 7.5, 5.5))

def test_smooth_bodies_change_the_frame_and_are_described(gfx, device, tmp_path):
    sim = channel(gfx, device)
    sim.output.add(gfx.Images(str(tmp_path / "smooth"), 5, [cam(gfx)], size=(96, 72)))
    sim.output.add(gfx.Images(str(tmp_path / "ray"), 5, [cam(gfx)], size=(96, 72), mode="raytrace"))
    sim.output.add(gfx.Images(str(tmp_path / "cubes"), 5, [cam(gfx)], size=(96, 72), smooth_bodies=False))
    sim.run(5)
    a, r, b = (tmp_path / d / "frame_view_0000000005.png" for d in ("smooth", "ray", "cubes"))
    assert a.exists() and r.exists() and b.exists()
    assert a.read_bytes() != b.read_bytes(), "smooth_bodies changes nothing in the file"
    assert "body sample" in sim.describe()

def test_headless_window_with_smooth_bodies_leaves_the_fields_unchanged(gfx, device, tmp_path):
    import numpy as np

    def run(with_window):
        sim = channel(gfx, device)
        sim.output.add(gfx.Images(str(tmp_path / ("w" if with_window else "n")), 10 ** 9, [cam(gfx)], size=(32, 24)))
        if with_window:
            sim.output.add(gfx.Window(size=(48, 36), every=3, headless=True))
        sim.run(12)
        return {n: np.array(sim.fields[n].host(), copy=True) for n in ("rho", "u")}
    a, b = run(False), run(True)
    for n in a:
        assert a[n].tobytes() == b[n].tobytes(), f"{n} differs with the window drawing smooth bodies"

def test_smooth_bodies_false_is_stored_in_the_checkpoint(gfx, device, tmp_path):
    sim = channel(gfx, device)
    sim.output.add(gfx.Images(str(tmp_path / "img"), 10, [cam(gfx)], size=(64, 48), smooth_bodies=False))
    sim.checkpoint(str(tmp_path / "ck"), 10, keep=3)
    sim.run(20)
    frame = tmp_path / "img" / "frame_view_0000000020.png"
    first = frame.read_bytes()
    ck = sorted(p for p in (tmp_path / "ck").iterdir() if p.is_dir() and p.name.endswith("10"))
    assert ck, list((tmp_path / "ck").iterdir())
    r = gfx.Simulation.restart(str(ck[0]))
    r.run(10)
    assert frame.read_bytes() == first, "the frame after the restart differs: smooth_bodies=False was not restored"
    del r
    c = gfx.Simulation.restart(str(ck[0]), images=[gfx.Images(str(tmp_path / "img"), 10, [cam(gfx)], size=(64, 48))])
    c.run(10)
    assert frame.read_bytes() != first, "control: the smooth frame equals the cube frame"

def test_smooth_bodies_must_be_a_bool(gfx, tmp_path):
    with pytest.raises(TypeError, match="GFX-37"):
        gfx.Images(str(tmp_path / "t"), 5, [cam(gfx)], smooth_bodies=1)._to_cpp()
    with pytest.raises(TypeError, match="GFX-37"):
        gfx.Window(smooth_bodies="yes", headless=True)._to_cpp()
    assert "smooth_bodies" in gfx.Window._DRAWING

def test_demo_sphere_with_interpolated_bounce_back_stays_finite(gfx, device):
    import numpy as np
    nx, ny, nz = 128, 64, 64
    radius, u_in = ny / 8.0, 0.06
    nu = u_in * 2 * radius / 300.0
    sim = gfx.Simulation(shape=(nx, ny, nz), lattice="D3Q19", collision=gfx.TRT(viscosity=nu), storage="f32", devices=device, health=False)
    sim.boundary("x-", gfx.VelocityInlet((u_in, 0.0, 0.0)))
    sim.boundary("x+", gfx.PressureOutlet(1.0))
    for f in ("y-", "y+", "z-", "z+"):
        sim.boundary(f, gfx.Periodic())
    sim.init("u", "U, 0, 0", U=u_in)
    sim.geometry.add(gfx.Sphere((nx / 4.0, ny / 2.0 - 0.5, nz / 2.0 - 0.5), radius), interpolated=True)
    sim.run(600)
    u = np.array(sim.fields["u"].host(), copy=True)
    assert np.isfinite(u).all(), "the interpolated sphere diverged"
    assert np.abs(u).max() < 3 * u_in, f"|u| reached {np.abs(u).max()}"
    assert "boundary.interpolated" in sim.describe()
