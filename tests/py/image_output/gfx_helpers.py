import re

import pytest

SECTION_SIGN = chr(0xA7)

def classes(lb):
    return (lb.ConfigurationError, ValueError, TypeError)

def refused(lb, fn):
    try:
        fn()
    except classes(lb) as e:
        return f"{type(e).__name__}: {e}"
    return None

def drop(lb, device, blocks=(1, 1, 1), **kw):
    sim = lb.Simulation(shape=(16, 12, 12), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device, blocks=blocks, health=False, modules=[lb.FreeSurface(sigma=0.01)], **kw)
    for f in ("x-", "x+", "y-", "y+"):
        sim.boundary(f, lb.Periodic())
    for f in ("z-", "z+"):
        sim.boundary(f, lb.Wall())
    sim.add(lb.BodyForce((0.0, 0.0, -1e-4)))
    sim.fill(lb.Sphere((7.5, 5.5, 5.0), 3.5))
    return sim

def plain(lb, device):
    sim = lb.Simulation(shape=(16, 12, 12), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device, health=False, modules=[lb.Thermal(tau=0.8), lb.Particles()])
    for f in ("x-", "x+", "y-", "y+", "z-", "z+"):
        sim.boundary(f, lb.Periodic())
    return sim

def cams(lb, names=("front", "top")):
    out = []
    for n in names:
        if n == "top":
            out.append(lb.Camera(n, (8.0, 6.0, 40.0), (8.0, 6.0, 6.0), up=(0.0, 1.0, 0.0), fov=45.0, near=0.25))
        else:
            out.append(lb.Camera(n, (40.0, -30.0, 25.0), (8.0, 6.0, 6.0)))
    return out

def images(lb, path, every=1000, **kw):
    kw.setdefault("cameras", cams(lb))
    kw.setdefault("size", (64, 48))
    return lb.Images(str(path), every, **kw)

def declare_and_run(lb, sim, img, steps=1):
    sim.output.add(img)
    sim.run(steps)

def names_section7(msg):
    return "GFX-33" in msg

def has_any(msg, words):
    m = msg.lower()
    return any(w.lower() in m for w in words)

def check_refusal(lb, build, all_of=(), any_of=(), section7=False, what=""):
    msg = refused(lb, build)
    assert msg is not None, f"accepted: {what}"
    for f in all_of:
        assert f in msg, f"{what}: the message lacks {f!r}: {msg}"
    if any_of:
        assert has_any(msg, any_of), f"{what}: none of {any_of} in: {msg}"
    if section7:
        assert names_section7(msg), f"{what}: the message does not name the deferral clause GFX-33: {msg}"
    return msg
