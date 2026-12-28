import math
import struct
import zlib
from pathlib import Path

import numpy as np

from gfx_helpers import refused   # noqa: F401  (re-exported)

RED, GREEN, BLUE = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
BLACK_SKY = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
SIZE = (96, 72)
STEP = 3

CAM_POS, CAM_AT, CAM_FOV, CAM_NEAR = (22.0, -12.0, 14.0), (8.0, 6.0, 5.0), 60.0, 0.5
DROP_CENTRE, DROP_RADIUS = (7.5, 5.5, 5.0), 3.5

def camera(lb, name="front"):
    return lb.Camera(name, CAM_POS, CAM_AT, up=(0.0, 0.0, 1.0), fov=CAM_FOV, near=CAM_NEAR)

def images(lb, path, every=STEP, **kw):
    kw.setdefault("cameras", [camera(lb)])
    kw.setdefault("size", SIZE)
    kw.setdefault("sky", BLACK_SKY)
    kw.setdefault("surface_colour", RED)
    kw.setdefault("wall_colour", GREEN)
    kw.setdefault("tracer_colour", BLUE)
    return lb.Images(str(path), every, **kw)

def frame_path(path, step=STEP, name="frame", cam="front", fmt="png"):
    return Path(path) / f"{name}_{cam}_{step:010d}.{fmt}"

def drop_sim(lb, device, blocks=(1, 1, 1)):
    sim = lb.Simulation(shape=(16, 12, 12), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device, blocks=blocks, health=False, modules=[lb.FreeSurface(sigma=0.01)])
    for f in ("x-", "x+", "y-", "y+"):
        sim.boundary(f, lb.Periodic())
    for f in ("z-", "z+"):
        sim.boundary(f, lb.Wall())
    sim.add(lb.BodyForce((0.0, 0.0, -1e-4)))
    sim.fill(lb.Sphere(DROP_CENTRE, DROP_RADIUS))
    return sim

POOL_TOP, UPPER_DROP = 3.0, ((7.5, 5.5, 7.5), 2.5)

def pool_sim(lb, device, blocks=(1, 1, 1)):
    sim = lb.Simulation(shape=(16, 12, 12), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device, blocks=blocks, health=False, modules=[lb.FreeSurface(sigma=0.01)])
    for f in ("x-", "x+", "y-", "y+"):
        sim.boundary(f, lb.Periodic())
    for f in ("z-", "z+"):
        sim.boundary(f, lb.Wall())
    sim.add(lb.BodyForce((0.0, 0.0, -1e-4)))
    sim.fill(lb.Box((-1.0, -1.0, -1.0), (17.0, 13.0, POOL_TOP)))
    sim.fill(lb.Sphere(*UPPER_DROP))
    return sim

def box_sim(lb, device, blocks=(1, 1, 1), thermal=True, walls=True):
    mods = ([lb.Thermal(tau=0.8)] if thermal else []) + [lb.Particles()]
    sim = lb.Simulation(shape=(16, 12, 12), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device, blocks=blocks, health=False, modules=mods)
    for f in ("x-", "x+", "y-", "y+"):
        sim.boundary(f, lb.Periodic())
    for f in ("z-", "z+"):
        sim.boundary(f, lb.Wall() if walls else lb.Periodic())
    return sim

def cloud(n, lo, hi, seed=7):
    return np.random.default_rng(seed).uniform(lo, hi, size=(n, 3))

def add_tracers(sim, n=40, lo=(2.0, 2.0, 2.0), hi=(13.0, 9.0, 9.0), kind="tracer", seed=7):
    pos = cloud(n, lo, hi, seed)
    if kind == "force":
        sim.particles("particles").add(pos, kind="force", force=np.full((n, 3), 1e-6))
    else:
        sim.particles("particles").add(pos)
    return pos

def basis(pos=CAM_POS, at=CAM_AT, up=(0.0, 0.0, 1.0)):
    p, a, v = np.array(pos, float), np.array(at, float), np.array(up, float)
    f = (a - p) / np.linalg.norm(a - p)
    r = np.cross(f, v)
    r /= np.linalg.norm(r)
    return p, f, r, np.cross(r, f)

def project(points, size=SIZE, fov=CAM_FOV, near=CAM_NEAR, **cam):
    p, f, r, u = basis(**cam)
    w, h = size
    hh = math.tan(math.radians(fov) / 2.0)
    q = np.asarray(points, float) - p
    z = q @ f
    with np.errstate(divide="ignore", invalid="ignore"):
        x = 0.5 * w * (1.0 + (q @ r) / (z * hh * w / h))
        y = 0.5 * h * (1.0 - (q @ u) / (z * hh))
    ok = (z >= near) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    return x, y, z, ok

def sphere_mask(centre=DROP_CENTRE, radius=DROP_RADIUS, size=SIZE, fov=CAM_FOV, **cam):
    p, f, r, u = basis(**cam)
    w, h = size
    hh = math.tan(math.radians(fov) / 2.0)
    i = np.arange(w)[None, :] + 0.5
    j = np.arange(h)[:, None] + 0.5
    d = f[None, None, :] + ((2 * i / w - 1) * hh * w / h)[..., None] * r + ((1 - 2 * j / h) * hh)[..., None] * u
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    oc = p - np.array(centre, float)
    b = d @ oc
    disc = b * b - (oc @ oc - radius * radius)
    return disc > 0.0

def read_png(path):
    b = Path(path).read_bytes()
    assert b[:8] == b"\x89PNG\r\n\x1a\n", f"{path}: not a PNG"
    pos, idat, w = 8, b"", None
    while pos < len(b):
        n, kind = struct.unpack(">I4s", b[pos:pos + 8])
        body = b[pos + 8:pos + 8 + n]
        if kind == b"IHDR":
            w, h, depth, ctype = struct.unpack(">IIBB", body[:10])
            assert (depth, ctype) == (8, 6), f"{path}: not 8-bit RGBA"
        elif kind == b"IDAT":
            idat += body
        pos += 12 + n
    raw = zlib.decompress(idat)
    stride = w * 4
    out = np.zeros((h, stride), np.uint8)
    prev = np.zeros(stride, np.int32)
    for y in range(h):
        ft = raw[y * (stride + 1)]
        line = np.frombuffer(raw, np.uint8, stride, y * (stride + 1) + 1).astype(np.int32)
        if ft == 0:
            cur = line
        elif ft == 2:
            cur = (line + prev) & 255
        else:
            cur = line.copy()
            for x in range(stride):
                a = cur[x - 4] if x >= 4 else 0
                c = prev[x - 4] if x >= 4 else 0
                if ft == 1:
                    pred = a
                elif ft == 3:
                    pred = (a + prev[x]) >> 1
                else:
                    pa, pb, pc = abs(int(prev[x]) - c), abs(int(a) - c), abs(int(a) + int(prev[x]) - 2 * c)
                    pred = a if (pa <= pb and pa <= pc) else (prev[x] if pb <= pc else c)
                cur[x] = (cur[x] + pred) & 255
        out[y] = cur
        prev = cur
    return out.reshape(h, w, 4)

def frame(path, **kw):
    p = Path(path)
    if p.is_dir():
        p = frame_path(p, **kw)
    assert p.is_file(), f"no image file {p}"
    a = read_png(p)
    assert (a[..., 3] == 255).all(), "alpha is not 255"
    return a[..., :3].astype(int)

def surface_px(a):
    return (a[..., 0] > 0) & (a[..., 1] == 0) & (a[..., 2] == 0)

def wall_px(a):
    return (a[..., 1] > 0) & (a[..., 0] == 0) & (a[..., 2] == 0)

def tracer_px(a):
    return (a[..., 2] > 0) & (a[..., 0] == 0) & (a[..., 1] == 0)

def dilate(m, n=1):
    out = m.copy()
    for _ in range(n):
        o = out.copy()
        o[1:, :] |= out[:-1, :]
        o[:-1, :] |= out[1:, :]
        o[:, 1:] |= out[:, :-1]
        o[:, :-1] |= out[:, 1:]
        out = o
    return out

def differs(a, b):
    return (a != b).any(axis=-1)

def run_frame(sim, out_dir, steps=STEP):
    sim.run(steps)
    return frame(out_dir, step=steps)
