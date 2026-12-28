import tomllib
from pathlib import Path

import h5py
import numpy as np

from wiring import add_tracers, box_sim, frame, images, surface_px   # noqa: F401

KINDS = ("plain", "drop", "thermal")
SIZE = (64, 48)
MIN_NONBG = 100
TOP = (16, 12, 12)

def _periodic_xy_walls_z(lb, sim):
    for f in ("x-", "x+", "y-", "y+"):
        sim.boundary(f, lb.Periodic())
    for f in ("z-", "z+"):
        sim.boundary(f, lb.Wall())

def make_sim(lb, device, kind, blocks, perturb=False, motion=None):
    if kind == "drop":
        sim = lb.Simulation(shape=TOP, lattice="D3Q19", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device, blocks=blocks, health=False, modules=[lb.FreeSurface(sigma=0.01)])
        _periodic_xy_walls_z(lb, sim)
        sim.add(lb.BodyForce((0.0, 0.0, -1e-4 * (1.001 if perturb else 1.0))))
        sim.fill(lb.Sphere((7.5, 5.5, 5.0), 3.5))
        return sim
    if kind == "plain":
        sim = lb.Simulation(shape=TOP, lattice="D3Q19", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device, blocks=blocks, health=False)
        _periodic_xy_walls_z(lb, sim)
        sim.add(lb.BodyForce((1e-4 * (1.001 if perturb else 1.0), 0.0, 0.0)))
        if motion is None:
            sim.geometry.add(lb.Sphere((8.0, 6.0, 6.0), 2.2), kind="wall")
        else:
            sim.geometry.add(lb.Sphere((8.0, 6.0, 6.0), 2.2), kind="moving_wall", motion=lb.Motion(position=motion, point=(8.0, 6.0, 6.0)))
        return sim
    assert kind == "thermal", kind
    sim = box_sim(lb, device, blocks=blocks)
    add_tracers(sim, 40)
    sim.init("u", "0.05002, 0, 0" if perturb else "0.05, 0, 0")
    sim.init("T", "0.5 + 0.1*sin(2*pi*x/Nx)")
    return sim

def image_kw(kind, mode, every):
    kw = dict(every=every, mode=mode, size=SIZE, colour_by="u")
    if kind == "drop":
        kw.update(scalar="fill_level", iso=0.5)
    if mode == "raytrace":
        kw["depth"] = 1
    if kind == "thermal":
        kw["tracers"] = "particles"
    return kw

def ckpt_owned(root, step, nblocks):
    out = {}
    for b in range(nblocks):
        p = Path(root) / f"ckpt_{step:012d}" / f"block_{b}.h5"
        with h5py.File(p, "r") as f:
            pad, own, padded = (tuple(int(x) for x in f.attrs[k]) for k in ("pad", "owned", "padded"))

            off = tuple(int(x) for x in f.attrs["offset"])

            def visit(name, obj, b=b, pad=pad, own=own, padded=padded, off=off):
                if not isinstance(obj, h5py.Dataset):
                    return
                if obj.attrs.get("kind", b"") == b"sparse":
                    return
                a = obj[()]
                if name.startswith("user_lists/"):
                    i = a.astype(np.int64)
                    x, y, z = i % padded[0], (i // padded[0]) % padded[1], i // (padded[0] * padded[1])
                    keep = (x >= pad[0]) & (x < pad[0] + own[0]) & (y >= pad[1]) & (y < pad[1] + own[1]) & (z >= pad[2]) & (z < pad[2] + own[2])
                    g = np.stack([x[keep] - pad[0] + off[0], y[keep] - pad[1] + off[1], z[keep] - pad[2] + off[2]], axis=1)
                    out[(b, name)] = g[np.lexsort((g[:, 0], g[:, 1], g[:, 2]))]
                    return
                if a.ndim == 4 and a.shape[1:] == padded[::-1]:
                    a = a[:, pad[2]:pad[2] + own[2], pad[1]:pad[1] + own[1], pad[0]:pad[0] + own[0]]
                out[(b, name)] = np.ascontiguousarray(a)
            f.visititems(visit)
    return out

DERIVED = ("fields/rho", "fields/u", "fields/T")

def persistent(state):
    return {k: v for k, v in state.items() if k[1] not in DERIVED}

def raw(a):
    return np.ascontiguousarray(a).reshape(-1).view(f"u{a.itemsize}") if a.dtype.itemsize in (1, 2, 4, 8) else np.frombuffer(a.tobytes(), np.uint8)

def differences(a, b):
    out = []
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            out.append((k[0], k[1], -1, -1, None))
            continue
        x, y = a[k], b[k]
        if x.shape != y.shape or x.dtype != y.dtype:
            out.append((k[0], k[1], -1, -1, (x.shape, y.shape)))
            continue
        d = np.flatnonzero(raw(x) != raw(y))
        if d.size:
            out.append((k[0], k[1], int(d.size), int(d[0]), x.shape))
    return out

def describe_difference(d):
    if not d:
        return "no difference"
    b, name, n, i, shape = d[0]
    cell = np.unravel_index(i, shape) if (shape is not None and i >= 0 and len(shape) == 4) else i
    return f"{len(d)} datasets differ; first: block {b} dataset {name}, {n} elements, first at (component, z, y, x) = {cell}"

def particles_of(sim):
    h = sim.particles("particles")
    c = h.counters()
    return dict(pos=np.array(h.positions()), ids=np.array(h.ids()), active=np.array(h.active()),
                counters=np.concatenate([np.atleast_1d(np.asarray(c[k] if isinstance(c, dict) else getattr(c, k), dtype=float)) for k in ("lost_count", "lost_force", "next_id")]))

class Run:
    pass

def run_case(lb, device, base, name, kind, blocks, steps, img=None, perturb=False, moving=None, fields_every=None):
    r = Run()
    r.log = []
    motion = None
    if moving is not None:
        def motion(t, _v=moving, _log=r.log):
            _log.append(t)
            return (_v * max(t, 0.0), 0.0, 0.0)
    sim = make_sim(lb, device, kind, blocks, perturb, motion)
    root, imgdir = Path(base) / name / "ck", Path(base) / name / "img"
    if img is not None:
        sim.output.add(images(lb, imgdir, **image_kw(kind, *img)))
    if fields_every is not None:
        sim.output.add(lb.Fields(str(Path(base) / name / "fields"), fields=["rho"], every=fields_every))
    sim.checkpoint(str(root), 1000000)
    sim.run(steps)
    r.derived = {n: np.array(sim.fields[n].host()) for n in (("rho", "u", "T") if kind == "thermal" else ("rho", "u"))}
    sim.write_checkpoint()
    nb = blocks[0] * blocks[1] * blocks[2]
    r.state = ckpt_owned(root, steps, nb)
    r.particles = particles_of(sim) if kind == "thermal" else None
    r.manifest = tomllib.loads((root / "run_manifest.toml").read_text())
    r.imgdir = imgdir
    r.files = sorted(p.name for p in imgdir.glob("*.png")) if imgdir.exists() else []
    r.time = sim.time
    r.celltype = np.array(sim.fields["celltype"].host())
    return r

def chunk_ends(log):
    rows, cur = [], []
    for t in log:
        if t != int(t):
            cur.append(t)
        elif cur:
            rows.append(cur)
            cur = []
    if cur:
        rows.append(cur)
    return [int(r[-1] - 0.5) for r in rows[1:]]

def nonbackground(path, step):
    return int((frame(path, step=step).sum(axis=-1) > 0).sum())

def check_images_written(run, steps, every, mode, kind=None):
    n = steps // every
    assert len(run.files) == n, f"{len(run.files)} image files, expected {n} (every = {every}, {steps} steps)"
    last = (steps // every) * every
    nb = nonbackground(run.imgdir, last)
    assert nb >= MIN_NONBG, f"the frame of step {last} shows {nb} non-background pixels, below {MIN_NONBG}"
    a = frame(run.imgdir, step=last)
    if kind == "thermal":
        grey = int(((a[..., 0] == a[..., 1]) & (a[..., 1] == a[..., 2]) & (a[..., 0] > 0)).sum())
        assert grey >= 5, f"the frame of step {last} shows {grey} grey tracer pixels"
    if kind == "drop" and mode == "raster":
        ns = int(surface_px(a).sum())
        assert ns >= 100, f"the frame of step {last} shows {ns} pixels of the free surface"
    ft = run.manifest.get("frame_time", [])
    assert ft and all(e["mode"] == mode for e in ft), f"the manifest frame_time entries do not say mode = {mode}: {ft}"
    return nb

BODY_KIND = 2

def body_cells(ct):
    return (np.asarray(ct) & 7) == BODY_KIND

def mask_rho(state, host, ct_host, fixed=0.0):
    st, hd = dict(state), dict(host)
    n_masked = 0
    for (b, name), a in state.items():
        if name == "fields/rho":
            m = body_cells(state[(b, "fields/celltype")])
            n_masked += int(m.sum())
            st[(b, name)] = np.where(m, np.asarray(fixed, a.dtype), a)
    m = body_cells(ct_host)
    hd["rho"] = np.where(m.reshape(m.shape + (1,) * (host["rho"].ndim - m.ndim)), np.asarray(fixed, host["rho"].dtype), host["rho"])
    info = dict(masked_ckpt=n_masked, masked_host=int(m.sum()), mask_host=m)
    return st, hd, info

def fluid_next_to_body(m, ct_host):
    assert m.shape == TOP, f"the host array is ordered (x, y, z) with shape {TOP}, got {m.shape}"
    near = np.zeros_like(m)
    for ax in (0, 1):
        near |= np.roll(m, 1, ax) | np.roll(m, -1, ax)
    near[:, :, 1:] |= m[:, :, :-1]
    near[:, :, :-1] |= m[:, :, 1:]
    return int((near & ((np.asarray(ct_host) & 7) == 0)).sum())

def analytic_body_cells(steps, v, revox_every=7):
    t = (steps // revox_every) * revox_every
    x0 = 8.0 + v * t
    x, y, z = np.meshgrid(np.arange(TOP[0]), np.arange(TOP[1]), np.arange(TOP[2]), indexing="ij")
    dx = np.abs(x - x0)
    dx = np.minimum(dx, TOP[0] - dx)
    return int((dx ** 2 + (y - 6.0) ** 2 + (z - 6.0) ** 2 <= 2.2 ** 2).sum())
