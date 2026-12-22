"""Images of the 3D cases for video.py: iso-surfaces of the Q-criterion from the streamed snapshots, drawn with PyVista.

python render3d.py taylor_green3d|sphere_drag --frames DIR --out DIR [--count N] [--only K ...] [--mesh]

With --mesh it writes the coloured surfaces as PLY files instead, for blend.py.
"""
import argparse
from pathlib import Path

import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter, zoom

BACK = "#0d1117"
HOT = LinearSegmentedColormap.from_list("hot_side", ["#96342a", "#bf482c", "#e8683a", "#ff9a5c", "#ffc99a", "#fff0dc"])
VORT = LinearSegmentedColormap.from_list("vort_3d", ["#5fb0ff", "#2f7fe0", "#8fa3b8", "#e0602c", "#ff9a5c"])
VIEW = pv.global_theme
STYLE = dict(smooth_shading=True, specular=0.35, specular_power=18, ambient=0.22, diffuse=0.85, show_scalar_bar=False)

def plotter(size):
    p = pv.Plotter(off_screen=True, window_size=size, lighting="none")
    p.set_background(BACK)
    for pos, power in (((3, -4, 6), 0.75), ((-5, -2, 2), 0.35), ((1, 5, 1), 0.25)):
        p.add_light(pv.Light(position=pos, focal_point=(0, 0, 0), intensity=power, light_type="scene light"))
    p.enable_anti_aliasing("ssaa")
    return p

class Snapshots:
    """Streamed snapshots of a folder with linear interpolation in time."""

    def __init__(self, folder):
        self.files = sorted(Path(folder).glob("*.npz"))
        self.t = np.array([float(np.load(f)["t"]) for f in self.files])
        self.meta = {k: float(v) for k, v in np.load(self.files[0]).items() if v.ndim == 0 and k != "t"}
        self.cache = {}

    def get(self, i, key):
        if (i, key) not in self.cache:
            self.cache = {k: v for k, v in self.cache.items() if k[0] >= i - 1}
            self.cache[i, key] = np.load(self.files[i])[key].astype(np.float32)
        return self.cache[i, key]

    def at(self, time, key):
        i = int(np.clip(np.searchsorted(self.t, time) - 1, 0, len(self.t) - 2))
        a = float(np.clip((time - self.t[i]) / (self.t[i + 1] - self.t[i]), 0, 1))
        return (1 - a) * self.get(i, key) + a * self.get(i + 1, key)

def grid(f, spacing, origin, **more):
    g = pv.ImageData(dimensions=f.shape, spacing=(spacing,) * 3, origin=origin)
    g["f"] = f.ravel(order="F")
    for k, v in more.items():
        g[k] = v.ravel(order="F")
    return g

def save(surf, cmap, clim, path):
    """Surface with the colours of the map as a binary PLY file."""
    surf["RGB"] = (255 * cmap(np.clip((surf["w"] - clim[0]) / (clim[1] - clim[0]), 0, 1))[:, :3]).round().astype(np.uint8)
    surf.save(path, texture="RGB")

def tgv_level(t):
    """Q level of the iso-surface: it follows the growth of the gradients."""
    x = min(1.0, max(0.0, (t - 1.0) / 6.5))
    return float(np.exp(np.log(0.35) + (np.log(6.0) - np.log(0.35)) * x * x * (3 - 2 * x)))

def taylor_green3d(a):
    s = Snapshots(Path(a.frames) / f"tgv_n{a.n}")
    n = s.get(0, "q").shape[0]
    h, out = np.pi / n, Path(a.out) / "taylor_green3d"
    out.mkdir(parents=True, exist_ok=True)
    for k in range(a.count):
        if a.only is not None and k not in a.only:
            continue
        time = a.end * k / (a.count - 1)
        q, w = (np.pad(s.at(time, c), 1, mode="edge") for c in "qw")
        surf = grid(q, h, (-0.5 * h,) * 3, w=w).contour([tgv_level(time)], scalars="f", method="contour")
        top = 2.5 + 11.5 * min(1.0, time / 8.0)
        if a.mesh:
            if surf.n_points:
                save(surf, HOT, (2 * tgv_level(time) ** 0.5, top), out / f"{k:04d}.ply")
            continue
        p = plotter((1000, 1000))
        if surf.n_points:
            for ex in (1, -1):
                for ey in (1, -1):
                    for ez in (1, -1):
                        m = surf.scale((ex, ey, ez), inplace=False)
                        if ex * ey * ez < 0:
                            m = m.flip_faces()
                        p.add_mesh(m, scalars="w", cmap=HOT, clim=(2 * tgv_level(time) ** 0.5, top), **STYLE)
        p.add_mesh(pv.Box((-np.pi, np.pi) * 3), style="wireframe", color="#5b6672", line_width=2)
        ang = np.radians(-58 + 40 * k / (a.count - 1))
        p.camera_position = [(15.5 * np.cos(ang), 15.5 * np.sin(ang), 8.2), (0, 0, -0.55), (0, 0, 1)]
        p.camera.view_angle = 34
        p.screenshot(out / f"{k:04d}.png")
        p.close()

def gradients(u, h):
    return [np.gradient(u[..., i], h) for i in range(3)]

def sphere_drag(a):
    s = Snapshots(Path(a.frames) / f"sphere_re{a.re}")
    D = s.meta["D"]
    h, out = 1 / D, Path(a.out) / "sphere_drag"
    out.mkdir(parents=True, exist_ok=True)
    x0, c = s.meta["cx"] / D, s.meta["c"] / D
    span = s.t[-1] - s.t[0]
    for k in range(a.count):
        if a.only is not None and k not in a.only:
            continue
        time = s.t[0] + span * k / (a.count - 1)
        u = s.at(time, "u")
        u = np.stack([zoom(gaussian_filter(u[..., c], 0.7), 2, order=3, mode="nearest", grid_mode=True) for c in range(3)], -1)
        g = gradients(u, h)
        q = -0.5 * sum(g[i][j] * g[j][i] for i in range(3) for j in range(3))
        wx = g[2][1] - g[1][2]
        X, Y, Z = np.ogrid[tuple(slice(0, m) for m in q.shape)]
        r = np.sqrt((X * h - x0) ** 2 + (Y * h - c) ** 2 + (Z * h - c) ** 2)
        q *= np.clip((r - 0.54) / 0.12, 0, 1)
        q = gaussian_filter(q, 1.0)
        surf = grid(q, h, (-x0, -c, -c), w=wx).contour([a.level], scalars="f", method="contour")
        if surf.n_points:
            surf = surf.smooth_taubin(n_iter=40, pass_band=0.03)
        if a.mesh:
            save(surf, VORT, (-1.0, 1.0), out / f"{k:04d}.ply")
            continue
        p = plotter((1800, 482))
        if surf.n_points:
            p.add_mesh(surf, scalars="w", cmap=VORT, clim=(-1.0, 1.0), **STYLE)
        p.add_mesh(pv.Sphere(radius=0.5, theta_resolution=120, phi_resolution=120), color="#c9d2dc", smooth_shading=True, specular=0.4, ambient=0.25)
        p.camera_position = [(1.2, -11.5, 4.2), (3.35, 0, -0.1), (0, 0, 1)]
        p.camera.view_angle = 13.6
        p.screenshot(out / f"{k:04d}.png")
        p.close()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", choices=("taylor_green3d", "sphere_drag"))
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=300)
    ap.add_argument("--only", type=int, nargs="*", default=None)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--re", type=int, default=300)
    ap.add_argument("--level", type=float, default=0.01)
    ap.add_argument("--end", type=float, default=15.0)
    ap.add_argument("--back", default=BACK, help="background colour")
    ap.add_argument("--mesh", action="store_true", help="write PLY surfaces instead of images")
    a = ap.parse_args()
    BACK = a.back
    globals()[a.case](a)
