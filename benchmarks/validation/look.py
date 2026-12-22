"""Shared look of the validation figures: colours, axes, colour maps, field panels."""
import cmocean
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from scipy.ndimage import map_coordinates

LIGHT = dict(name="light", surface="#ffffff", ink="#191919", soft="#666666", grid="#e4e4e4", ref="#191919", series=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
             ramp=["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#08264f"], mid="#efefef", body="#8a8a8a")
DARK = dict(name="dark", surface="#0d1117", ink="#f0f3f6", soft="#9aa4af", grid="#232b35", ref="#ffffff", series=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
            ramp=["#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd", "#f2f8ff"], mid="#0d1117", body="#5b6672")

def use(theme, size=11):
    t = {"light": LIGHT, "dark": DARK}[theme] if isinstance(theme, str) else theme
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Inter", "Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": size, "axes.labelsize": size, "axes.titlesize": size + 1.5,
        "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlepad": 9, "xtick.labelsize": size - 1.5, "ytick.labelsize": size - 1.5, "legend.fontsize": size - 1.5,
        "figure.facecolor": t["surface"], "axes.facecolor": t["surface"], "savefig.facecolor": t["surface"], "text.color": t["ink"], "axes.labelcolor": t["soft"], "axes.titlecolor": t["ink"],
        "axes.edgecolor": t["soft"], "xtick.color": t["soft"], "ytick.color": t["soft"], "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": t["grid"],
        "grid.linewidth": 0.7, "axes.axisbelow": True, "lines.linewidth": 2.0, "lines.solid_capstyle": "round", "legend.frameon": False, "legend.labelcolor": t["ink"], "mathtext.fontset": "custom",
        "mathtext.rm": "Segoe UI", "mathtext.it": "Segoe UI:italic", "mathtext.bf": "Segoe UI:bold", "mathtext.fallback": "cm", "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 3.5, "ytick.major.size": 3.5})
    return t

def marks(t, k=0, size=5.5):
    """Style of reference symbols: hollow markers in the ink colour."""
    return dict(ls="none", marker="osD^v"[k], ms=size, mfc=t["surface"], mec=t["ref"], mew=1.2, zorder=5)

def diverging(t):
    if t["name"] == "light":
        return LinearSegmentedColormap.from_list("vort_light", ["#0b2a5b", "#1b64be", "#84b9f3", "#ffffff", "#f7a78f", "#cf3a2c", "#5e0f14"])
    return LinearSegmentedColormap.from_list("vort_dark", ["#d9ecff", "#5fb0ff", "#1c5fb8", "#0d1117", "#b8391f", "#ff8a4d", "#ffe6c9"])

SPEED = cmocean.tools.crop_by_percent(cmocean.cm.ice, 4, which="min")
THERMAL = cmocean.cm.thermal

def field(ax, f, extent, cmap, lo, hi, interpolation="bilinear", **kw):
    """Image of f[x, y] with equal axes and no frame."""
    im = ax.imshow(np.asarray(f, dtype=np.float32).T, origin="lower", extent=extent, cmap=cmap, vmin=lo, vmax=hi, interpolation=interpolation, **kw)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    return im

def rim(f, extent, centre=(0.0, 0.0), r=0.60):
    """f[x, y] around a cylinder of diameter 1 for drawing: points closer than r to the centre take the value at r, because differences across the wall mean nothing."""
    f = np.array(f, dtype=np.float32)
    dx, dy = (extent[1] - extent[0]) / f.shape[0], (extent[3] - extent[2]) / f.shape[1]
    ci, cj = (centre[0] - extent[0]) / dx - 0.5, (centre[1] - extent[2]) / dy - 0.5
    i, j = np.mgrid[int(ci - r / dx) - 1:int(ci + r / dx) + 3, int(cj - r / dy) - 1:int(cj + r / dy) + 3]
    x, y = (i - ci) * dx, (j - cj) * dy
    d = np.hypot(x, y)
    k = (d < r) & (d > 1e-9)
    f[i[k], j[k]] = map_coordinates(f, (ci + x[k] / d[k] * r / dx, cj + y[k] / d[k] * r / dy), order=1)
    return f

class Levels:
    """Field on nested refined patches with the grid of every level on top: `every` = 1 draws all cells, 10 every tenth line. Lengths in cylinder diameters from the cylinder centre."""

    def __init__(self, ax, z, cmap, lo, hi, every, ink, alpha=0.4, lw=0.5, frame=1.8):
        self.box, self.im = [], []
        D, c = float(z["D"]), (float(z["cx"]), float(z["cy"]))
        for k, (dx, o) in enumerate(zip(z["dx"], z["origin"])):
            n, x = z[f"w{k}"].shape[1:], [(o[i] - 0.5 * dx - c[i]) / D for i in (0, 1)]
            h = float(dx) / D
            e = (x[0], x[0] + n[0] * h, x[1], x[1] + n[1] * h)
            self.box.append(e)
            self.im.append(field(ax, np.zeros(n), e, cmap, lo, hi, zorder=1 + k))
            v, w = (x[i] + h * np.arange(0, n[i] + 1, every) for i in (0, 1))
            lines = [((a, e[2]), (a, e[3])) for a in v] + [((e[0], b), (e[1], b)) for b in w]
            ax.add_collection(LineCollection(lines, colors=ink, linewidths=lw, alpha=alpha, zorder=1.3 + k))
            if k:
                ax.add_patch(plt.Rectangle((e[0], e[2]), e[1] - e[0], e[3] - e[2], fill=False, ec=ink, lw=frame, zorder=1.6 + k))

    def show(self, z, j):
        for k, im in enumerate(self.im):
            w = z[f"w{k}"][j].astype(np.float32) if k + 1 < len(self.im) else rim(z[f"w{k}"][j], self.box[k])
            im.set_data(w.T)

def bar(fig, im, ax, label, t, **kw):
    kw = {**dict(shrink=0.62, aspect=28, pad=0.02), **kw}
    cb = fig.colorbar(im, ax=ax, **kw)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, colors=t["soft"], labelsize=matplotlib.rcParams["xtick.labelsize"] - 0.5)
    cb.set_label(label, color=t["soft"], fontsize=matplotlib.rcParams["xtick.labelsize"])
    return cb

def panel(ax, text):
    ax.set_title(text)

def picture_on(path, back):
    """Image file as RGB; transparent parts show the background colour."""
    im = plt.imread(path)
    return im[..., :3] if im.shape[2] == 3 else np.clip(im[..., :3] * im[..., 3:] + np.array(to_rgb(back)) * (1 - im[..., 3:]), 0, 1)
