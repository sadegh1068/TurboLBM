"""Animated versions of the validation figures: one clip per case (field and comparison with the reference data), joined to one film.

python video.py --results DIR --frames DIR --out DIR [--only case,case] [--still 0.7]
python video.py --out DIR --join FILM.mp4 [--only title,step,score] [--size 28]
"""
import argparse
import csv
import fnmatch
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import map_coordinates

import compare
from compare import RT_SOURCES, pick, ref, res, shifted_time
from look import DARK, SPEED, THERMAL, Levels, diverging, field, marks, picture_on, use, rim

W, H, FPS = 1920, 1080, 30
FRAMES = RENDERS = None
T = DARK
BLUE, ORANGE, AQUA = DARK["series"][:3]
VORT = diverging(DARK)

def ease(s, a=0.0, b=1.0):
    """Smooth 0 to 1 ramp of s between a and b."""
    x = min(1.0, max(0.0, (s - a) / (b - a)))
    return x * x * (3 - 2 * x)

def load(name):
    return np.load(Path(FRAMES) / (name + ".npz"))

class Clip:
    """Page of one case: number, title, setup line, axes, reference line, and a result line that appears near the end."""
    seconds = 9.0

    def __init__(self, number, title, setup, reference, result):
        self.fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
        text = self.fig.text
        text(0.032, 0.925, f"{number:02d}", color=BLUE, fontsize=30, weight="bold", va="baseline")
        text(0.066, 0.925, title, color=T["ink"], fontsize=30, weight="semibold", va="baseline")
        text(0.0665, 0.886, setup, color=T["soft"], fontsize=16.5, va="baseline")
        text(0.968, 0.925, "TurboLBM", color=T["ink"], fontsize=19, weight="semibold", ha="right", va="baseline")
        text(0.968, 0.892, "validation suite", color=T["soft"], fontsize=14, ha="right", va="baseline")
        text(0.032, 0.0135, "Reference:  " + reference, color=T["soft"], fontsize=15, va="baseline")
        self.fig.add_artist(plt.Line2D([0.032, 0.968], [0.0765, 0.0765], color=T["grid"], lw=1.2))
        self.result = text(0.032, 0.0435, result, color=T["ink"], fontsize=20, weight="semibold", va="baseline", alpha=0.0)
        self.draw = []

    def axes(self, x, y, w, h, **kw):
        ax = self.fig.add_axes([x, y, w, h])
        if kw:
            ax.set(**kw)
        return ax

    def image(self, x, y, w, h):
        ax = self.fig.add_axes([x, y, w, h])
        ax.set_axis_off()
        return ax

    def clock(self, ax, fmt, x=0.02, y=0.965):
        """Time label inside an image."""
        t = ax.text(x, y, "", transform=ax.transAxes, color="#ffffff", fontsize=17, va="top", ha="left", zorder=20, bbox=dict(boxstyle="round,pad=0.35", fc="#0d1117", ec="none", alpha=0.62))
        return lambda *v: t.set_text(fmt.format(*v))

    def clock_above(self, fmt, x):
        """Time label on the setup line, right-aligned at x."""
        t = self.fig.text(x, 0.886, "", color=T["ink"], fontsize=17, ha="right", va="baseline")
        return lambda *v: t.set_text(fmt.format(*v))

    def key(self, cmap, label, lo, hi):
        """Colour key at the right end of the setup line."""
        ax = self.fig.add_axes([0.735, 0.8835, 0.115, 0.014])
        ax.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=cmap, extent=(0, 1, 0, 1))
        ax.set_axis_off()
        for u, ha, v in ((-0.04, "right", lo), (1.04, "left", hi)):
            ax.text(u, 0.4, v, transform=ax.transAxes, color=T["soft"], fontsize=15, ha=ha, va="center")
        ax.text(0.5, 1.55, label, transform=ax.transAxes, color=T["soft"], fontsize=15, ha="center", va="bottom")

    def update(self, s):
        self.result.set_alpha(ease(s, 0.50, 0.58))
        for f in self.draw:
            f(s)

    def frame(self, s):
        self.update(s)
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3]

def encoder(path, crf=15):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
           "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-vf", "scale=out_color_matrix=bt709", "-movflags", "+faststart", str(path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)

def render(clip, path, hold=1.2, fade=9):
    """Play the clip (s from 0 to 1), hold the last frame, fade in and out of the background."""
    n, bg = int(clip.seconds * FPS), np.array(matplotlib.colors.to_rgb(T["surface"])) * 255
    p, last = encoder(path), None
    total = n + int(hold * FPS)
    for k in range(total):
        if k < n:
            last = clip.frame(k / (n - 1)).copy()
        a = min(1.0, (k + 1) / fade, (total - k) / fade)
        p.stdin.write((last if a >= 1 else (last * a + bg * (1 - a)).astype(np.uint8)).tobytes())
    p.stdin.close()
    p.wait()

def join(clips, path, megabytes):
    """One film of the given size from rendered clips (two-pass H.264)."""
    names = Path(path).with_suffix(".txt")
    names.write_text("".join(f"file '{Path(c).resolve().as_posix()}'\n" for c in clips), encoding="utf-8")
    length = sum(float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(c)])) for c in clips)
    log = str(Path(path).with_suffix(""))
    base = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(names), "-an", "-c:v", "libx264", "-preset", "slower", "-b:v", str(int(megabytes * 8 * 2 ** 20 / length * 0.985)),
            "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-passlogfile", log]
    subprocess.run([*base, "-pass", "1", "-f", "null", "-"], check=True)
    subprocess.run([*base, "-pass", "2", "-movflags", "+faststart", str(path)], check=True)
    for f in (names, *Path(path).parent.glob(Path(log).name + "-0.log*")):
        f.unlink()
    print(f"{path}: {length:.0f} s, {Path(path).stat().st_size / 2 ** 20:.1f} MiB")

class Trails:
    """Short bright trails of tracer particles in a steady velocity field u[x, y, 2] (cells per unit time), drawn as an image of the field's size times `scale`."""

    def __init__(self, u, solid, count, dt, scale=1, decay=0.90, seed=1):
        self.u, self.solid, self.dt, self.scale, self.decay = u, solid, dt, scale, decay
        self.rng, self.n = np.random.default_rng(seed), count
        self.p = self.new(count)
        self.age = self.rng.integers(0, 160, count)
        self.img = np.zeros((u.shape[0] * scale, u.shape[1] * scale), np.float32)
        for _ in range(40):
            self.step()

    def new(self, n):
        p = self.rng.random((n, 2)) * (np.array(self.u.shape[:2]) - 1)
        return p

    def vel(self, p):
        return np.stack([map_coordinates(self.u[..., c], p.T, order=1, mode="nearest") for c in range(2)], 1)

    def step(self, sub=4):
        self.img *= self.decay
        for _ in range(sub):
            h = self.dt / sub
            self.p = self.p + h * self.vel(self.p + 0.5 * h * self.vel(self.p))
            i = np.round(self.p * self.scale).astype(int)
            ok = (i[:, 0] >= 0) & (i[:, 0] < self.img.shape[0]) & (i[:, 1] >= 0) & (i[:, 1] < self.img.shape[1])
            np.maximum.at(self.img, (i[ok, 0], i[ok, 1]), 1.0)
        self.age += 1
        c = np.clip(np.round(self.p).astype(int), 0, np.array(self.u.shape[:2]) - 1)
        dead = (self.p[:, 0] < 0) | (self.p[:, 0] > self.u.shape[0] - 1) | self.solid[c[:, 0], c[:, 1]] | (self.age > 160)
        self.p[dead], self.age[dead] = self.new(int(dead.sum())), 0
        return self.img

def psi(u):
    return np.cumsum(u[..., 0], axis=1) - 0.5 * u[..., 0]

def reveal(line, x, y):
    """Draw a line up to the abscissa value xs."""
    x, y = np.asarray(x), np.asarray(y)
    def f(xs):
        k = x <= xs
        line.set_data(x[k], y[k])
    return f

def nearest(t, v):
    return int(np.argmin(np.abs(t - v)))

def cavity2d(number):
    z = load("cavity2d_re5000")
    t, U = z["t"], z["u"]
    N, gu, gv = U.shape[1], ref("ghia1982_u"), ref("ghia1982_v")
    c = Clip(number, "Lid-driven cavity", "Re = 5000,  512 × 512 cells,  D2Q9, started from rest", "Ghia, Ghia & Shin, J. Comput. Phys. 48 (1982);  Erturk, Corke & Gökçöl, Int. J. Numer. Methods Fluids 48 (2005)", "rms difference from Erturk et al.: 0.3 % of the lid velocity")
    ax = c.image(0.032, 0.105, 0.425, 0.7556)
    im = field(ax, np.zeros((N, N)), (0, 1, 0, 1), SPEED, 0, 0.75)
    tick, s = c.clock_above("t U / L = {:.0f}", 0.457), (np.arange(N) + 0.5) / N
    c.key(SPEED, r"speed $/\,U$", "0", "0.75")
    a = c.axes(0.545, 0.545, 0.42, 0.28, xlim=(0, 1), ylim=(-0.55, 1.05), xlabel=r"$y\,/\,L$", title="Velocity along the lid direction, on the vertical centre line")
    b = c.axes(0.545, 0.145, 0.42, 0.29, xlim=(0, 1), ylim=(-0.65, 0.55), xlabel=r"$x\,/\,L$", title="Vertical velocity, on the horizontal centre line")
    a.set_ylabel(r"$u\,/\,U$"), b.set_ylabel(r"$v\,/\,U$")
    la, = a.plot([], [], color=BLUE, lw=3.4, label="TurboLBM")
    lb_, = b.plot([], [], color=BLUE, lw=3.4)
    eu, ev = ref("erturk2005_u"), ref("erturk2005_v")
    a.plot(gu["y"], gu["Re5000"], **marks(T, 0, 9), label="Ghia et al. 1982")
    a.plot(eu["y"], eu["Re5000"], **marks(T, 2, 7.5), label="Erturk et al. 2005")
    b.plot(gv["x"], gv["Re5000"], **marks(T, 0, 9))
    b.plot(ev["x"], ev["Re5000"], **marks(T, 2, 7.5))
    a.legend(loc="upper left", bbox_to_anchor=(0.08, 1.0))
    keep = [None]
    def f(q):
        k = min(len(t) - 1, int(round(q * 1.06 * (len(t) - 1))))
        u = U[k].astype(np.float32)
        im.set_data(np.hypot(u[..., 0], u[..., 1]).T)
        if keep[0] is not None:
            keep[0].remove()
        p = psi(u.astype(np.float64)) / N
        keep[0] = ax.contour(s, s, p.T, levels=np.r_[np.linspace(-0.118, -0.006, 11), 1e-5, 1e-4, 5e-4, 1.5e-3, 2.5e-3], colors="#ffffff", linewidths=0.9, linestyles="solid", alpha=0.55)
        la.set_data(np.r_[0, s, 1], np.r_[0, 0.5 * (u[N // 2 - 1, :, 0] + u[N // 2, :, 0]), 1])
        lb_.set_data(np.r_[0, s, 1], np.r_[0, 0.5 * (u[:, N // 2 - 1, 1] + u[:, N // 2, 1]), 0])
        tick(t[k])
    c.draw.append(f)
    return c

def step(number):
    c = Clip(number, "Flow over a backward-facing step", "expansion ratio 2,  64 cells per step height,  D2Q9,  tracer particles in the steady flow", "Erturk, Comput. Fluids 37 (2008);  Armaly et al., J. Fluid Mech. 127 (1983)", "")
    d, e, m = res("step_lengths"), ref("erturk2008_bfs"), ref("armaly1983_x1")
    dev = [100 * abs(pick(d, q + "_over_h", Re=R) / pick(e, q, Re=R, expansion_ratio=2.0) - 1) for R in d["Re"] for q in ("X1", "X2", "X3")]
    c.result.set_text(f"all separation and reattachment lengths within {np.nanmax(dev):.1f} % of Erturk")
    c.key(SPEED, r"speed $/$ mean inflow speed", "0", "1.75")
    tr = []
    for k, Re in enumerate((100, 400, 800)):
        z = load(f"step_steady_re{Re}")
        h, inlet = int(z["h"]), int(z["inlet"])
        u = z["u"][inlet - 2 * h:inlet + 22 * h, 1:-1].astype(np.float32)
        u[:2 * h + 1, :h] = 0.0
        ax = c.image(0.032, 0.705 - 0.155 * k, 0.936, 0.1387)
        field(ax, np.hypot(u[..., 0], u[..., 1]), (-2, 22, 0, 2), SPEED, 0, 1.75)
        solid = np.zeros(u.shape[:2], bool)
        solid[:2 * h + 1, :h] = True
        q = Trails(u, solid, 1500, dt=6.5, decay=0.92, seed=k)
        cm = LinearSegmentedColormap.from_list("tr", [(1, 1, 1, 0), (1, 1, 1, 0.85)])
        im = ax.imshow(q.img.T, origin="lower", extent=(-2, 22, 0, 2), cmap=cm, vmin=0, vmax=1, interpolation="bilinear", aspect="auto")
        ax.add_patch(plt.Rectangle((-2, 0), 2 + 0.5 / h, 1, color=T["body"], lw=0, zorder=6))
        ax.set(xlim=(-2, 22), ylim=(0, 2))
        ax.text(-1.0, 0.5, f"Re = {Re}", color="#ffffff", fontsize=17, weight="semibold", ha="center", va="center", zorder=8)
        for q_, y, col in (("X1", 0.0, BLUE), ("X2", 2.0, ORANGE), ("X3", 2.0, AQUA)):
            x = pick(d, q_ + "_over_h", Re=Re)
            if np.isfinite(x):
                ax.plot([x], [0.15 if y == 0 else 1.85], marker="v" if y == 0 else "^", ms=15, color=col, mec="#ffffff", mew=1.4, zorder=9)
        tr.append((q, im))
    a = c.axes(0.075, 0.15, 0.40, 0.20, xlim=(70, 830), ylim=(0, 16), xlabel="Re", title="Lower wall: reattachment (experiment is 3D above Re = 400)")
    b = c.axes(0.56, 0.15, 0.40, 0.20, xlim=(370, 830), ylim=(5, 23), xlabel="Re", title="Upper wall: separation and reattachment")
    a.set_ylabel(r"$X_1\,/\,h$"), b.set_ylabel(r"$X\,/\,h$")
    r = np.array(e["expansion_ratio"]) == 2.0
    lines = []
    for ax, q_, col in ((a, "X1", BLUE), (b, "X2", ORANGE), (b, "X3", AQUA)):
        l, = ax.plot([], [], color=col, lw=3.4, label={"X1": "TurboLBM", "X2": "separation", "X3": "reattachment"}[q_])
        x, y = d["Re"], d[q_ + "_over_h"]
        ok = np.isfinite(y)
        xi = np.linspace(x[ok][0], x[ok][-1], 400)
        lines.append(reveal(l, xi, np.interp(xi, x[ok], y[ok])))
        k = r & (e["Re"] <= 800)
        ax.plot(e["Re"][k], e[q_][k], **{**marks(T, 0, 9), "mec": T["ref"]}, label="Erturk 2008" if ax is a else None)
    ok = m["Re"] <= 800
    a.plot(m["Re"][ok], m[[k for k in m if k != "Re"][0]][ok], ls="none", marker="x", ms=8, mew=1.8, color=T["soft"], label="Armaly et al., experiment")
    a.legend(loc="lower right")
    b.legend(loc="upper left")
    def f(s):
        for q, im in tr:
            im.set_data(q.step().T)
        for l in lines:
            l(80 + 760 * ease(s, 0.05, 0.75))
    c.draw.append(f)
    return c

def rising_bubble(number):
    c = Clip(number, "Rising bubble", "phase field,  512 cells per width,  density ratio 10 (left) and 1000 (right),  units of the benchmark", "Hysing et al., Int. J. Numer. Methods Fluids 60 (2009), three independent codes", "")
    c.key(SPEED, "speed", "0", "0.45")
    late, peak = [], []
    parts = []
    for k, case in enumerate((1, 2)):
        z = load(f"bubble_case{case}")
        N = int(z["N"])
        tall = 0.7556 * H / (0.2475 * W)
        top = int(tall * N)
        ax = c.image(0.032 + 0.258 * k, 0.105, 0.2475, 0.7556)
        P, U, t = z["phi"], z["u"], z["t"]
        im = field(ax, np.zeros((N, top)), (0, 1, 0, tall), SPEED, 0, 0.45)
        im.set_extent((0, 1, 0, tall))
        ax.set_aspect("auto")
        s = (np.arange(top) + 0.5) / N
        parts.append((P, U, t, ax, im, s, c.clock(ax, f"case {case}   t = " + "{:.2f}"), [None], N, top))
    rows = []
    for j, (q, r, name, lim) in enumerate((("v_c", "Vc", "Rise velocity", (0, 0.29)), ("circularity", "circularity", "Circularity", (0.42, 1.05)))):
        a = c.axes(0.615, 0.545 - 0.40 * j, 0.35, 0.28 if j == 0 else 0.29, xlim=(0, 3), ylim=lim, xlabel="time", title=name)
        for i, case in enumerate((1, 2)):
            for g, grp in enumerate(("TP2D", "FreeLIFE", "MooNMD")):
                h = ref(f"hysing2009_case{case}_group{g + 1}")
                a.plot(h["t"], h[r], color="#ffffff", lw=1.5, ls=["-", (0, (5, 3)), (0, (1, 2))][g], alpha=0.9, zorder=6, label=f"{grp}" if i == 0 and j == 0 else None)
            d = res(f"rising_bubble_case{case}_n512")
            l, = a.plot([], [], color=[BLUE, ORANGE][i], lw=6, alpha=0.9, zorder=3, label=f"TurboLBM, case {case}" if j == 0 else None)
            rows.append(reveal(l, d["t"], d[q]))
            if j == 0:
                runs = [ref(f"hysing2009_case{case}_group{g + 1}") for g in range(3)]
                late.append([100 * (d[q][-1] / h[r][-1] - 1) for h in runs])
                peak.append(100 * (d[q].max() / np.mean([h[r].max() for h in runs]) - 1))
        if j == 0:
            a.legend(loc="lower right", ncol=2)
    c.result.set_text(f"peak rise velocity {peak[0]:+.1f} % (case 1) and {peak[1]:+.1f} % (case 2) from the mean of the codes;  case 2 is {-max(late[1]):.0f} to {-min(late[1]):.0f} % slower than the codes at t = 3".replace("-", "−"))
    def f(s):
        now = 3.0 * min(1.0, s * 1.05)
        for P, U, t, ax, im, y, tick, keep, N, top in parts:
            k = nearest(t, now)
            u = U[k, :, :top].astype(np.float32)
            im.set_data(np.hypot(u[..., 0], u[..., 1]).T)
            if keep[0] is not None:
                keep[0].remove()
            keep[0] = ax.contour((np.arange(N) + 0.5) / N, y, P[k, :, :top].astype(np.float32).T, levels=[0.5], colors=[ORANGE], linewidths=3)
            tick(t[k])
        for l in rows:
            l(now)
    c.draw.append(f)
    return c

def cylinder_channel(number):
    z, h, r, d = load("cylinder_2d2"), res("cylinder_2d2_history"), ref("schaefer1996_2d"), res("cylinder_channel")
    t, w, D, cx, cy = z["t"], z["w"], float(z["D"]), float(z["cx"]), float(z["cy"])
    c = Clip(number, "Cylinder in a channel", f"Schäfer–Turek case 2D-2,  Re = 100,  {D:.0f} cells per diameter,  D2Q9", "Schäfer & Turek, Notes Numer. Fluid Mech. 52 (1996), reference intervals", "")
    q = {k: pick(d, "value", case="2D-2", quantity=k, D_cells=D) for k in ("cD_max", "cL_max", "St")}
    c.result.set_text(f"max drag {q['cD_max']:.3f} (3.22 to 3.24),  max lift {q['cL_max']:.3f} (0.99 to 1.01),  St {q['St']:.4f} (0.295 to 0.305)")
    ax = c.image(0.032, 0.525, 0.936, 0.335)
    ext = (-cx / D, (w.shape[1] * 2 - cx) / D, -cy / D, (w.shape[2] * 2 - cy) / D)
    im = field(ax, w[0].astype(np.float32), ext, VORT, -11, 11)
    ax.set_aspect("auto")
    ax.set_xlim(ext[0], ext[0] + (ext[3] - ext[2]) * 0.936 * W / (0.335 * H))
    ax.add_patch(plt.Circle((0, 0), 0.505, color=T["body"], lw=0, zorder=6))
    c.key(VORT, r"vorticity $\omega D / \bar U$", "−11", "11")
    end, span, lines = t[-1], 12.0, []
    for k, (col, name, lab, lim) in enumerate((("cD", "cDmax", "Drag coefficient", None), ("cL", "cLmax", "Lift coefficient", (-1.35, 1.75)))):
        near = h[col][h["t_U_over_D"] > end - span]
        lim = lim or (near.min() - 0.45 * np.ptp(near), near.max() + 0.12 * np.ptp(near))
        a = c.axes(0.075 + 0.48 * k, 0.165, 0.405, 0.255, xlim=(0, span), ylim=lim, xlabel=r"$t\,\bar U\,/\,D$", title=lab)
        lo, hi = (pick(r, v, case="2D-2", quantity=name, source="SchaeferTurek1996 bounds") for v in ("lower", "upper"))
        a.axhspan(lo, hi, color="#ffffff", alpha=0.34, lw=0, label="reference interval of the maximum")
        l, = a.plot([], [], color=BLUE, lw=3.2, label="TurboLBM")
        dot, = a.plot([], [], "o", ms=11, color=BLUE, mec="#ffffff", mew=1.6, zorder=8)
        lines.append((reveal(l, h["t_U_over_D"] - end + span, h[col]), dot, h["t_U_over_D"] - end + span, h[col]))
        if k == 0:
            a.legend(loc="lower right", ncol=2)
        else:
            a.legend(loc="upper right", ncol=2)
    def f(s):
        now = span * min(1.0, s * 1.03)
        im.set_data(rim(w[nearest(t, end - span + now)], ext).T)
        for l, dot, x, y in lines:
            l(now)
            dot.set_data([now], [np.interp(now, x, y)])
    c.draw.append(f)
    return c

def cylinder_free(number):
    z, d, r = load("cylinder_free_re100"), res("cylinder_free"), ref("cylinder_free")
    t, w = z["t"], z["w"]
    c = Clip(number, "Vortex street behind a cylinder", "Re = 100 (film) and Re = 20 to 180 (curves),  40 cells per diameter,  D2Q9", "Williamson, J. Fluid Mech. 206 (1989);  Park, Kwon & Choi, KSME Int. J. 12 (1998);  Henderson, Phys. Fluids 7 (1995)", "")
    park = np.array(r["source"]) == "Park1998"
    e = [100 * (pick(d, "St", Re=R) / np.interp(R, *compare.williamson(r)) - 1) for R in d["Re"][np.isfinite(d["St"])]]
    g = [100 * (pick(d, "cD_mean", Re=R) / pick(r, "Cd_mean", source="Park1998", Re=R) - 1) for R in d["Re"] if R in r["Re"][park]]
    c.result.set_text(f"Strouhal number {min(e):.1f} to {max(e):.1f} % above the experiment;  drag {min(g):.1f} to {max(g):.1f} % above Park et al.")
    ax = c.image(0.032, 0.46, 0.936, 0.405)
    im = field(ax, w[0].astype(np.float32), (-4, 28, -9, 9), VORT, -2.2, 2.2)
    ax.set_aspect("auto")
    ax.set(xlim=(-3, 28), ylim=(-3.773, 3.773))
    ax.add_patch(plt.Circle((0, 0), 0.505, color=T["body"], lw=0, zorder=6))
    c.key(VORT, r"vorticity $\omega D / U$", "−2.2", "2.2")
    src, typ, rows = np.array(r["source"]), np.array(r["type"]), []
    tab, park, hend = (src == "Williamson1989") & np.array(["table" in v for v in typ]), src == "Park1998", src == "Henderson1995"
    for k, (q, col, ti, lim) in enumerate((("St", "St", "Strouhal number", (0.1, 0.2)), ("cD_mean", "Cd_mean", "Mean drag coefficient", (1.2, 2.15)), ("cL_rms", "Cl_rms_derived", "Lift coefficient, rms", (0, 0.5)))):
        a = c.axes(0.065 + 0.32 * k, 0.15, 0.263, 0.235, xlim=(15 if k == 1 else 42, 188), ylim=lim, xlabel="Re", title=ti)
        if k == 0:
            a.plot(r["Re"][tab], r["St"][tab], ls="none", marker="o", ms=5.5, mfc="none", mec=T["soft"], mew=1.4, label="Williamson, experiment")
        if k == 1:
            a.plot(r["Re"][hend], r[col][hend], color="#ffffff", lw=1.5, ls=(0, (5, 3)), label="Henderson, fit")
        a.plot(r["Re"][park], r[col][park], **marks(T, 1, 8.5), label="Park et al.")
        ok = np.isfinite(d[q])
        x = np.linspace(d["Re"][ok][0], d["Re"][ok][-1], 300)
        l, = a.plot([], [], color=BLUE, lw=3.4, label="TurboLBM", zorder=3)
        n, = a.plot([], [], "o", color=BLUE, ms=6.5, zorder=4)
        rows += [(reveal(l, x, PchipInterpolator(np.log(d["Re"][ok]), d[q][ok])(np.log(x))), x), (reveal(n, d["Re"][ok], d[q][ok]), x)]
        a.legend(loc="upper right" if k == 1 else "lower right")
    def f(s):
        im.set_data(rim(w[int(s * (len(t) - 1)) % len(t)], (-4, 28, -9, 9)).T)
        for l, x in rows:
            l(x[0] + (x[-1] - x[0]) * ease(s, 0.08, 0.7))
    c.draw.append(f)
    return c

def cylinder_oscillating(number):
    z, p, m = load("cylinder_oscillating"), compare.oscillating_profiles(), ref("dutsch1998_profiles_measured")
    fo, r = res("cylinder_oscillating_force"), ref("dutsch1998_force")
    t, w, D, A = z["t"], z["w"], float(z["D"]), float(z["A"])
    c = Clip(number, "Oscillating cylinder", f"cylinder moving in fluid at rest,  Re = 100,  KC = 5,  {D:.0f} cells per diameter,  moving-wall bounce-back", "Dütsch, Durst, Becker & Lienhart, J. Fluid Mech. 360 (1998), experiment (LDA) and computation", "")
    q, e = res("cylinder_oscillating"), ref("dutsch1998_coeffs")
    rms_ = compare.oscillating_rms()
    c.result.set_text(f"drag coefficient {pick(q, 'value', quantity='cd'):.2f} (paper: {pick(e, 'cd', set='C'):.2f});  profiles of u {100 * rms_[0]:.1f} % rms from the measurement (the paper's own computation: {100 * rms_[1]:.1f} %)")
    c.key(VORT, r"vorticity $\omega D / U_m$", "−13", "13")
    ax = c.image(0.032, 0.105, 0.445, 0.7556)
    im = field(ax, w[0].astype(np.float32), (-4, 4, -3, 3), VORT, -13, 13)
    ax.set_aspect("auto")
    ax.set(xlim=(-2.2, 2.2), ylim=(-2.1, 2.1))
    body = ax.add_patch(plt.Circle((0, 0), 0.505, color=T["body"], lw=0, zorder=6))
    tick = c.clock(ax, "phase {:.0f}°")
    phases, cols, rows = (180, 210, 330), (ORANGE, AQUA, T["series"][6]), []
    for x in (-0.6, 0.6, 1.2):
        ax.axvline(x, color="#ffffff", lw=1, ls=(0, (4, 4)), alpha=0.35)
    a = c.axes(0.56, 0.595, 0.405, 0.23, xlim=(0, 360), ylim=(-5, 6.4), title=r"In-line force $2F\,/\,(\rho U_m^2 D)$ over one period", xlabel="phase (degrees)")
    a.set_xticks([0, 90, 180, 270, 360])
    l, = a.plot([], [], color=BLUE, lw=3.4, label="TurboLBM")
    force = reveal(l, 360 * fo["t_over_T"], 2 * fo["Fx_over_rho_D_Um2"])
    a.plot(360 * r["t_over_T"][::2], r["CF_setC"][::2], **marks(T, 0, 6.5), label="paper, computed")
    a.plot([], [], **marks(T, 1, 7), label="paper, measured (below)")
    a.legend(loc="upper left", ncol=3, columnspacing=1.2, frameon=True, framealpha=1, facecolor=T["surface"], edgecolor="none")
    for k, x in enumerate((-0.6, 0.6, 1.2)):
        b = c.axes(0.56 + 0.139 * k, 0.145, 0.125, 0.33, xlim=(-1.3, 1.3), ylim=(-1.4, 1.4), xlabel=r"$u\,/\,U_m$", title=f"x = {x:g} D".replace("-", "−"))
        if k:
            b.set_yticklabels([])
        else:
            b.set_ylabel(r"$y\,/\,D$")
        for ph, col in zip(phases, cols):
            i, j = ((q["phase_deg"] == ph) & (np.abs(q["x_over_D"] - x) < 1e-3) for q in (p, m))
            n, = b.plot(p["u_over_Um"][i], p["y_over_D"][i], color=col, lw=3, alpha=0, label=f"{ph}°")
            o, = b.plot(m["u_over_Umax"][j], m["y_over_D"][j], **{**marks(T, 1, 5.5), "mec": col}, alpha=0)
            rows.append((ph, n, o))
        for ph, col, y in zip(phases, cols, (0.95, 0.87, 0.79)):
            if k == 2:
                b.text(0.05, y, f"{ph}°", transform=b.transAxes, color=T["ink"], fontsize=13, va="top", ha="left", bbox=dict(fc=T["surface"], ec="none", pad=1))
                b.plot([0.27, 0.36], [y - 0.03] * 2, transform=b.transAxes, color=col, lw=4)
    for ph, col in zip(phases, cols):
        a.axvline(ph, color=col, lw=2, ls=(0, (4, 3)), zorder=1)
    half = len(t) // 2
    def f(s):
        k = min(len(t) - 1, int(s * 1.0 * (len(t) - 1)))
        turn = 360 * (t[k] - t[0] + (t[1] - t[0]))
        phase = 360 * (t[k] % 1)
        body.center = (-A / D * np.sin(2 * np.pi * t[k]), 0)
        im.set_data(rim(w[k], (-4, 4, -3, 3), body.center).T)
        tick(phase)
        force(min(360, turn))
        for ph, n, o in rows:
            v = float(np.clip((turn - ph) / 12, 0, 1))
            n.set_alpha(v), o.set_alpha(v)
    c.draw.append(f)
    return c

def dipole_wall(number):
    c = Clip(number, "Vortex dipole hitting a wall", "Re = 5000 (film), 625 to 5000 (curves),  2048² cells,  no-slip walls,  units: half width and rms velocity", "Clercx & Bruneau, Comput. Fluids 35 (2006), spectral method", "")
    z, r, g, d = load("dipole_re5000"), ref("clercx2006_maxima"), ref("clercx2006_global"), res("dipole_wall")
    e = [100 * abs(pick(d, "Omega1", Re=R) / pick(r, "Omega1", Re=R, method="SM") - 1) for R in (625, 1250, 2500, 5000)]
    p = [100 * abs(np.interp(v, res(f"dipole_wall_re{R:g}")["t"], res(f"dipole_wall_re{R:g}")["E"]) / w - 1) for R, v, w in zip(g["Re"], g["t"], g["E_SM"])]
    c.result.set_text(f"energy within {np.ceil(100 * max(p)) / 100:.2f} % and first enstrophy peak within {max(e):.1f} % at all four Re")
    c.key(VORT, "vorticity", "−230", "230")
    t, w = z["t"], z["w"]
    ax = c.image(0.032, 0.105, 0.425, 0.7556)
    im = field(ax, w[0].astype(np.float32), (-1, 1, -1, 1), VORT, -230, 230)
    ax.set_aspect("auto")
    ax.set(xlim=(-0.2, 1.0), ylim=(-0.6, 0.6))
    ax.plot([1, 1], [-0.6, 0.6], color=T["body"], lw=8, zorder=6)
    tick = c.clock(ax, "t = {:.2f}")
    a = c.axes(0.545, 0.545, 0.42, 0.28, xlim=(0, 1.0), ylim=(0.5, 2.08), xlabel="time", title="Kinetic energy")
    b = c.axes(0.545, 0.145, 0.42, 0.29, xlim=(0, 1.0), ylim=(120, 9000), xlabel="time", title="Enstrophy")
    b.set_yscale("log")
    b.set_yticks([200, 500, 1000, 2000, 5000], ["200", "500", "1000", "2000", "5000"])
    b.minorticks_off()
    rows = []
    for k, Re in enumerate((625, 1250, 2500, 5000)):
        h, col, s = res(f"dipole_wall_re{Re}"), T["ramp"][k], g["Re"] == Re
        for ax_, q, n in ((a, "E", "E_SM"), (b, "Omega", "Omega_SM")):
            l, = ax_.plot([], [], color=col, lw=3.2, label=f"Re {Re}" if ax_ is b else None)
            rows.append(reveal(l, h["t"], h[q]))
            ax_.plot(g["t"][s], g[n][s], **{**marks(T, 0, 8), "mec": T["ref"]})
        for q in "12":
            b.plot(pick(r, f"t{q}_Omega", Re=Re, method="SM"), pick(r, f"Omega{q}", Re=Re, method="SM"), **marks(T, 0, 8))
    a.plot([], [], **marks(T, 0, 8), label="Clercx & Bruneau 2006")
    a.legend(loc="upper right")
    b.legend(loc="lower left", ncol=2)
    def f(s):
        now = min(1.0, 1.04 * s)
        k = nearest(t, now)
        im.set_data(w[k].astype(np.float32).T)
        tick(t[k])
        for l in rows:
            l(now)
    c.draw.append(f)
    return c

def natural_convection(number):
    c = Clip(number, "Natural convection in a heated cavity", "Ra = 10⁸ (film) and Ra = 10³ to 10⁸ (curves),  Pr = 0.71,  left wall hot, right wall cold,  D2Q9 + D2Q5", "de Vahl Davis, Int. J. Numer. Methods Fluids 3 (1983);  Le Quéré, Comput. Fluids 20 (1991)", "")
    z, d, r = load("natconv_ra1e+08"), res("natural_convection"), ref("natconv")
    lq, dv = (np.array([s == n for s in r["source"]]) for n in ("LeQuere1991", "deVahlDavis1983"))
    v = pick(d, "Nu_mean", Ra=1e8), pick(r, "Nu_half", source="LeQuere1991", Ra=1e8)
    e = 100 * (pick(d, "u_max", Ra=1e8) / pick(r, "u_max", source="LeQuere1991", Ra=1e8) - 1)
    c.result.set_text(f"at Ra = 10⁸:  Nu {v[0]:.2f}, reference {v[1]:.2f};  horizontal velocity {e:+.0f} %, not converged".replace(" -", " −"))
    c.key(THERMAL, r"temperature $(T - T_0)/\Delta T$", "−0.5", "0.5")
    t, F = z["t"], z["T"]
    ax = c.image(0.032, 0.105, 0.425, 0.7556)
    im = field(ax, F[0].astype(np.float32), (0, 1, 0, 1), THERMAL, -0.5, 0.5)
    tick = c.clock(ax, "{:.0f} free-fall times")
    a = c.axes(0.555, 0.545, 0.41, 0.28, xlabel="Ra", title="Mean Nusselt number", xlim=(600, 1.8e8), ylim=(0.8, 50))
    b = c.axes(0.555, 0.145, 0.41, 0.29, xlabel="Ra", title=r"Peak velocities $/\,(\alpha/L)$", xlim=(600, 1.8e8), ylim=(2, 4500))
    rows = []
    for ax_, q, n, col, lab in ((a, "Nu_mean", "Nu_half", BLUE, "TurboLBM"), (b, "u_max", "u_max", BLUE, "horizontal velocity"), (b, "v_max", "v_max", ORANGE, "vertical velocity")):
        ax_.set(xscale="log", yscale="log")
        l, = ax_.plot([], [], color=col, lw=3.4, label=lab)
        x = np.geomspace(d["Ra"][0], d["Ra"][-1], 300)
        rows.append(reveal(l, x, np.exp(np.interp(np.log(x), np.log(d["Ra"]), np.log(d[q])))))
        ax_.plot(r["Ra"][dv], r[n][dv], **marks(T, 0, 9.5), label="de Vahl Davis 1983" if ax_ is a else None)
        ax_.plot(r["Ra"][lq], r[n][lq], **marks(T, 1, 9), label="Le Quéré 1991" if ax_ is a else None)
        ax_.legend(loc="upper left")
    def f(s):
        k = min(len(t) - 1, int(s * 1.05 * (len(t) - 1)))
        im.set_data(F[k].astype(np.float32).T)
        tick(t[k])
        for l in rows:
            l(10 ** (3 + 5.05 * ease(s, 0.05, 0.75)))
    c.draw.append(f)
    return c

def rayleigh_benard(number):
    c = Clip(number, "Rayleigh–Bénard convection", "onset, steady rolls and 2D turbulence at Ra = 10⁸ (film, 1536 × 768 cells),  D2Q9 + D2Q5", "linear theory;  Clever & Busse, J. Fluid Mech. 65 (1974);  Johnston & Doering, Phys. Rev. Lett. 102 (2009)", "")
    o, d, r, h, j = res("rayleigh_benard_critical"), res("rayleigh_benard"), ref("clever1974_nu"), res("rayleigh_benard_ra1e+08_history"), ref("johnston2009")
    e = max(abs(d["Nu"][i] / pick(r, "a3.117_Pr0.71", Ra=x) - 1) for i, x in enumerate(d["Ra"]) if x in r["Ra"])
    c.result.set_text(f"critical Rayleigh number {float(o['value'][0]):.1f} (theory: 1707.8);  Nusselt number of the rolls within {100 * e:.1f} %")
    z = load("rb_turb_ra1e+08")
    c.key(THERMAL, r"temperature $(T - T_0)/\Delta T$", "−0.38", "0.38")
    t, F = z["t"], z["T"]
    ax = c.image(0.032, 0.3275, 0.5995, 0.533)
    im = field(ax, F[0].astype(np.float32), (0, 2, 0, 1), THERMAL, -0.38, 0.38)
    ax.set_aspect("auto")
    tick = c.clock_above("{:.0f} free-fall times", 0.6315)
    nu = c.axes(0.075, 0.145, 0.556, 0.135, xlim=(0, t[-1]), ylim=(0, 60), xlabel="free-fall times")
    nu.set_ylabel("Nu")
    l0, = nu.plot([], [], color=BLUE, lw=2.6, label="heat flux through the layer")
    late = h["t_free_fall"] > 2
    run = reveal(l0, h["t_free_fall"][late], (0.5 * (h["Nu_bottom"] + h["Nu_top"]))[late])
    v = pick(j, "Nu", type="fixed_temperature interpolated", Ra=1e8)
    nu.axhline(v, color="#ffffff", lw=1.6, ls="--", label=f"Johnston & Doering, long-time mean {v:.1f}")
    nu.legend(loc="upper right", ncol=2)
    a = c.axes(0.705, 0.545, 0.26, 0.28, xlabel="Ra", title=r"Onset: growth rate $\sigma H^2/\alpha$", xlim=(1450, 2050))
    g = res("rayleigh_benard_onset")
    x, y = g["Ra"], g["growth_rate"]
    a.axhline(0, color=T["soft"], lw=1)
    a.plot(x, g["linear_theory"], color="#ffffff", lw=1.6, ls="--", label="linear theory")
    a.set_ylim(-1.8, 2.2)
    l1, = a.plot([], [], color=BLUE, lw=0, marker="o", ms=10, label="TurboLBM")
    a.legend(loc="lower right")
    b = c.axes(0.705, 0.145, 0.26, 0.29, xlabel="Ra", title="Nusselt number of steady rolls", xlim=(1700, 6e4), ylim=(0.8, 4.8))
    b.set_xscale("log")
    b.set_xticks([2e3, 5e3, 1e4, 2e4, 5e4], ["2000", "5000", "10⁴", "2 × 10⁴", "5 × 10⁴"])
    b.xaxis.minorticks_off()
    b.plot(r["Ra"], r["a3.117_Pr0.71"], **marks(T, 0, 9), label="Clever & Busse 1974")
    l2, = b.plot([], [], color=BLUE, lw=3.2, label="TurboLBM")
    b.legend(loc="upper left")
    xs = np.geomspace(d["Ra"][0], d["Ra"][-1], 300)
    p1, p2 = reveal(l1, x, y), reveal(l2, xs, np.interp(np.log(xs), np.log(d["Ra"]), d["Nu"]))
    def f(s):
        i = min(len(t) - 1, int(s * 1.02 * (len(t) - 1)))
        im.set_data(F[i].astype(np.float32).T)
        tick(t[i])
        run(t[i])
        p1(1450 + 650 * ease(s, 0.05, 0.45))
        p2(1700 * 40 ** ease(s, 0.3, 0.8))
    c.draw.append(f)
    return c

def rayleigh_taylor(number):
    c = Clip(number, "Rayleigh–Taylor instability", "phase field,  Atwood number A = 0.5,  512 × 2048 cells,  no surface tension: the grid sets the size of the droplets", "He, Chen & Zhang, J. Comput. Phys. 152 (1999);  Guermond & Quartapelle, J. Comput. Phys. 165 (2000), who define Re = 1000;  Ding et al., J. Comput. Phys. 226 (2007), the same flow", "")
    cases = (("he256", "Re = 256"), ("he2048", "Re = 2048"), ("gq1000", "Re = 1000"))
    cmap = LinearSegmentedColormap.from_list("rt", ["#0d1117", "#143a70", "#338ced", "#cce3fd"])
    ims = []
    for k, (case, name) in enumerate(cases):
        z = load(f"rayleigh_taylor_{case}")
        ax = c.image(0.032 + 0.1205 * k, 0.105, 0.7556 * H / 4 / W, 0.7556)
        im = field(ax, z["phi"][0].astype(np.float32), (0, 1, 0, 4), cmap, 0.03, 0.97)
        ax.set_aspect("auto")
        ax.text(0.5, 0.985, name, transform=ax.transAxes, color="#0d1117", fontsize=17, weight="semibold", ha="center", va="top")
        ims.append((im, z["phi"], z["t"]))
    a, r, rows = c.axes(0.455, 0.145, 0.51, 0.69, xlim=(0, 3.6), ylim=(-2.02, 1.3), xlabel=r"$t\,\sqrt{A\,g\,/\,W}$", title="Position of the rising bubble (top) and the falling spike (bottom)"), ref("rt_fronts"), []
    a.set_ylabel(r"distance from the initial interface $/\,W$")
    for k, (case, name) in enumerate(cases):
        d = res(f"rayleigh_taylor_{case}")
        for n, q in enumerate(("y_front_at_crest", "y_front_at_trough")):
            l, = a.plot([], [], color=T["series"][k], lw=3.6, label=f"TurboLBM, {name}"  if n == 0 else None)
            rows.append(reveal(l, d["t_sqrt_At_g_over_W"], d[q] - 2))
    for case, src, paper in RT_SOURCES:
        k = [v for v, _ in cases].index(case)
        i = np.where(np.array([v == src for v in r["source"]]))[0]
        a.plot(r["t_sqrt_At_g_over_d"][i], r["position"][i], **{**marks(T, {"He": 0, "Gu": 1, "Di": 2}[paper[:2]], 8), "mec": T["series"][k], "mew": 1.8}, label=paper + (f", {cases[k][1]}" if paper[:2] == "He" else ""))
    a.legend(loc="lower left")
    worst = 0
    for case, src, _ in RT_SOURCES:
        d = res(f"rayleigh_taylor_{case}")
        for front, col in (("bubble", "y_front_at_crest"), ("spike", "y_front_at_trough")):
            k = np.array([v == src and w == front for v, w in zip(r["source"], r["front"])]) & (r["t_sqrt_At_g_over_d"] >= d["t_sqrt_At_g_over_W"][0])
            worst = max(worst, np.sqrt(np.mean((np.interp(r["t_sqrt_At_g_over_d"][k], d["t_sqrt_At_g_over_W"], d[col] - 2) - r["position"][k]) ** 2)))
    c.result.set_text(f"front positions: rms difference at most {100 * worst:.1f} % of the width W in all {2 * len(RT_SOURCES)} comparisons")
    now_ = a.text(0.02, 0.96, "", transform=a.transAxes, color=T["ink"], fontsize=19, va="top")
    tick = lambda v: now_.set_text(rf"$t\,\sqrt{{A\,g\,/\,W}}$ = {v:.2f}")
    def f(s):
        now = 5.0 * min(1.0, 1.05 * s)
        for im, P, t in ims:
            im.set_data(P[nearest(t, now)].astype(np.float32).T)
        tick(now / np.sqrt(2))
        for l in rows:
            l(now / np.sqrt(2))
    c.draw.append(f)
    return c

def capillary_wave(number):
    c = Clip(number, "Capillary wave", "phase field,  256 (film) and 512 (curves) cells per wavelength,  wave height drawn 11 times larger", "Prosperetti, Phys. Fluids 24 (1981), exact solution of the initial-value problem", "")
    s_ = res("capillary_wave")
    N = int(max(s_["N"]))
    c.result.set_text("rms difference " + ", ".join(f"{100 * pick(s_, 'rms_error_over_a0', density_ratio=R, N=N):.1f}" for R in (1, 10, 1000)) + " % of the initial amplitude")
    c.key(SPEED, r"speed $/\,(a_0\,\omega_0)$, root scale", "0", "0.56")
    rows = []
    for k, R in enumerate((1, 10, 1000)):
        z, d = load(f"capillary_ratio{R}"), res(f"capillary_wave_ratio{R}_n{N}")
        y0 = 0.625 - 0.255 * k
        ax = c.image(0.032, y0, 0.36, 0.225)
        eta, u, t, n = z["eta"], z["u"], z["t"], int(z["N"])
        mid = u.shape[2] // 2
        half = int(0.32 * n / 4)
        im = field(ax, np.zeros((n // 4, 2 * half)), (0, 1, -0.32, 0.32), SPEED, 0, 0.75)
        ax.set_aspect("auto")
        x = (np.arange(n) + 0.5) / n
        line, = ax.plot(x, 0 * x, color=ORANGE, lw=4)
        ax.text(0.02, 0.93, f"density ratio {R}", transform=ax.transAxes, color="#ffffff", fontsize=17, weight="semibold", va="top")
        a = c.axes(0.455, y0 + (0.03 if k == 2 else 0.012), 0.51, 0.2 if k == 2 else 0.2, xlim=(0, 25), ylim=(-1.05, 1.1))
        a.set_ylabel(r"$a\,/\,a_0$")
        if k == 2:
            a.set_xlabel(r"$\omega_0\,t$")
        else:
            a.set_xticklabels([])
        i = np.arange(0, len(d["exact"]), 10)
        a.plot(d["omega0_t"][i], d["exact"][i], **marks(T, 0, 7.5), label="exact solution")
        l, = a.plot([], [], color=BLUE, lw=3.2, label="TurboLBM")
        if k == 0:
            a.set_title("Wave amplitude")
            a.legend(loc="upper right", ncol=2)
        rows.append((im, line, eta, u, t, mid, half, reveal(l, d["omega0_t"], d["a_over_a0"])))
    def f(s):
        now = 25 * min(1.0, 1.04 * s)
        for im, line, eta, u, t, mid, half, l in rows:
            k = nearest(t, now)
            v = u[k, :, mid - half:mid + half].astype(np.float32)
            im.set_data(np.sqrt(np.hypot(v[..., 0], v[..., 1])).T)
            line.set_ydata(eta[k].astype(np.float32) * 0.2)
            l(now)
    c.draw.append(f)
    return c

WATER = matplotlib.colors.ListedColormap(SPEED(np.linspace(0.34, 1, 256)))

def water(fill, speed):
    """Image of the water, coloured by its speed on the scale 0 to 2.6 sqrt(g a)."""
    f = np.clip(fill.astype(np.float32), 0, 1)[..., None]
    back = np.array(matplotlib.colors.to_rgb(T["surface"]), np.float32)
    col = WATER(np.clip(speed.astype(np.float32) / 2.6, 0, 1))[..., :3]
    return np.transpose(back + f * (col - back), (1, 0, 2))

def dam_break(number):
    c = Clip(number, "Dam break", "free surface,  160 cells per column width,  D3Q19,  Smagorinsky 0.17;  the small steps on the surface are numerical", "Martin & Moyce, Philos. Trans. R. Soc. A 244 (1952), experiment;  time aligned at Z = 1.44", "")
    ims, rows = [], []
    h = ref("martin1952_height")
    a = c.axes(0.075, 0.145, 0.40, 0.285, xlim=(0, 5.5), ylim=(1, 8.95), xlabel=r"$T = n\,t\,\sqrt{g/a}$", title="Position of the water front")
    b = c.axes(0.56, 0.145, 0.405, 0.285, xlim=(0, 4.5), ylim=(0, 1.05), xlabel=r"$t\,\sqrt{g/a}$", title="Height of the column near the wall")
    a.set_ylabel(r"$Z = z/a$"), b.set_ylabel(r"$H$")
    for k, (n2, t0, cols, wd) in enumerate(((1, 0.80, ("T_a2p25in_mean", "T_a4p5in_mean"), 0.455), (2, 1.19, ("T_a1p125in_mean", "T_a2p25in_mean"), 0.455))):
        z, d, r = load(f"dam_break_n{n2}"), res(f"dam_break_n{n2}"), ref(f"martin1952_front_n2_{n2}")
        A, F, V, t = float(z["A"]), z["fill"], z["speed"], z["t"]
        ax = c.image(0.032 + 0.481 * k, 0.525, wd, 0.325)
        im = ax.imshow(water(F[0], V[0]), origin="lower", extent=(0, F.shape[1] / A, 0, F.shape[2] / A), interpolation="bilinear", aspect="auto")
        ax.set(xlim=(0, 5.6), ylim=(0, 2.25))
        ax.set_aspect("auto")
        ax.plot([0, 5.6], [0, 0], color=T["body"], lw=6, zorder=6)
        ax.plot([0, 0], [0, 2.25], color=T["body"], lw=6, zorder=6)
        T_, col = shifted_time(d["Z"], d["T"], 1.44, t0), T["series"][k]
        ims.append((im, F, V, t, c.clock(ax, f"height {'equal to' if n2 == 1 else 'twice'} the width" + "    " + r"$t\,\sqrt{{g/a}}$ = {:.1f}", x=0.42)))
        l1, = a.plot([], [], color=col, lw=3.4, label=f"TurboLBM, height {'=' if n2 == 1 else '= 2 ×'} width")
        l2, = b.plot([], [], color=col, lw=3.4)
        rows += [(reveal(l1, T_, d["Z"]), np.sqrt(n2), T_[0] - d["T"][0]), (reveal(l2, d["tau"], d["H"]), 1.0, 0.0)]
        for m, q in enumerate(cols):
            a.plot(r[q], r["Z"], **{**marks(T, m, 7), "mec": col}, label=["experiment, small column", "experiment, large column"][m] if k == 0 else None)
        b.plot(h[f"tau_n2_{n2}_mean"], h["H"], **{**marks(T, 0, 7), "mec": col})
    a.legend(loc="upper left")
    c.key(WATER, r"speed $/\,\sqrt{g\,a}$", "0", "2.6")
    arrival, height = compare.dam_deviation()
    c.result.set_text(f"arrival time of the front: {100 * min(arrival):.1f} to {100 * max(arrival):.1f} % rms from the four experiments;  the column near the wall is up to {100 * height:.0f} % too high at late times")
    stop = min(v[3][-1] for v in ims)
    def f(s):
        now = 4.5 * min(1.0, 1.04 * s)
        for im, F, V, t, tick in ims:
            k = nearest(t, min(now, stop))
            im.set_data(water(F[k], V[k]))
            tick(t[k])
        for l, scale, shift in rows:
            l(now * scale + shift)
    c.draw.append(f)
    return c

def channel180(number):
    c = Clip(number, "Turbulent channel flow", "", "Moser, Kim & Mansour, Phys. Fluids 11 (1999), direct numerical simulation", "")
    z, d, r = load("channel180"), res("channel180"), ref("channel180_dns")
    h, t = float(z["h"]), z["t"]
    c.fig.texts[2].set_text(f"friction Reynolds number {float(z['re_tau']):.0f},  {z['side'].shape[1]} × {z['side'].shape[2]} × {z['wall'].shape[2]} cells,  D3Q27 cumulant,  no turbulence model")
    e = [100 * (d[q].max() / r[p].max() - 1) for q, p in (("U_plus", "Uplus"), ("u_rms", "u_rms"), ("v_rms", "v_rms"), ("w_rms", "w_rms"))]
    k = r["yplus"] > 10
    most = 100 * (np.interp(r["yplus"][k], d["y_plus"], d["U_plus"]) / r["Uplus"][k] - 1).max()
    c.result.set_text(f"mean velocity {e[0]:+.1f} % at the centre, up to {most:+.1f} % around y⁺ = 30;  peak fluctuations of u {e[1]:+.1f} %, v {e[2]:+.1f} %, w {e[3]:+.1f} %".replace(" -", " −"))
    c.key(SPEED, r"$u\,/\,u_\tau$", "3", "21")
    parts, gap = [], 0.02
    shape = {q: (z[q].shape[1], z[q].shape[2]) for q in ("side", "wall")}
    high = (0.936 - gap) * W / sum(n / m for n, m in shape.values()) / H
    x0 = 0.032
    for q, lab in (("side", "side view, flow to the right"), ("wall", r"plane at $y^+$ = 15, seen from above")):
        (n, m), F = shape[q], z[q]
        wide = high * H * n / m / W
        ax = c.image(x0, 0.864 - high, wide, high)
        im = field(ax, F[0].astype(np.float32), (0, n / h, 0, m / h), SPEED, 3, 21)
        ax.set_aspect("auto")
        ax.text(0.012, 0.965, lab, transform=ax.transAxes, color="#ffffff", fontsize=16, va="top", bbox=dict(boxstyle="round,pad=0.3", fc="#0d1117", ec="none", alpha=0.62))
        parts.append((im, F))
        x0 += wide + gap
    a = c.axes(0.065, 0.15, 0.255, 0.30, xlim=(0.7, 200), ylim=(0, 21), xlabel=r"$y^+$", title=r"Mean velocity $U^+$")
    b = c.axes(0.39, 0.15, 0.255, 0.30, xlim=(0, 178), ylim=(0, 3.3), xlabel=r"$y^+$", title="Fluctuations (rms)")
    g = c.axes(0.713, 0.15, 0.255, 0.30, xlim=(0, 178), ylim=(0, 0.85), xlabel=r"$y^+$", title=r"Reynolds shear stress $-\overline{uv}^+$")
    a.set_xscale("log")
    s = np.unique(np.searchsorted(r["yplus"], np.geomspace(0.8, 178, 22)).clip(0, len(r["yplus"]) - 1))
    a.plot(r["yplus"][s], r["Uplus"][s], **marks(T, 0, 7.5), label="Moser et al. 1999")
    rows = []
    def line(ax, y, col, label=None):
        l, = ax.plot([], [], color=col, lw=3.4, label=label)
        rows.append(reveal(l, d["y_plus"], y))
    line(a, d["U_plus"], BLUE, "TurboLBM")
    s = slice(2, None, 5)
    for q, n, col in (("u_rms", "u", BLUE), ("v_rms", "v", ORANGE), ("w_rms", "w", AQUA)):
        line(b, d[q], col, rf"${n}$")
        b.plot(r["yplus"][s], r[q][s], **marks(T, 0, 6.5))
    line(g, -d["uv"], BLUE)
    g.plot(r["yplus"][s], -r["uv"][s], **marks(T, 0, 6.5))
    a.legend(loc="upper left")
    b.legend(loc="upper right", ncol=3)
    def f(s):
        k = int(s * (len(t) - 1))
        for im, F in parts:
            im.set_data(F[k].astype(np.float32).T)
        for l in rows:
            l(0.8 * 230 ** ease(s, 0.05, 0.75))
    c.draw.append(f)
    return c

class Trails3D:
    """Glowing trails of tracer particles in a steady 3D field u[x, y, z, 3] of the unit cube, projected to an image."""

    def __init__(self, u, count, dt, size, length=16, seed=3):
        self.u, self.dt, self.size, self.length = u, dt, size, length
        self.rng, self.n = np.random.default_rng(seed), u.shape[0]
        self.p = self.rng.random((count, 3)) - 0.5
        self.age = self.rng.integers(0, 260, count)
        self.old = [self.p.copy() for _ in range(length)]
        self.speed = [np.zeros(count) for _ in range(length)]
        self.lut = SPEED(np.linspace(0.25, 1, 256))[:, :3]
        for _ in range(length):
            self.step()

    def vel(self, p):
        x = ((p + 0.5) * self.n - 0.5).T
        return np.stack([map_coordinates(self.u[..., c], x, order=1, mode="nearest") for c in range(3)], 1)

    def step(self):
        v = self.vel(self.p + 0.5 * self.dt * self.vel(self.p))
        self.p = np.clip(self.p + self.dt * v, -0.4995, 0.4995)
        self.age += 1
        dead = self.age > 260
        self.p[dead], self.age[dead] = self.rng.random((int(dead.sum()), 3)) - 0.5, 0
        self.old = self.old[1:] + [self.p.copy()]
        self.speed = self.speed[1:] + [np.linalg.norm(v, axis=1)]
        for q in self.old:
            q[dead] = self.p[dead]

    def image(self, project):
        S, img = self.size, np.zeros((self.size * self.size, 3))
        for k in range(self.length - 1):
            a, b, w = self.old[k], self.old[k + 1], ((k + 1) / self.length) ** 1.6
            col = self.lut[np.clip(self.speed[k + 1] / 0.55 * 255, 0, 255).astype(int)] * (w * (0.25 + 0.9 * np.clip(self.speed[k + 1] / 0.3, 0, 1)))[:, None]
            for m in range(5):
                x, y, depth = project(a + (b - a) * (m / 5))
                i, j = np.round(x * S).astype(int), np.round(y * S).astype(int)
                ok = (i >= 0) & (i < S) & (j >= 0) & (j < S)
                idx, near = j[ok] * S + i[ok], np.clip(1.15 - 0.55 * depth[ok], 0.3, 1.6)
                for c in range(3):
                    img[:, c] += np.bincount(idx, weights=col[ok, c] * near, minlength=S * S)
        img = img.reshape(S, S, 3)
        glow = img + 0.5 * (np.roll(img, 1, 0) + np.roll(img, 1, 1))
        back = np.array(matplotlib.colors.to_rgb(T["surface"]))
        return back + (1 - back) * (1 - np.exp(-0.5 * glow))

def camera(angle, height=0.42, distance=3.4, zoom=0.86):
    """Perspective projection of the cube to the unit square; y is up. Returns x, y and a depth that grows away from the eye."""
    ca, sa, ch, sh = np.cos(angle), np.sin(angle), np.cos(height), np.sin(height)
    def project(p):
        x, z = ca * p[:, 0] + sa * p[:, 2], -sa * p[:, 0] + ca * p[:, 2]
        y, d = ch * p[:, 1] - sh * z, sh * p[:, 1] + ch * z
        k = zoom * distance / (distance - d)
        return 0.5 + 0.72 * k * x, 0.5 + 0.72 * k * y, -d
    return project

def cavity3d(number):
    c = Clip(number, "Cubic lid-driven cavity", "Re = 1000,  160 × 160 × 160 cells,  D3Q19,  tracer particles in the steady flow", "Albensoeder & Kuhlmann, J. Comput. Phys. 206 (2005), Chebyshev collocation", "")
    d, ru, rv = res("cavity3d"), ref("albensoeder2005_u_along_y"), ref("albensoeder2005_v_along_x")
    c.result.set_text(f"rms difference at most {100 * max(compare.cavity3d_rms().values()):.2f} % of the lid velocity")
    c.key(LinearSegmentedColormap.from_list("trails", SPEED(np.linspace(0.25, 1, 256))), "particle speed / U", "0", "0.55")
    u = load("cavity3d_steady")["u"].astype(np.float32)
    ax = c.image(0.032, 0.105, 0.425, 0.7556)
    tr = Trails3D(u, 9000, 0.06, 816)
    im = ax.imshow(np.zeros((816, 816, 3)), origin="lower", extent=(0, 1, 0, 1), interpolation="bilinear", aspect="auto")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    k = 0.5 * np.array([[i, j, l] for i in (-1, 1) for j in (-1, 1) for l in (-1, 1)])
    edges = [(p, q) for i, p in enumerate(k) for q in k[i + 1:] if np.abs(p - q).sum() == 1]
    lines = [ax.plot([], [], color=ORANGE if p[1] > 0 and q[1] > 0 else T["body"], lw=2.6 if p[1] > 0 and q[1] > 0 else 1.6)[0] for p, q in edges]
    arrow, = ax.plot([], [], color=ORANGE, lw=4)
    head, = ax.plot([], [], color=ORANGE, lw=4)
    name = ax.text(0, 0, "moving lid", color=T["ink"], fontsize=16, ha="center", va="bottom")
    a = c.axes(0.545, 0.545, 0.42, 0.28, xlim=(-0.5, 0.5), ylim=(-0.4, 1.05), xlabel=r"$y\,/\,L$", title="Velocity along the lid direction, on the vertical centre line")
    b = c.axes(0.545, 0.145, 0.42, 0.29, xlim=(-0.5, 0.5), ylim=(-0.5, 0.35), xlabel=r"$x\,/\,L$", title="Vertical velocity, on the horizontal centre line")
    a.set_ylabel(r"$u\,/\,U$"), b.set_ylabel(r"$v\,/\,U$")
    l1, = a.plot([], [], color=BLUE, lw=3.4, label="TurboLBM")
    l2, = b.plot([], [], color=BLUE, lw=3.4)
    a.plot(-rv["x"], rv["v"], **marks(T, 0, 8.5), label="Albensoeder & Kuhlmann 2005")
    b.plot(ru["y"], -ru["u"], **marks(T, 0, 8.5))
    a.legend(loc="upper left")
    rows = [reveal(l1, np.r_[-0.5, d["s"], 0.5], np.r_[0, d["u_x_on_y_line"], 1]), reveal(l2, np.r_[-0.5, d["s"], 0.5], np.r_[0, d["u_y_on_x_line"], 0])]
    def f(s):
        proj = camera(-0.62 + 0.75 * s)
        tr.step()
        im.set_data(tr.image(proj))
        for l, (p, q) in zip(lines, edges):
            x, y, _ = proj(np.array([p, q]))
            l.set_data(x, y)
        x, y, _ = proj(np.array([[-0.22, 0.5, 0], [0.22, 0.5, 0], [0.13, 0.5, 0.06], [0.22, 0.5, 0], [0.13, 0.5, -0.06], [0, 0.56, -0.5]]))
        arrow.set_data(x[:2], y[:2])
        head.set_data(x[2:5], y[2:5])
        name.set_position((x[5], y[5]))
        for l in rows:
            l(-0.5 + 1.02 * ease(s, 0.05, 0.7))
    c.draw.append(f)
    return c

def picture(ax, folder):
    """Function that shows image number k of a folder of pre-rendered frames; returns their count too."""
    files = sorted((Path(RENDERS) / folder).glob("*.png"))
    im = ax.imshow(picture_on(files[0], T["surface"]), extent=(0, 1, 0, 1), aspect="auto", interpolation="antialiased")
    return lambda s: im.set_data(picture_on(files[min(len(files) - 1, int(round(s * (len(files) - 1))))], T["surface"]))

def taylor_green3d(number):
    done = [N for N in (128, 256, 384) if res(f"taylor_green3d_n{N}")]
    r = ref("tgv1600_dissipation")
    c = Clip(number, "Taylor–Green vortex", "Re = 1600,  D3Q27 cumulant,  film: Q-criterion at 256³,  brighter = stronger vorticity", "pseudo-spectral data, 512³ (Int. Workshop on High-Order CFD Methods, case C3.5);  see also van Rees et al., J. Comput. Phys. 230 (2011)", "")
    d = res(f"taylor_green3d_n{done[-1]}")
    peak = d["dissipation"].max(), r["dissipation_minus_dEdt"].max()
    rms = np.sqrt(np.mean((np.interp(r["t"], d["t"], d["dissipation"]) - r["dissipation_minus_dEdt"])[r["t"] <= d["t"][-1]] ** 2)) / peak[1]
    c.result.set_text(f"at {done[-1]}³ cells: peak dissipation {100 * (peak[0] / peak[1] - 1):+.2f} %,  whole curve {100 * rms:.1f} % rms,  peak enstrophy {100 * (np.nanmax(d['enstrophy']) / r['enstrophy'].max() - 1):+.1f} %".replace("-", "−"))
    ax = c.image(0.032, 0.105, 0.425, 0.7556)
    show, end = picture(ax, "taylor_green3d"), 15.0
    ax.set(xlim=(0, 1), ylim=(0, 1))
    tick = c.clock(ax, "t U / L = {:.1f}")
    a = c.axes(0.545, 0.545, 0.42, 0.28, xlim=(0, 20), ylim=(0, 14), xlabel=r"$t\,U\,/\,L$", title=r"Dissipation rate of the kinetic energy  $(\times 10^{-3}\,U^3/L)$")
    b = c.axes(0.545, 0.145, 0.42, 0.29, xlim=(0, 20), ylim=(0, 11.5), xlabel=r"$t\,U\,/\,L$", title=r"Enstrophy  $(U^2/L^2)$")
    rows, k = [], slice(None, None, 50)
    for N in done:
        d, col = res(f"taylor_green3d_n{N}"), T["ramp"][{128: 0, 256: 1, 384: 3}[N]]
        ok = np.isfinite(d["enstrophy"])
        ls = (0, (5, 2)) if N == 128 else "-"
        l1, = a.plot([], [], color=col, lw=3.2, ls=ls, label=f"TurboLBM, {N}³")
        l2, = b.plot([], [], color=col, lw=3.2, ls=ls)
        rows += [reveal(l1, d["t"][5:], 1e3 * d["dissipation"][5:]), reveal(l2, d["t"][ok], d["enstrophy"][ok])]
    a.plot(r["t"][k], 1e3 * r["dissipation_minus_dEdt"][k], **marks(T, 0, 6.5), label="spectral, 512³")
    b.plot(r["t"][k], r["enstrophy"][k], **marks(T, 0, 6.5))
    a.legend(loc="upper right")
    def f(s):
        now = min(1.0, s / 0.94)
        show(now)
        tick(end * now)
        for l in rows:
            l(end * now if now < 1 else 20)
    c.draw.append(f)
    return c

def sphere_drag(number):
    c = Clip(number, "Flow past a sphere", "Q-criterion at Re = 300 (film),  Re = 20 to 300 (curves),  24 and 32 cells per diameter,  D3Q19", "Johnson & Patel, J. Fluid Mech. 378 (1999);  Schiller & Naumann (1933)", "")
    d, r, h = res("sphere_drag"), ref("johnson1999_sphere"), res("sphere_re300_history")
    points = lambda name: np.array([(x, v) for x, q, v in zip(r["Re"], r["quantity"], r["value"]) if q == name]).T
    e = [100 * (pick(d, "cD", Re=R) / pick(r, "value", quantity="Cd" if R < 300 else "Cd_mean", Re=R) - 1) for R in (50, 100, 150, 200, 300)]
    c.result.set_text(f"drag {min(e[:4]):.1f} to {max(e[:4]):.1f} % high up to Re = 200 and {e[4]:.0f} % at Re = 300;  mean side force {pick(d, 'mean_lift', Re=300):.3f} (0.069),  St {pick(d, 'St', Re=300):.3f} (0.137)")
    c.key(VORT, r"streamwise vorticity $\omega_x D / U$", "−1", "1")
    ax = c.image(0.032, 0.42, 0.936, 0.445)
    show = picture(ax, "sphere_drag")
    a = c.axes(0.065, 0.15, 0.263, 0.215, xlim=(10, 310), ylim=(0.5, 2.9), xlabel="Re", title="Drag coefficient")
    b = c.axes(0.385, 0.15, 0.263, 0.215, xlim=(10, 210), ylim=(0, 1.7), xlabel="Re", title="Length of the recirculation / D")
    g = c.axes(0.705, 0.15, 0.263, 0.215, xlim=(25, h["t_U_over_D"][-1]), ylim=(0, 0.13), xlabel=r"$t\,U\,/\,D$", title="Side force coefficient, Re = 300")
    x = np.linspace(15, 300, 200)
    a.plot(x, 24 / x * (1 + 0.15 * x ** 0.687), color=T["soft"], lw=1.6, ls="--", label="Schiller & Naumann")
    a.plot(*points("Cd"), **marks(T, 1, 8.5), label="Johnson & Patel")
    a.plot(*points("Cd_mean"), **marks(T, 1, 8.5))
    b.plot(*points("separation_length_xs_over_D"), **marks(T, 1, 8.5))
    m, w = -pick(r, "value", quantity="CL_mean", Re=300), pick(r, "value", quantity="CL_oscillation_amplitude", Re=300)
    g.axhspan(m - w, m + w, color="#ffffff", alpha=0.3, lw=0, label="Johnson & Patel, range")
    rows = []
    for ax_, q in ((a, "cD"), (b, "bubble_length_over_D")):
        ok = np.isfinite(d[q])
        xi = np.geomspace(d["Re"][ok][0], d["Re"][ok][-1], 200)
        l, = ax_.plot([], [], color=BLUE, lw=3.2, zorder=3, label="TurboLBM")
        p, = ax_.plot([], [], "o", color=BLUE, ms=6, zorder=4)
        rows += [(reveal(l, xi, PchipInterpolator(np.log(d["Re"][ok]), d[q][ok])(np.log(xi))), 310), (reveal(p, d["Re"][ok], d[q][ok]), 310)]
    l, = g.plot([], [], color=BLUE, lw=2.8, label="TurboLBM")
    rows.append((reveal(l, h["t_U_over_D"], np.convolve(np.hypot(h["cy"], h["cz"]), np.ones(10) / 10, "same")), h["t_U_over_D"][-1] - 0.6))
    a.legend(loc="upper right")
    g.legend(loc="lower right")
    def f(s):
        show(s)
        for l, hi in rows:
            l((25 + (hi - 25) * ease(s, 0.05, 0.8)) if hi < 200 and hi > 100 else hi * ease(s, 0.05, 0.8))
    c.draw.append(f)
    return c

def cylinder_refined(number):
    z, d, r = load("cylinder_refined"), res("cylinder_refined"), ref("cylinder_free")
    c = Clip(number, "Grid refinement: vortex street on nested patches", "Re = 100,  10, 20 and 40 cells per diameter on three levels,  D2Q9,  regularised collision", "uniform grid with 40 cells per diameter;  Williamson, J. Fluid Mech. 206 (1989);  Park, Kwon & Choi, KSME Int. J. 12 (1998)", "")
    q = {g: {n: pick(d, n, grid=g) for n in ("cD_mean", "cL_rms", "St", "updates_per_coarse_step")} for g in ("uniform coarse", "refined", "uniform fine")}
    e = [100 * (q["refined"][n] / q["uniform fine"][n] - 1) for n in ("cD_mean", "cL_rms", "St")]
    time = pick(d, "seconds", grid="uniform fine") / pick(d, "seconds", grid="refined")
    lift = 100 * (q["refined"]["cL_rms"] / pick(r, "Cl_rms_derived", source="Park1998", Re=100.0) - 1)
    c.result.set_text(f"against the uniform fine grid: drag {e[0]:+.1f} %, lift {e[1]:+.1f} % ({lift:+.1f} % from Park et al.);  {q['uniform fine']['updates_per_coarse_step'] / q['refined']['updates_per_coarse_step']:.0f} times fewer cell updates, {time:.0f} times faster".replace(" -", " −").replace("(-", "(−"))
    views = []
    for x, w, every, xl, label, a, lw in ((0.032, 0.606, 10, (-4.3, 19.1), "every 10th line", 0.30, 0.8), (0.648, 0.32, 1, (-2.02, 0.0), "all cells", 0.30, 0.8)):
        ax = c.image(x, 0.478, w, 0.387)
        g = Levels(ax, z, VORT, -2.2, 2.2, every, "#ffffff", alpha=a, lw=lw)
        half = (xl[1] - xl[0]) * 0.387 * H / (w * W) / 2
        ax.set_aspect("auto")
        ax.set(xlim=xl, ylim=(-half, half))
        ax.add_patch(plt.Circle((0, 0), 0.505, color=T["body"], lw=0, zorder=9))
        ax.text(0.99 if every > 1 else 0.02, 0.965, label, transform=ax.transAxes, color="#ffffff", fontsize=16, va="top", ha="right" if every > 1 else "left", zorder=20, bbox=dict(boxstyle="round,pad=0.35", fc=T["surface"], ec="none", alpha=0.75))
        views.append(g)
    c.key(VORT, r"vorticity $\omega D / U$", "−2.2", "2.2")
    a = c.axes(0.065, 0.15, 0.50, 0.235, xlim=(0, 24), xlabel=r"time $t\,U / D$", title="Lift coefficient")
    rows = []
    for g, n, s in (("uniform coarse", "uniform, 10 cells", dict(color=ORANGE, lw=2.2)), ("uniform fine", "uniform, 40 cells", dict(color=AQUA, lw=2.2, ls=(0, (5, 3)), zorder=5)), ("refined", "refined, 10 to 40 cells", dict(color=BLUE, lw=3.6))):
        h = res(f"cylinder_refined_{g.replace(' ', '_')}_history")
        l, = a.plot([], [], label=n, **s)
        k = h["t_U_over_D"] <= 24
        rows.append(reveal(l, h["t_U_over_D"][k], h["cL"][k]))
        top = 1.12 * np.abs(h["cL"]).max()
    a.set_ylim(-top, 1.75 * top)
    a.legend(loc="upper left", ncols=3)
    text = c.fig.text
    xs, park = (0.632, 0.775, 0.868, 0.968), {n: pick(r, m, source="Park1998", Re=100.0) for n, m in (("cD_mean", "Cd_mean"), ("cL_rms", "Cl_rms_derived"))}
    for x, h in zip(xs[1:], ("drag", "lift, rms", "St")):
        text(x, 0.375, h, color=T["soft"], fontsize=16, ha="right", va="baseline")
    table = [("uniform, 10 cells", q["uniform coarse"], ORANGE), ("refined", q["refined"], BLUE), ("uniform, 40 cells", q["uniform fine"], AQUA), ("published", dict(park, St=float(np.interp(100.0, *compare.williamson(r)))), T["soft"])]
    for k, (n, v, colour) in enumerate(table):
        y = 0.325 - 0.053 * k
        for x, s in zip(xs, (n, f"{v['cD_mean']:.3f}", f"{v['cL_rms']:.3f}", f"{v['St']:.4f}")):
            text(x, y, s, color=colour if x == xs[0] else T["ink"], fontsize=18.5, weight="semibold" if k == 1 else "normal", ha="left" if x == xs[0] else "right", va="baseline")
        c.fig.add_artist(plt.Line2D([xs[0], xs[-1]], [y - 0.0165] * 2, color=T["grid"], lw=1))
    def f(s):
        for g in views:
            g.show(z, int(s * (len(z["t"]) - 1)))
        for l in rows:
            l(24 * ease(s, 0.05, 0.75))
    c.draw.append(f)
    return c

CLIPS = [cavity2d, cavity3d, step, cylinder_channel, cylinder_free, cylinder_oscillating, sphere_drag, dipole_wall, natural_convection, rayleigh_benard, taylor_green3d, channel180,
         rising_bubble, rayleigh_taylor, capillary_wave, dam_break, cylinder_refined]
TILES = [f for f in CLIPS if f is not cylinder_free]

class Title:
    """Opening page over the vortex street of the free cylinder."""
    seconds = 4.6

    def __init__(self):
        self.fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
        ax = self.fig.add_axes([0, 0, 1, 1])
        z = load("cylinder_free_re100")
        self.w = z["w"]
        self.im = field(ax, self.w[0].astype(np.float32), (-4, 28, -9, 9), VORT, -2.6, 2.6)
        ax.set_aspect("auto")
        ax.set(xlim=(-2.3, 20.7), ylim=(-4.03, 8.91))
        ax.add_patch(plt.Circle((0, 0), 0.505, color=T["body"], lw=0, zorder=6))
        shade = np.zeros((2, 64, 4))
        shade[..., :3] = matplotlib.colors.to_rgb(T["surface"])
        shade[..., 3] = 0.25
        ax.imshow(shade, extent=(-2.3, 20.7, -4.03, 8.91), aspect="auto", zorder=7)
        ax.set(xlim=(-2.3, 20.7), ylim=(-4.03, 8.91))
        text = self.fig.text
        self.t = [text(0.08, 0.755, "TurboLBM", color=T["ink"], fontsize=84, weight="bold", va="baseline"), text(0.083, 0.66, "16 benchmarks against published data, and grid refinement", color=T["ink"], fontsize=36, va="baseline"),
                  text(0.083, 0.595, "Coloured lines: TurboLBM.   Symbols, white lines and bands: published data.", color=T["soft"], fontsize=21, va="baseline")]

    def frame(self, s):
        self.im.set_data(rim(self.w[int(s * 0.5 * (len(self.w) - 1))], (-4, 28, -9, 9)).T)
        for k, t in enumerate(self.t):
            t.set_alpha(ease(s, 0.04 + 0.10 * k, 0.16 + 0.10 * k))
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3]

SCORE = (("Lid-driven cavity, 2D", "minimum velocity, Re = 1000", "Lid-driven cavity 2D", "Re 1000: u_min_on_x_0.5", "{:.4f}", "Botella & Peyret 1998"), ("Lid-driven cavity, cubic", "minimum velocity, Re = 1000", "Lid-driven cavity 3D", "Re 1000: u_min", "{:.4f}", "Albensoeder & Kuhlmann 2005"),
         ("Backward-facing step", "reattachment length, Re = 800", "Backward-facing step", "Re 800: X1/h", "{:.2f}", "Erturk 2008"), ("Cylinder in a channel", "maximum drag, case 2D-2", "Cylinder in a channel", "2D-2: cD_max", "{:.3f}", "Schäfer & Turek 1996"),
         ("Vortex street", "Strouhal number, Re = 100", "Free cylinder", "Re 100: St", "{:.4f}", "Williamson 1989"), ("Oscillating cylinder", "drag coefficient", "Oscillating cylinder", "drag coefficient cd", "{:.3f}", "Dütsch et al. 1998"),
         ("Sphere", "drag, Re = 100", "Sphere", "Re 100: cD", "{:.3f}", "Johnson & Patel 1999"), ("Dipole hitting a wall", "first enstrophy peak, Re = 2500", "Dipole-wall collision", "Re 2500: Omega1", "{:.0f}", "Clercx & Bruneau 2006"),
         ("Natural convection", "Nusselt number, Ra = 10⁸", "Natural convection", "Ra 1e+08: Nu_mean", "{:.2f}", "Le Quéré 1991"), ("Rayleigh–Bénard", "critical Rayleigh number", "Rayleigh-Benard", "critical Rayleigh number", "{:.1f}", "linear theory"),
         ("Taylor–Green vortex", "dissipation rate, whole curve", "Taylor-Green vortex 3D", "384^3: rms of the dissipation rate", "", "spectral, 512³"), ("Turbulent channel", "peak streamwise fluctuation", "Turbulent channel", "peak u_rms+", "{:.3f}", "Moser et al. 1999"),
         ("Rising bubble", "minimum circularity, case 1", "Rising bubble", "case 1: min_circularity", "{:.4f}", "Hysing et al. 2009"), ("Rayleigh–Taylor", "spike position, Re = 256", "Rayleigh-Taylor", "he256: rms of the spike front (in W)", "", "He et al. 1999"),
         ("Capillary wave", "amplitude, density ratio 1000", "Capillary wave", "density ratio 1000, *: rms of the amplitude", "", "Prosperetti 1981"), ("Dam break", "front arrival time, height = width", "Dam break", "n^2 = 1: *a = 2.25 in", "", "Martin & Moyce 1952"),
         ("Grid refinement", "drag, Re = 100", "Grid refinement", "refined against uniform fine: cD", "{:.4f}", "uniform fine grid"))

COARSE = ("128^3", "256^3", ", 128 cells", ", 256 cells", "computation of the paper", "uniform coarse")

def score_rows():
    """All rows of summary.csv, and for every line of SCORE its row and the largest deviation of the case on its finest grid."""
    with open(compare.RESULTS / "summary.csv", encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    out = []
    for case, quantity, c, q, fmt, source in SCORE:
        hits = [r for r in rows if r["case"] == c and fnmatch.fnmatchcase(r["quantity"], q)]
        if not hits:
            raise KeyError(f"{c}: {q}")
        out.append((hits[-1], max((float(r["difference_percent"]) for r in rows if r["case"] == c and not any(k in r["quantity"] for k in COARSE)), key=abs)))
    return rows, out

def score_text(row, fmt):
    """TurboLBM, reference and difference of one row as text."""
    e = float(row["difference_percent"])
    value, reference = (fmt.format(float(row[n])).replace("-", "−") if row["reference"] else "" for n in ("TurboLBM", "reference"))
    return value, reference, (f"{e:+.2f} %" if row["reference"] else f"{e:.1f} % rms").replace("-", "−")

class Score:
    """Closing table with one number per case, read from summary.csv."""
    seconds = 9.0

    def __init__(self):
        rows, best = score_rows()
        self.fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
        text = self.fig.text
        text(0.05, 0.915, "One number from each case, and its largest deviation", color=T["ink"], fontsize=32, weight="semibold", va="baseline")
        xs = (0.05, 0.225, 0.505, 0.592, 0.69, 0.795, 0.82)
        for x, h, ha in zip(xs, ("case", "quantity", "TurboLBM", "reference", "difference", "largest in case", "source"), ("left", "left", "right", "right", "right", "right", "left")):
            text(x, 0.862, h, color=T["soft"], fontsize=16, ha=ha, va="baseline")
        self.lines = []
        for k, ((case, quantity, _, _, fmt, source), (r, most)) in enumerate(zip(SCORE, best)):
            y, (value, reference, e) = 0.815 - 0.0438 * k, score_text(r, fmt)
            row = [text(xs[0], y, case, color=T["ink"], fontsize=18.5, weight="semibold", va="baseline"), text(xs[1], y, quantity, color=T["soft"], fontsize=17, va="baseline"), text(xs[2], y, value, color=BLUE, fontsize=18.5, weight="semibold", ha="right", va="baseline"),
                   text(xs[3], y, reference, color=T["ink"], fontsize=18.5, ha="right", va="baseline"), text(xs[4], y, e, color=T["ink"], fontsize=18.5, ha="right", va="baseline"), text(xs[5], y, f"{abs(most):.1f} %", color=ORANGE, fontsize=18.5, ha="right", va="baseline"),
                   text(xs[6], y, source, color=T["soft"], fontsize=15.5, va="baseline"), self.fig.add_artist(plt.Line2D([0.05, 0.975], [y - 0.013] * 2, color=T["grid"], lw=1))]
            self.lines.append(row)
        self.end = text(0.05, 0.045, f"All {len(rows)} comparisons, the scripts and the data:  github.com/sadegh1068/TurboLBM", color=T["ink"], fontsize=19, va="baseline")

    def frame(self, s):
        for k, row in enumerate(self.lines):
            for t in row:
                t.set_alpha(ease(s, 0.03 + 0.029 * k, 0.10 + 0.029 * k))
        self.end.set_alpha(ease(s, 0.6, 0.7))
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3]

OVERVIEW = dict(cavity2d=("Lid-driven cavity", 0.9, 0.032, 0.105, 0.425), cavity3d=("Cubic cavity", 0.9, 0.032, 0.105, 0.425), step=("Backward-facing step", 0.9, 0.032, 0.395, 0.2588), cylinder_channel=("Cylinder in a channel", 0.7, 0.068, 0.525, 0.188),
                cylinder_refined=("Refined vortex street", 0.8, 0.095, 0.482, 0.188), cylinder_oscillating=("Oscillating cylinder", 0.72, 0.042, 0.105, 0.425), sphere_drag=("Sphere", 0.8, 0.265, 0.42, 0.25), dipole_wall=("Dipole and wall", 0.6, 0.152, 0.208, 0.305),
                natural_convection=("Natural convection", 0.2, 0.032, 0.105, 0.425), rayleigh_benard=("Rayleigh–Bénard", 0.35, 0.18, 0.3275, 0.2998), taylor_green3d=("Taylor–Green vortex", 0.5, 0.032, 0.105, 0.425), channel180=("Turbulent channel", 0.8, 0.70, 0.55, 0.15),
                rising_bubble=("Rising bubble", 0.8, 0.29, 0.34, 0.2475), rayleigh_taylor=("Rayleigh–Taylor", 0.8, 0.032, 0.15, 0.347), capillary_wave=("Capillary wave", 0.12, 0.13, 0.38, 0.12), dam_break=("Dam break", 0.35, 0.513, 0.522, 0.18))

WALL = dict(cavity2d=(61, 300, 816), cavity3d=(130, 230, 680), step=(61, 155, 900), cylinder_channel=(61, 155, 640), cylinder_refined=(61, 151, 743), cylinder_oscillating=(61, 330, 816), sphere_drag=(300, 180, 800), dipole_wall=(61, 330, 816, 1.2), natural_convection=(377, 640, 500),
            rayleigh_benard=(200, 214, 900), taylor_green3d=(61, 330, 816), channel180=(1320, 190, 520), rising_bubble=(558, 330, 473), rayleigh_taylor=(61, 330, 666), capillary_wave=(61, 160, 430, 0.4), dam_break=(980, 215, 560, 0.5))

class Wall:
    """16 of the rendered clips playing side by side behind the title; needs their MP4 files in the output folder."""
    seconds = 8.0

    def __init__(self, folder):
        self.w, self.h, self.read = W // 4, H // 4, []
        for make in TILES:
            path, (x, y, w, *begin) = Path(folder) / f"{CLIPS.index(make) + 1:02d}_{make.__name__}.mp4", WALL[make.__name__]
            cmd = ["ffmpeg", "-v", "quiet", "-ss", str(begin[0] if begin else 2.6), "-i", str(path), "-vf", f"crop={w}:{w * 9 // 16}:{x}:{y},scale={self.w}:{self.h}:flags=lanczos", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
            self.read.append(subprocess.Popen(cmd, stdout=subprocess.PIPE) if path.exists() else None)
        self.tiles = np.full((H, W, 3), np.array(matplotlib.colors.to_rgb(T["surface"])) * 255, dtype=np.float32)
        self.title = self.layer([(0.5, 0.52, "TurboLBM", 100, "bold", "center"), (0.5, 0.425, "16 benchmarks against published data, and grid refinement", 40, "normal", "center")])
        self.names = self.layer([(0.008 + 0.25 * (k % 4), 0.765 - 0.25 * (k // 4), OVERVIEW[make.__name__][0], 17, "semibold", "left") for k, make in enumerate(TILES)], shade=True)
        self.lines = np.ones((H, W, 1), dtype=np.float32)
        for k in range(1, 4):
            self.lines[k * self.h - 2:k * self.h + 2] = self.lines[:, k * self.w - 2:k * self.w + 2] = 0

    def layer(self, texts, shade=False):
        """Colour and opacity of some lines of text."""
        fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
        fig.patch.set_alpha(0)
        for x, y, t, size, weight, ha in texts:
            fig.text(x, y, t, color="#ffffff", fontsize=size, weight=weight, ha=ha, va="baseline", bbox=dict(boxstyle="round,pad=0.3", fc=T["surface"], ec="none", alpha=0.62) if shade else None)
        fig.canvas.draw()
        a = np.asarray(fig.canvas.buffer_rgba()).astype(np.float32)
        plt.close(fig)
        return a[..., :3], a[..., 3:] / 255

    def frame(self, s):
        for k, p in enumerate(self.read):
            b = p.stdout.read(self.w * self.h * 3) if p else b""
            if len(b) == self.w * self.h * 3:
                y, x = k // 4 * self.h, k % 4 * self.w
                self.tiles[y:y + self.h, x:x + self.w] = np.frombuffer(b, np.uint8).reshape(self.h, self.w, 3)
        back, dim, names = np.array(matplotlib.colors.to_rgb(T["surface"])) * 255, 0.78 * (1 - ease(s, 0.42, 0.55)), ease(s, 0.5, 0.6)
        im = self.tiles * self.lines + back * (1 - self.lines)
        im = im * (1 - dim) + back * dim
        for (colour, alpha), a in ((self.title, ease(s, 0.03, 0.12) * (1 - ease(s, 0.40, 0.50))), (self.names, names)):
            im = im * (1 - a * alpha) + colour * a * alpha
        return im.round().astype(np.uint8)

def caption(number, path):
    """Footer of a page of the short film: the line of the closing table for this case, in large type."""
    (_, quantity, _, _, fmt, source), (row, most) = SCORE[number], score_rows()[1][number]
    value, reference, e = score_text(row, fmt)
    fig = plt.figure(figsize=(W / 100, 0.88), dpi=100)
    fig.text(0.032, 0.50, quantity, color=T["soft"], fontsize=27, va="baseline")
    fig.text(0.968, 0.10, f"largest deviation in this case: {abs(most):.1f} %", color=ORANGE, fontsize=18, ha="right", va="baseline")
    fig.text(0.968, 0.50, f"{value}   reference {reference}   {e}" if value else f"{e} from {source}", color=T["ink"], fontsize=30, weight="semibold", ha="right", va="baseline")
    fig.savefig(path, dpi=100)
    plt.close(fig)

def reel(folder, path, megabytes, seconds=3.4, speed=1.4):
    """Short film: the wall, the most active seconds of every clip, the closing table."""
    folder, parts = Path(folder), []
    render(Wall(folder), folder / "reel_wall.mp4", hold=0)
    cut = folder / "reel_parts"
    cut.mkdir(exist_ok=True)
    for k, make in enumerate(CLIPS):
        src, dst = folder / f"{k + 1:02d}_{make.__name__}.mp4", cut / f"{k + 1:02d}.mp4"
        caption(k, cut / f"{k + 1:02d}.png")
        length = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(src)]))
        start = length - 0.4 - seconds * speed
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{seconds * speed:.3f}", "-i", str(src), "-i", str(cut / f"{k + 1:02d}.png"), "-an", "-filter_complex", f"[0:v][1:v]overlay=0:{H - 88},setpts=(PTS-STARTPTS)/{speed},fps={FPS},fade=in:0:5:color={T['surface'].replace('#', '0x')},fade=out:{int(seconds * FPS) - 5}:5:color={T['surface'].replace('#', '0x')}",
                        "-c:v", "libx264", "-preset", "slow", "-crf", "15", "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", str(dst)], check=True)
        parts.append(dst)
    join([folder / "reel_wall.mp4", *parts, folder / f"{len(CLIPS) + 1:02d}_score.mp4"], path, megabytes)

def overview(path):
    """One image with a square detail of 16 pages."""
    fig, axes = plt.subplots(2, 8, figsize=(20, 5.9), dpi=100, gridspec_kw=dict(left=0.004, right=0.996, top=0.935, bottom=0.01, wspace=0.03, hspace=0.17))
    for ax, make in zip(axes.flat, TILES):
        name, s, x, y, w = OVERVIEW[make.__name__]
        clip = make(1)
        im = clip.frame(s)
        x0, x1, y0, y1 = int(x * W), int((x + w) * W), int(H - (y * H + w * W)), int(H - y * H)
        ax.imshow(im[max(0, y0):y1, x0:x1], interpolation="antialiased")
        ax.set_axis_off()
        ax.set_title(name, fontsize=17, loc="left", pad=7)
        plt.close(clip.fig)
    fig.savefig(path, dpi=100)

def main():
    global FRAMES, RENDERS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(compare.RESULTS))
    ap.add_argument("--reference", default=str(compare.REFERENCE))
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--renders", default=None, help="folder of the pre-rendered 3D images")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--still", type=float, default=None, help="write one PNG at this point of the clip (0 to 1) instead of the video")
    ap.add_argument("--join", default="", help="join the rendered clips in --out (all, or those of --only in that order) to this film")
    ap.add_argument("--reel", default="", help="write a one-minute film of all rendered clips in --out to this file instead")
    ap.add_argument("--size", type=float, default=28.0, help="size of the joined film in MiB")
    ap.add_argument("--overview", default="", help="write one image with details of 16 cases to this file instead")
    a = ap.parse_args()
    compare.RESULTS, compare.REFERENCE, FRAMES, RENDERS = Path(a.results), Path(a.reference), a.frames, a.renders
    Path(a.out).mkdir(parents=True, exist_ok=True)
    use(DARK, 16)
    matplotlib.rcParams.update({"axes.titlesize": 18, "axes.titlepad": 11, "legend.fontsize": 16, "xtick.labelsize": 15.5, "ytick.labelsize": 15.5, "axes.labelsize": 17, "axes.linewidth": 1.1, "grid.linewidth": 1.0})
    if a.overview:
        return overview(a.overview)
    pages = [(0, "title", lambda _: Title())] + [(i + 1, f.__name__, f) for i, f in enumerate(CLIPS)] + [(len(CLIPS) + 1, "score", lambda _: Score())]
    if a.reel:
        return reel(a.out, a.reel, a.size)
    if a.join:
        order = a.only.split(",") if a.only else [name for _, name, _ in pages]
        number = {name: i for i, name, _ in pages}
        return join([Path(a.out) / f"{number[name]:02d}_{name}.mp4" for name in order], a.join, a.size)
    for i, name, make in pages:
        if a.only and name not in a.only.split(","):
            continue
        clip = make(i)
        if a.still is not None:
            clip.frame(a.still)
            clip.fig.savefig(Path(a.out) / f"{name}.png", dpi=100)
        else:
            render(clip, Path(a.out) / f"{i:02d}_{name}.mp4")
        plt.close(clip.fig)
        print(name, flush=True)

if __name__ == "__main__":
    main()
