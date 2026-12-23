"""Short looping WebP animations of the flow in each clip of video.py, for the README and the validation page.

python animations.py --clips DIR [--only case,case] [--readme ../../docs/images/flows.webp]
"""
import argparse
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS, FADE, HOLD = 30, 10, 38
# part of the 1920 x 1080 page that shows the flow (x, y, width, height) and the width of the animation
PAGES = dict(cavity2d=(61, 151, 816, 816, 400), cavity3d=(61, 151, 816, 816, 400), step=(61, 169, 1797, 484, 720), cylinder_channel=(61, 151, 1797, 362, 720), cylinder_free=(61, 146, 1797, 437, 720),
             cylinder_oscillating=(61, 151, 854, 816, 420), sphere_drag=(61, 146, 1797, 481, 720), dipole_wall=(61, 151, 816, 816, 400), natural_convection=(61, 151, 816, 816, 400), rayleigh_benard=(61, 151, 1151, 576, 600),
             taylor_green3d=(61, 151, 816, 816, 400), channel180=(61, 147, 1797, 340, 720), rising_bubble=(61, 151, 971, 816, 440), rayleigh_taylor=(61, 151, 667, 816, 360), capillary_wave=(61, 151, 691, 816, 360),
             dam_break=(61, 162, 1797, 351, 720), cylinder_refined=(61, 146, 1797, 418, 720))
PERIODIC = ("cylinder_channel", "cylinder_free", "cylinder_oscillating", "sphere_drag", "cylinder_refined")
# tiles of the README animation: name, part of the page (x, y, width, height), last part of the clip shown, row
TILES = dict(cylinder_refined=("Vortex street on a refined grid", 61, 172, 990, 356, 1.0, 0), sphere_drag=("Sphere, Re = 300", 230, 146, 1341, 481, 1.0, 0), taylor_green3d=("Taylor-Green vortex", 61, 151, 816, 816, 1.0, 1),
             rayleigh_benard=("Rayleigh-Bénard convection", 330, 151, 576, 576, 1.0, 1), dipole_wall=("Vortex dipole at a wall", 237, 239, 640, 640, 1.0, 1), rising_bubble=("Rising bubble", 558, 400, 474, 474, 0.72, 1))
FINE = ("cavity3d", "step", "taylor_green3d")

def read(clip, x, y, w, h, width, height, step):
    """Every step-th frame of a part of the clip, scaled, without the fades and the held last frame."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(clip), "-vf", f"crop={w}:{h}:{x}:{y},scale={width}:{height}:flags=lanczos", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    a = np.frombuffer(subprocess.check_output(cmd), np.uint8).reshape(-1, height, width, 3)
    return a[FADE:len(a) - HOLD][::step]

def loop(a, shortest, longest):
    """The part of the frames whose end fits its start best: (first, length, mean difference in grey levels)."""
    g = a[:, ::4, ::4].astype(np.float32).mean(3)
    best = min((float(np.abs(g[i + n] - g[i]).mean()), i, n) for n in range(shortest, min(longest, len(a) - 1) + 1) for i in range(0, len(a) - n, 2))
    return best[1], best[2], best[0]

def save(path, frames, ms, hold, quality):
    im = [Image.fromarray(f) for f in frames]
    im[0].save(path, save_all=True, append_images=im[1:], duration=[ms] * (len(im) - 1) + [ms + hold], loop=0, quality=quality, method=4, kmin=0, kmax=1)  # full frames only: differences between frames leave visible blocks
    print(f"{Path(path).name}: {im[0].width} x {im[0].height}, {len(im)} frames, {(ms * len(im) + hold) / 1000:.1f} s, {Path(path).stat().st_size / 1024:.0f} KiB", flush=True)

def page(clip, name, out, quality):
    x, y, w, h, width = PAGES[name]
    a = read(clip, x, y, w, h, width, round(width * h / w / 2) * 2, 2)
    if name in PERIODIC:
        i, n, e = loop(a, 24, 75)
        print(f"{name}: loop of {n} frames, mismatch {e:.2f}")
        save(out / f"{name}.webp", a[i:i + n], 67, 0, quality)
    elif name in FINE:
        save(out / f"{name}.webp", a[::2][-42 if name == "step" else 0:], 100, 1200, quality - 18)
    elif name == "cavity2d":
        save(out / f"{name}.webp", a[::2], 100, 1200, quality - 8)
    elif name == "channel180":
        save(out / f"{name}.webp", a[:80], 67, 0, quality - 18)
    else:
        save(out / f"{name}.webp", a, 50, 1200, quality)

def readme(clips, path, quality, width=960, frames=84, gap=4, first=34):
    """Six flows in two rows. Periodic flows repeat; the others play once and fade into their start.
    The file starts at frame first, so that viewers without animation see developed flows."""
    try:
        font = ImageFont.truetype("segoeui.ttf", 15)
    except OSError:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
    rows = []
    for row in (0, 1):
        tiles = {n: v for n, v in TILES.items() if v[-1] == row}
        tw = (width - gap * (len(tiles) - 1)) // len(tiles)
        height, line = 172 if row == 0 else tw, []
        for name, (text, x, y, w, h, last, _) in tiles.items():
            a = read(clips[name], x, y, w, h, tw, height, 2).copy()
            if name == "taylor_green3d":
                a[:, :22, :70] = a[:, 30:31, 2:3]  # the clock is too small to read here
            if name in PERIODIC:
                i, n, _ = loop(a, 24, 75)
                a = np.stack([a[i + int(k * n * max(1, round(frames / n)) / frames) % n] for k in range(frames)])
            else:
                a = a[np.linspace(0, last * (len(a) - 1), frames).round().astype(int)].copy()
                for k in range(6):
                    s = (k + 1) / 7
                    a[frames - 6 + k] = (a[frames - 6 + k] * (1 - s) + a[0] * s).astype(np.uint8)
            m, box = Image.new("L", (tw, height)), Image.new("L", (tw, height))
            ImageDraw.Draw(m).text((10, height - 27), text, fill=255, font=font)
            ImageDraw.Draw(box).rounded_rectangle((4, height - 28, 16 + int(font.getlength(text)), height - 5), 5, fill=150)
            m, box = (np.asarray(v)[None, :, :, None] / 255.0 for v in (m, box))
            line.append((a * (1 - box) * (1 - m) + 255 * m).astype(np.uint8))
            line.append(np.full((frames, height, gap, 3), 255, np.uint8))
        rows += [np.concatenate(line[:-1], 2), np.full((frames, gap, width, 3), 255, np.uint8)]
    save(path, np.roll(np.concatenate(rows[:-1], 1), -first, 0), 80, 0, quality)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", required=True, help="folder of the clips written by video.py")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "docs" / "images" / "validation"))
    ap.add_argument("--only", default="", help="cases, separated by commas")
    ap.add_argument("--readme", default="", help="write the animation of six flows to this file instead")
    ap.add_argument("--quality", type=int, default=78)
    a = ap.parse_args()
    clips = {name: next(Path(a.clips).glob(f"[0-9][0-9]_{name}.mp4")) for name in PAGES}
    if a.readme:
        return readme(clips, a.readme, a.quality)
    for name in a.only.split(",") if a.only else PAGES:
        page(clips[name], name, Path(a.out), a.quality)

if __name__ == "__main__":
    main()
