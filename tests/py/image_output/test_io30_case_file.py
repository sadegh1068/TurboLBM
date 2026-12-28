import os
import re
import subprocess
import tomllib
from pathlib import Path

import pytest

from gfx_helpers import cams, drop, images

ROOT = Path(__file__).resolve().parents[3]

def runner():
    build = Path(os.environ.get("TURBOLBM_BUILD_DIR", ROOT / "build" / "dev"))
    for cand in (build / "apps" / "turbolbm-run" / "turbolbm-run.exe", build / "apps" / "turbolbm-run" / "turbolbm-run"):
        if cand.exists():
            return cand
    pytest.skip("turbolbm-run is not built (target turbolbm-run)")

CASE = """[simulation]
shape = [16, 12, 12]
lattice = "D3Q19"
storage = "f32"
devices = "cpu"
steps = 2
modules_dir = "{modules}"

[simulation.collision]
kind = "TRT"
viscosity = 0.1

[[simulation.modules]]
kind = "FreeSurface"
sigma = 0.01

[[fill]]
shape = "Sphere"
center = [7.5, 5.5, 5.0]
radius = 3.5

[[boundary]]
face = "x-"
condition = "Periodic"

[[boundary]]
face = "x+"
condition = "Periodic"

[[boundary]]
face = "y-"
condition = "Periodic"

[[boundary]]
face = "y+"
condition = "Periodic"

[[boundary]]
face = "z-"
condition = "Wall"

[[boundary]]
face = "z+"
condition = "Wall"

[checkpoint]
path = "ck"
every = 1000000

[[output]]
kind = "Images"
path = "img"
every = 1000
size = [64, 48]
{extra}
[[output.cameras]]
name = "front"
position = [40.0, -30.0, 25.0]
look_at = [8.0, 6.0, 6.0]

[[output.cameras]]
name = "top"
position = [8.0, 6.0, 40.0]
look_at = [8.0, 6.0, 6.0]
up = [0.0, 1.0, 0.0]
fov = 45.0
near = 0.25
"""

def case_text(extra=""):
    text = CASE.format(modules=(ROOT / "modules").as_posix(), extra=extra + "\n" if extra else "")
    if extra.startswith("every ="):
        text = text.replace("every = 1000\n", "", 1)
    return text

def run_case(folder, text):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "case.toml").write_text(text)
    return subprocess.run([str(runner()), str(folder / "case.toml"), "--device", os.environ.get("TURBOLBM_DEVICE", "auto")], cwd=folder, capture_output=True, text=True, timeout=600)

def manifest(root):
    return tomllib.loads((root / "run_manifest.toml").read_text())

def test_case_file_with_images_runs_and_equals_the_python_declaration(gfx, device, tmp_path):
    r = run_case(tmp_path / "case", case_text())
    assert r.returncode == 0, r.stderr
    m = manifest(tmp_path / "case" / "ck")
    sim = drop(gfx, device, )
    sim.output.add(images(gfx, tmp_path / "py" / "img"))
    sim.checkpoint(str(tmp_path / "py" / "ck"), 1000000)
    sim.run(2)
    p = manifest(tmp_path / "py" / "ck")
    assert [b["halo"] for b in p["block"]] == [b["halo"] for b in m["block"]]
    assert p["images"] == m["images"], f"[images] differs: {p.get('images')} against {m.get('images')}"
    assert m["images"]["png"] in ("zlib", "stored")

def test_case_file_without_images_has_no_images_record(gfx, tmp_path):
    text = case_text()
    text = text[:text.index("[[output]]")]
    r = run_case(tmp_path / "plain", text)
    assert r.returncode == 0, r.stderr
    m = manifest(tmp_path / "plain" / "ck")
    assert "images" not in m

REFUSED = [
    ("unknown key", "bogus = 1", ["bogus"], "walls = true"),
    ("a key of Fields output", "fields = [\"rho\"]", ["fields"], "walls = true"),
    ("depth 5", "depth = 5", ["depth", "GFX-5"], "depth = 4"),
    ("every 0", "every = 0", ["every"], "iso = 0.4"),
    ("mode streamlines", "mode = \"streamlines\"", ["mode", "GFX-33"], "mode = \"raster\""),
    ("colour_by force", "colour_by = \"force\"", ["colour_by", "GFX-33"], "colour_by = \"u\""),
    ("sky an image path", "sky = \"clouds.hdr\"", ["sky", "GFX-33"], "sky = [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]"),
    ("outline", "outline = true", ["outline"], "walls = true"),
    ("slices", "slices = true", ["slices", "GFX-33"], "walls = true"),
    ("format unknown", "format = \"jpg\"", ["format"], "format = \"qoi\""),
    ("surface_colour above 1", "surface_colour = [1.5, 0.0, 0.0]", ["surface_colour"], "surface_colour = [1.0, 0.0, 0.0]"),
]

@pytest.mark.parametrize("what, extra, frags, good", REFUSED, ids=[x[0] for x in REFUSED])
def test_case_file_refusal_names_the_key_and_the_line(gfx, tmp_path, what, extra, frags, good):
    bad_text = case_text(extra)
    r = run_case(tmp_path / "bad", bad_text)
    assert r.returncode != 0, f"accepted: {what}"
    for f in frags:
        assert f in r.stderr, f"{what}: stderr lacks {f!r}: {r.stderr}"
    assert re.search(r"line \d+", r.stderr), f"{what}: stderr names no line: {r.stderr}"
    if what in ("mode streamlines", "colour_by force", "sky an image path", "outline", "slices"):
        assert "GFX-33" in r.stderr, f"{what}: stderr does not name the deferral clause GFX-33: {r.stderr}"
    ok = run_case(tmp_path / "ok", case_text(good))
    assert ok.returncode == 0, f"{what}: the control case is refused: {ok.stderr}"

def test_case_file_camera_refusals(gfx, tmp_path):
    base = case_text()
    cases = [("unknown camera key", base.replace("near = 0.25", "near_plane = 0.25"), ["near_plane"]),
             ("fov 0", base.replace("fov = 45.0", "fov = 0.0"), ["top", "fov"]),
             ("near 0", base.replace("near = 0.25", "near = 0.0"), ["top", "near"]),
             ("duplicate names", base.replace('name = "top"', 'name = "front"'), ["front"])]
    for what, text, frags in cases:
        r = run_case(tmp_path / "cam_bad", text)
        assert r.returncode != 0, f"accepted: {what}"
        for f in frags:
            assert f in r.stderr, f"{what}: stderr lacks {f!r}: {r.stderr}"
    assert run_case(tmp_path / "cam_ok", base).returncode == 0
