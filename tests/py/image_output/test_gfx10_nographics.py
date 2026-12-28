import os
import subprocess
import sys
from pathlib import Path

import pytest

from gfx_helpers import cams, drop, images, refused

ROOT = Path(__file__).resolve().parents[3]

def test_the_attribute_graphics_exists_and_is_a_bool(ext):
    assert isinstance(ext.graphics, bool)

def test_declaration_without_graphics_is_one_clear_error_at_the_declaration(nog, device, tmp_path):
    sim = drop(nog, device)
    msg = refused(nog, lambda: sim.output.add(images(nog, tmp_path / "img")))
    assert msg is not None, "an image output was accepted in a build without graphics"
    assert "IO-30" in msg, msg
    assert "not built" in msg or "TURBOLBM_GRAPHICS" in msg, msg
    assert msg.startswith("ConfigurationError"), f"the error class is ConfigurationError: {msg}"
    assert sim.time == 0
    assert not (tmp_path / "img").exists()
    assert refused(nog, lambda: sim.output.add(images(nog, tmp_path / "img"))) == msg
    sim.output.add(nog.Fields(str(tmp_path / "fields"), fields=["rho"], every=1))
    sim.run(2)
    assert sim.time == 2
    assert any((tmp_path / "fields").glob("*.vtkhdf"))

def test_camera_and_window_names_in_a_build_without_graphics(nog, device):
    c = nog.Camera("c", (1.0, 2.0, 3.0), (4.0, 5.0, 6.0))
    assert c is not None
    if hasattr(nog, "Window") and sys.platform == "win32":
        sim = nog.Simulation(shape=(8, 8, 8), devices=device, health=False)
        with pytest.raises(nog.ConfigurationError, match="not built"):
            sim.output.add(nog.Window(headless=True))

def test_case_file_with_images_is_refused_without_graphics(nog, tmp_path):
    build = Path(os.environ.get("TURBOLBM_BUILD_DIR", ROOT / "build" / "nographics"))
    exe = next((c for c in (build / "apps" / "turbolbm-run" / "turbolbm-run.exe", build / "apps" / "turbolbm-run" / "turbolbm-run") if c.exists()), None)
    if exe is None:
        pytest.skip("turbolbm-run of the nographics build is not built")
    face = '[[boundary]]\nface = "%s"\ncondition = "Periodic"\n\n'
    faces = "".join(face % f for f in ("x-", "x+", "y-", "y+", "z-", "z+"))
    text = f"""[simulation]
shape = [8, 8, 8]
lattice = "D3Q19"
storage = "f32"
devices = "cpu"
steps = 1
modules_dir = "{(ROOT / 'modules').as_posix()}"

[simulation.collision]
kind = "TRT"
viscosity = 0.1

{faces}[[output]]
kind = "Images"
path = "img"
every = 5

[[output.cameras]]
name = "front"
position = [20.0, -20.0, 10.0]
look_at = [4.0, 4.0, 4.0]
"""
    (tmp_path / "case.toml").write_text(text)
    r = subprocess.run([str(exe), str(tmp_path / "case.toml")], cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert r.returncode != 0
    assert "IO-30" in r.stderr and ("not built" in r.stderr or "TURBOLBM_GRAPHICS" in r.stderr), r.stderr
    plain = text[:text.index("[[output]]")]
    (tmp_path / "plain.toml").write_text(plain)
    ok = subprocess.run([str(exe), str(tmp_path / "plain.toml")], cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert ok.returncode == 0, ok.stderr
