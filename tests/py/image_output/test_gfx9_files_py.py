import re
import struct

from gfx_helpers import drop, images

def png_header(path):
    b = path.read_bytes()
    assert b[:8] == b"\x89PNG\r\n\x1a\n", f"{path.name}: not a PNG"
    w, h, depth, ctype = struct.unpack(">IIBB", b[16:26])
    return w, h, depth, ctype

def qoi_header(path):
    b = path.read_bytes()
    assert b[:4] == b"qoif", f"{path.name}: not a QOI file"
    w, h, channels, _ = struct.unpack(">IIBB", b[4:14])
    return w, h, channels

def test_python_run_writes_the_files_at_the_declared_steps(gfx, raster, device, tmp_path):
    sim = drop(gfx, device, blocks=(2, 2, 2))
    sim.output.add(images(gfx, tmp_path / "png", every=3, name="frame", format="png"))
    sim.output.add(images(gfx, tmp_path / "qoi", every=3, name="snap", format="qoi"))
    sim.run(1)
    assert not list((tmp_path / "png").glob("*")) and not list((tmp_path / "qoi").glob("*")), "a file exists before step 3"
    sim.run(5)
    sim.run(1)
    png = sorted(p.name for p in (tmp_path / "png").iterdir())
    qoi = sorted(p.name for p in (tmp_path / "qoi").iterdir())
    assert png == sorted(f"frame_{c}_{s:010d}.png" for c in ("front", "top") for s in (3, 6)), png
    assert qoi == sorted(f"snap_{c}_{s:010d}.qoi" for c in ("front", "top") for s in (3, 6)), qoi
    for n in png:
        assert png_header(tmp_path / "png" / n) == (64, 48, 8, 6), n
    for n in qoi:
        assert qoi_header(tmp_path / "qoi" / n) == (64, 48, 4), n
    assert all(re.fullmatch(r"[a-z]+_[a-z]+_\d{10}\.(png|qoi)", n) for n in png + qoi)
    assert (tmp_path / "png" / "frame_front_0000000003.png").read_bytes() != (tmp_path / "png" / "frame_top_0000000003.png").read_bytes()

def test_no_file_when_every_is_larger_than_the_run_and_none_at_step_0(gfx, raster, device, tmp_path):
    sim = drop(gfx, device)
    sim.output.add(images(gfx, tmp_path / "img", every=10))
    sim.run(2)
    assert not (tmp_path / "img").exists() or not list((tmp_path / "img").iterdir())
    sim2 = drop(gfx, device)
    sim2.output.add(images(gfx, tmp_path / "img1", every=1))
    sim2.run(2)
    names = sorted(p.name for p in (tmp_path / "img1").iterdir())
    assert names and all("_0000000000." not in n for n in names), names
