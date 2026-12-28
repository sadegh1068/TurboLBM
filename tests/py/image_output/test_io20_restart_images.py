import tomllib

import numpy as np

from gfx_helpers import drop, images

BLOCKS = (2, 2, 2)
FIELDS = ("fill_level", "rho", "u")

def fields(sim):
    return {f: np.array(sim.fields[f].host()) for f in FIELDS}

def checkpointed(lb, device, root, graphics, img):
    sim = drop(lb, device, blocks=BLOCKS)
    if graphics:
        sim.output.add(images(lb, img, cameras=[lb.Camera("front", (40.0, -30.0, 25.0), (8.0, 6.0, 6.0))]))
    sim.checkpoint(str(root), 1000000)
    sim.run(4)
    sim.write_checkpoint()
    return fields(sim)

def manifest(root):
    return tomllib.loads((root / "run_manifest.toml").read_text())

def same(a, b, what):
    for k in a:
        assert np.array_equal(a[k], b[k]), f"{what}: {k}"

def test_restore_graphics_on_to_off_is_a_halo_only_repartition(gfx, device, tmp_path):
    at = checkpointed(gfx, device, tmp_path / "ck", True, tmp_path / "img")
    r = gfx.Simulation.restart(str(tmp_path / "ck"), images=[])
    assert r.time == 4
    same(at, fields(r), "restored with graphics off")
    r.run(1)
    m = manifest(tmp_path / "ck")
    assert m.get("restore", {}).get("repartition") == "halo_width", m.get("restore")
    assert {b["halo"] for b in m["block"]} == {1}
    assert "front" not in r.describe()

def test_restore_graphics_off_to_on_is_a_halo_only_repartition(gfx, device, tmp_path):
    at = checkpointed(gfx, device, tmp_path / "ck", False, None)
    r = gfx.Simulation.restart(str(tmp_path / "ck"), images=[images(gfx, tmp_path / "img", cameras=[gfx.Camera("front", (40.0, -30.0, 25.0), (8.0, 6.0, 6.0))])])
    assert r.time == 4
    same(at, fields(r), "restored with graphics on")
    r.run(1)
    m = manifest(tmp_path / "ck")
    assert m.get("restore", {}).get("repartition") == "halo_width", m.get("restore")
    assert {b["halo"] for b in m["block"]} == {2}
    assert "front" in r.describe()

def test_controls_same_halo_has_no_restore_record_and_stored_images_continue(gfx, device, tmp_path):
    at = checkpointed(gfx, device, tmp_path / "on", True, tmp_path / "img_on")
    r = gfx.Simulation.restart(str(tmp_path / "on"))
    same(at, fields(r), "restored, graphics on both times")
    r.run(1)
    assert "restore" not in manifest(tmp_path / "on")
    assert "front" in r.describe(), "the image output stored in the checkpoint did not come back"
    at0 = checkpointed(gfx, device, tmp_path / "off", False, None)
    r0 = gfx.Simulation.restart(str(tmp_path / "off"))
    same(at0, fields(r0), "restored, graphics off both times")
    r0.run(1)
    assert "restore" not in manifest(tmp_path / "off")
