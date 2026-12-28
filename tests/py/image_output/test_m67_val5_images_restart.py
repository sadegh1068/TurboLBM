import tomllib
from pathlib import Path

import numpy as np
import pytest

from m67_front import ckpt_owned, describe_difference, differences, image_kw, images, make_sim, persistent, run_case

BLOCKS = {"1": (1, 1, 1), "8": (2, 2, 2)}
FIRST, SECOND, EVERY = 100, 100, 10

def interrupted(lb, device, base, name, written_on, restarted_on, perturb=False):
    sim = make_sim(lb, device, "drop", BLOCKS[written_on], perturb)
    root, imgdir = base / name / "ck", base / name / "img"
    sim.output.add(images(lb, imgdir, **image_kw("drop", "raster", EVERY)))
    sim.checkpoint(str(root), 1000000)
    sim.run(FIRST)
    sim.write_checkpoint()
    r = lb.Simulation.restart(str(root), blocks=None if restarted_on is None else BLOCKS[restarted_on])
    r.run(SECOND)
    for n in ("rho", "u"):
        np.array(r.fields[n].host())
    r.write_checkpoint()
    nb = int(np.prod(BLOCKS[restarted_on or written_on]))
    check_device(device, manifest_of(root), None)
    return persistent(ckpt_owned(root, FIRST + SECOND, nb)), imgdir

def manifest_of(root):
    return tomllib.loads((Path(root) / "run_manifest.toml").read_text())

def halos(m):
    return sorted({b["halo"] for b in m["block"]})

def dev_names(m):
    return sorted(d["name"] for d in m["device"])

def check_device(device, m, first_manifest):
    assert m["device"], "the run manifest names no device"
    if device == "cpu":
        assert all(d["is_cpu"] for d in m["device"]), f"fixture cpu, manifest devices {dev_names(m)}"
    elif device != "auto":
        assert not any(d["is_cpu"] for d in m["device"]), f"fixture {device!r} but the run manifest of the restarted run names {dev_names(m)} (is_cpu): the restart did not keep the device"
    if first_manifest is not None:
        assert dev_names(m) == dev_names(first_manifest), f"device of the restarted run {dev_names(m)} differs from that of the first segment {dev_names(first_manifest)}"

def restart_halo_case(lb, device, base, name, first_images, restart_images, first=FIRST, second=SECOND, after_restart=None):
    out = {}
    sim = make_sim(lb, device, "drop", BLOCKS["8"])
    root = base / name / "ck"
    if first_images is not None:
        sim.output.add(images(lb, base / name / "img1", **first_images))
    sim.checkpoint(str(root), 1000000)
    sim.run(first)
    sim.write_checkpoint()
    out["first"] = manifest_of(root)
    out["first_files"] = sorted(p.name for p in (base / name / "img1").glob("*.png"))
    r = lb.Simulation.restart(str(root), images=restart_images)
    assert r.time == first
    if after_restart is not None:
        after_restart(r)
    r.run(second)
    for n in ("rho", "u"):
        np.array(r.fields[n].host())
    r.write_checkpoint()
    out["after"] = manifest_of(root)
    out["state"] = ckpt_owned(root, first + second, 8)
    out["img1"], out["img2"] = base / name / "img1", base / name / "img2"
    return out

def reference_off(lb, device, work, bkey):
    key = ("val5_off", bkey)
    if key not in work[1]:
        work[1][key] = run_case(lb, device, work[0], f"val5_ref_off_{bkey}", "drop", BLOCKS[bkey], FIRST + SECOND, None)
    return work[1][key]

def check_halo(r, graphics_first):
    assert halos(r["first"]) == ([2] if graphics_first else [1]), f"halo width of the first segment: {halos(r['first'])}"
    assert halos(r["after"]) == ([1] if graphics_first else [2]), f"halo width of the restarted run: {halos(r['after'])}"
    assert r["after"].get("restore", {}).get("repartition") == "halo_width", f"[restore] of the manifest: {r['after'].get('restore')}"

def files_after(imgdir, step):
    return {p.name: p.read_bytes() for p in sorted(imgdir.glob("frame_*.png")) if int(p.stem.rsplit("_", 1)[1]) > step}

def reference(lb, device, work, bkey):
    key = ("val5", bkey)
    if key not in work[1]:
        work[1][key] = run_case(lb, device, work[0], f"val5_ref_{bkey}", "drop", BLOCKS[bkey], FIRST + SECOND, ("raster", EVERY))
    return work[1][key]

@pytest.mark.full
@pytest.mark.parametrize("bkey", list(BLOCKS))
def test_images_restart_same_partition(gfx, device, work, bkey):
    ref = reference(gfx, device, work, bkey)
    state, imgdir = interrupted(gfx, device, work[0], f"val5_int_{bkey}", bkey, None)
    d = differences(persistent(ref.state), state)
    assert not d, f"{bkey} block(s): the restarted run differs from the uninterrupted run: {describe_difference(d)}"
    a, b = files_after(ref.imgdir, FIRST), files_after(imgdir, FIRST)
    assert sorted(a) == sorted(b) and len(a) == SECOND // EVERY, f"image files after the restart: {sorted(b)} against {sorted(a)}"
    bad = [n for n in a if a[n] != b[n]]
    assert not bad, f"{len(bad)} image files after the restart differ from the uninterrupted run: {bad[:3]}"

@pytest.mark.full
def test_images_restart_other_partition(gfx, device, work):
    ref = reference(gfx, device, work, "1")
    state, imgdir = interrupted(gfx, device, work[0], "val5_int_8to1", "8", "1")
    d = differences(persistent(ref.state), state)
    assert not d, f"2 x 2 x 2 -> 1 block: the restarted run differs from the uninterrupted run: {describe_difference(d)}"
    a, b = files_after(ref.imgdir, FIRST), files_after(imgdir, FIRST)
    assert sorted(a) == sorted(b) and len(a) == SECOND // EVERY, f"image files after the restart: {sorted(b)} against {sorted(a)}"
    bad = [n for n in a if a[n] != b[n]]
    assert not bad, f"{len(bad)} image files after the restart differ: {bad[:3]}"

@pytest.mark.full
def test_images_restart_control_a_changed_value_is_seen(gfx, device, work):
    state, imgdir = interrupted(gfx, device, work[0], "val5_ctl_int", "1", None)
    pert = run_case(gfx, device, work[0], "val5_ctl_pert", "drop", BLOCKS["1"], FIRST + SECOND, ("raster", EVERY), perturb=True)
    d = differences(persistent(pert.state), state)
    assert d, "a run with another body force is bit-identical to the interrupted run in every persistent dataset: the comparison is blind"
    a, b = files_after(pert.imgdir, FIRST), files_after(imgdir, FIRST)
    assert any(a[n] != b[n] for n in a if n in b), "no image file differs from the run with another body force: the file comparison is blind"
    print(f"control: {describe_difference(d)}")

@pytest.mark.full
def test_halo_restore_graphics_on_then_off(gfx, device, work):
    ref = reference_off(gfx, device, work, "8")
    r = restart_halo_case(gfx, device, work[0], "val5_on_off", image_kw("drop", "raster", EVERY), [])
    check_halo(r, True)
    check_device(device, r["first"], None)
    check_device(device, r["after"], r["first"])
    assert dev_names(r["after"]) == dev_names(ref.manifest), f"device of the reference run {dev_names(ref.manifest)}"
    assert any(n == "fields/f" for _, n in r["state"]), "precondition: the populations are compared"
    assert len(r["first_files"]) == FIRST // EVERY, f"frames of the first segment: {len(r['first_files'])}"
    assert len(list(r["img1"].glob("*.png"))) == FIRST // EVERY, "frames were written after the restart with graphics off"
    d = differences(ref.state, r["state"])
    assert not d, f"graphics on -> off: the restarted run differs from the uninterrupted run: {describe_difference(d)}"

@pytest.mark.full
def test_halo_restore_graphics_off_then_on(gfx, device, work):
    ref = reference(gfx, device, work, "8")
    rest = [images(gfx, work[0] / "val5_off_on" / "img2", **image_kw("drop", "raster", EVERY))]
    r = restart_halo_case(gfx, device, work[0], "val5_off_on", None, rest)
    check_halo(r, False)
    check_device(device, r["first"], None)
    check_device(device, r["after"], r["first"])
    assert dev_names(r["after"]) == dev_names(ref.manifest)
    d = differences(ref.state, r["state"])
    assert not d, f"graphics off -> on: the restarted run differs from the uninterrupted run: {describe_difference(d)}"
    a, b = files_after(ref.imgdir, FIRST), files_after(r["img2"], FIRST)
    assert sorted(a) == sorted(b) and len(a) == SECOND // EVERY, f"frames after the restart: {sorted(b)} against {sorted(a)}"
    bad = [n for n in a if a[n] != b[n]]
    assert not bad, f"{len(bad)} of the frames 110 .. 200 differ from the uninterrupted run: {bad[:3]}"

@pytest.mark.full
def test_halo_restore_controls_can_fail(gfx, device, work):
    ref = reference(gfx, device, work, "8")
    rest = [images(gfx, work[0] / "val5_ctl1" / "img2", **dict(image_kw("drop", "raster", EVERY), every=20))]
    r = restart_halo_case(gfx, device, work[0], "val5_ctl1", None, rest)
    a, b = files_after(ref.imgdir, FIRST), files_after(r["img2"], FIRST)
    assert sorted(a) != sorted(b), "frames at another interval have the names of the reference: the frame comparison is blind"
    r2 = restart_halo_case(gfx, device, work[0], "val5_ctl2", image_kw("drop", "raster", EVERY), [], after_restart=lambda sim: sim.set_parameter("body_force", (0.0, 0.0, -1e-4 * 1.001)))
    d = differences(reference_off(gfx, device, work, "8").state, r2["state"])
    assert d, "a restart with another body force is bit-identical to the uninterrupted run: the state comparison is blind"
    print("controls:", len(a), "reference frames,", len(b), "frames at every 20;", describe_difference(d))
