import numpy as np
import pytest

from m67_front import DERIVED, KINDS, analytic_body_cells, body_cells, fluid_next_to_body, mask_rho, check_images_written, chunk_ends, describe_difference, differences, persistent, run_case

BLOCKS = {"1": (1, 1, 1), "8": (2, 2, 2)}
MODES = ("raster", "raytrace")
STEPS = 24
STEPS_FULL = 200
MOVE_V = 0.04
MOVE_STEPS = 28

def reference(gfx, device, work, kind, blocks, steps, moving=None):
    base, cache = work
    key = (kind, blocks, steps, moving)
    if key not in cache:
        cache[key] = run_case(gfx, device, base, f"off_{kind}_{blocks[0]}{blocks[1]}{blocks[2]}_{steps}_{moving}", kind, blocks, steps, None, moving=moving)
    return cache[key]

def derived_of(r, moving):
    ck = {k: v for k, v in r.state.items() if k[1] in DERIVED}
    host = dict(r.derived)
    info = None
    if moving is not None:
        st, host, info = mask_rho(dict(r.state), host, r.celltype)
        ck = {k: v for k, v in st.items() if k[1] in DERIVED}
    return ck, {(0, k): v for k, v in host.items()}, info

def i7_case(gfx, device, work, kind, mode, bkey, steps, every=1, moving=None):
    blocks = BLOCKS[bkey]
    off = reference(gfx, device, work, kind, blocks, steps, moving)
    on = run_case(gfx, device, work[0], f"on_{kind}_{mode}_{bkey}_{steps}_{every}_{moving}", kind, blocks, steps, (mode, every), moving=moving)
    nb = check_images_written(on, steps, every, mode, kind)
    assert off.time == on.time == steps
    assert set(off.state) == set(on.state), f"datasets: {sorted(set(off.state) ^ set(on.state))}"
    assert any(n == "fields/f" for _, n in off.state), "precondition: the populations are among the compared datasets"
    d = differences(persistent(off.state), persistent(on.state))
    assert not d, f"{kind}, {mode}, {bkey} block(s), {steps} steps, image every {every}: graphics on differs from graphics off: {describe_difference(d)}"
    refs = [("no output", off)]
    if moving is not None:
        refs.append(("field output, same cadence", run_case(gfx, device, work[0], f"fo_{kind}_{mode}_{bkey}_{steps}_{every}_{moving}", kind, blocks, steps, None, moving=moving, fields_every=every)))
    ck_on, host_on, info_on = derived_of(on, moving)
    if moving is not None:
        assert info_on["masked_host"] > 0, "no body cell masked: the moving body is not in the compared state"
        for label, r in (("without images", off), ("with images", on)):
            assert np.array_equal(info_on["mask_host"], body_cells(r.celltype)), f"the masked cells are not the moving_wall cells of the run {label}"
        for (b, name), a in on.state.items():
            if name == "fields/celltype":
                assert np.array_equal(body_cells(a), body_cells(off.state[(b, name)])), f"block {b}: the moving_wall cells of the checkpoints differ"
        n_expected = analytic_body_cells(steps, moving)
        assert abs(info_on["masked_host"] - n_expected) <= 8, f"{info_on['masked_host']} masked cells, the sphere of the scene has {n_expected}"
        assert info_on["masked_ckpt"] == info_on["masked_host"], f"masked cells: {info_on['masked_ckpt']} in the checkpoint datasets, {info_on['masked_host']} in the accessor array"
        n_near = fluid_next_to_body(info_on["mask_host"], on.celltype)
        assert n_near > 0, "no fluid cell next to the body is compared"
    for label, ref in refs:
        ck_ref, host_ref, _ = derived_of(ref, moving)
        d = differences(ck_ref, ck_on) + differences(host_ref, host_on)
        assert not d, f"{kind}, {mode}, {bkey} block(s), {steps} steps, image every {every}: derived fields with graphics on differ from the reference run ({label}): {describe_difference(d)}"
    if kind == "thermal":
        for k in off.particles:
            assert np.array_equal(off.particles[k], on.particles[k]), f"particle state {k} differs with the images on"
        assert on.particles["active"].sum() > 0, "precondition: the particle set is not empty"
    return off, on, nb

@pytest.mark.parametrize("bkey", list(BLOCKS))
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kind", KINDS)
def test_i7_front_end_fields_populations_and_particles_equal_with_images(gfx, device, work, kind, mode, bkey):
    i7_case(gfx, device, work, kind, mode, bkey, STEPS)

@pytest.mark.parametrize("bkey", list(BLOCKS))
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("every", [5, 3])
def test_i7_front_end_moving_body_with_an_image_interval_that_does_not_divide_the_update_interval(gfx, device, work, mode, bkey, every):
    off, on, nb = i7_case(gfx, device, work, "plain", mode, bkey, MOVE_STEPS, every=every, moving=MOVE_V)
    ends_off, ends_on = chunk_ends(off.log), chunk_ends(on.log)
    image_steps = set(range(every, MOVE_STEPS + 1, every))
    assert ends_off == [7, 14, 21, 28], f"chunk ends without images: {ends_off}"
    assert image_steps <= set(ends_on), f"chunk ends with images {ends_on} lack image steps {sorted(image_steps - set(ends_on))}"
    assert set(ends_on) - set(ends_off), "the image interval did not change a chunk end: the case does not test what it is for"
    assert all(7 * k in ends_on for k in (1, 2, 3, 4)), f"a re-voxelisation step is no chunk end with images: {ends_on}"
    def centre_x(ct):
        m = ((ct & 7) != 0)
        m[:, :, 0] = m[:, :, -1] = False
        i = np.nonzero(m)[0]
        assert i.size > 20, f"{i.size} cells of the moving body"
        return i.mean()
    assert abs(centre_x(off.celltype) - (8.0 + MOVE_V * MOVE_STEPS)) < 0.6, f"body centre x = {centre_x(off.celltype)}"
    assert np.array_equal(off.celltype, on.celltype)
    print(f"moving body, {mode}, {bkey} block(s), image every {every}: chunk ends without images {ends_off}, with images {ends_on}; {nb} non-background pixels")

def test_finding_f1_derived_fields_next_to_a_moving_body_equal_the_run_without_output(gfx, device, work):
    off = reference(gfx, device, work, "plain", BLOCKS["1"], MOVE_STEPS, MOVE_V)
    on = run_case(gfx, device, work[0], "f1_on", "plain", BLOCKS["1"], MOVE_STEPS, ("raster", 5), moving=MOVE_V)
    assert np.array_equal(off.celltype, on.celltype), "precondition: the same cell types"
    body = (off.celltype & 7) != 0
    assert body.sum() > 40, "precondition: a body"
    der = []
    for x in (off, on):
        dd = {k: v.copy() for k, v in x.derived.items()}
        dd["rho"][body] = 0.0
        der.append({(0, k): v for k, v in dd.items()})
    d = differences(*der)
    print("F-1:", [(x[1], x[2]) for x in d], "of", off.derived["rho"].size, "rho cells and", off.derived["u"].size, "u components")
    assert not d, "derived fields differ: " + describe_difference(d)

def test_precondition_the_ray_frame_shows_the_drop(gfx, device, work):
    from m67_front import SIZE, frame, make_sim, image_kw, images
    from wiring import sphere_mask
    out = {}
    for name, extra in (("surface", {}), ("nosurface", dict(iso=2.0))):
        sim = make_sim(gfx, device, "drop", BLOCKS["1"])
        kw = image_kw("drop", "raytrace", STEPS)
        kw.update(extra)
        sim.output.add(images(gfx, work[0] / f"pre_{name}", **kw))
        sim.run(STEPS)
        out[name] = frame(work[0] / f"pre_{name}", step=STEPS)
    n = int((out["surface"] != out["nosurface"]).any(axis=-1).sum())
    ref = int(sphere_mask(size=SIZE).sum())
    assert n >= 0.5 * ref, f"the ray frame with and without the surface differ in {n} pixels, the reference sphere has {ref}"

@pytest.mark.parametrize("kind", KINDS)
def test_i7_control_the_comparison_is_not_blind_and_the_runs_are_reproducible(gfx, device, work, kind):
    blocks = BLOCKS["8"]
    a = reference(gfx, device, work, kind, blocks, STEPS)
    b = run_case(gfx, device, work[0], f"off2_{kind}", kind, blocks, STEPS, None)
    assert not differences(a.state, b.state), "two identical runs differ: " + describe_difference(differences(a.state, b.state))
    c = run_case(gfx, device, work[0], f"perturbed_{kind}", kind, blocks, STEPS, None, perturb=True)
    d = differences(a.state, c.state)
    assert d, f"{kind}: a run with another initial value is bit-identical to the reference: the comparison is blind"
    print(f"{kind}: control: {describe_difference(d)}")

@pytest.mark.full
@pytest.mark.parametrize("bkey", list(BLOCKS))
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kind", KINDS)
def test_i7_front_end_200_steps(gfx, device, work, kind, mode, bkey):
    i7_case(gfx, device, work, kind, mode, bkey, STEPS_FULL)

@pytest.mark.full
@pytest.mark.parametrize("bkey", list(BLOCKS))
@pytest.mark.parametrize("mode", MODES)
def test_i7_front_end_moving_body_200_steps(gfx, device, work, mode, bkey):
    off, on, nb = i7_case(gfx, device, work, "plain", mode, bkey, STEPS_FULL, every=5, moving=MOVE_V)
    ends_off, ends_on = chunk_ends(off.log), chunk_ends(on.log)
    assert set(ends_on) - set(ends_off), "the image interval did not change a chunk end"
    print(f"moving body 200 steps, {mode}, {bkey} block(s): {len(ends_off)} chunks without images, {len(ends_on)} with")
