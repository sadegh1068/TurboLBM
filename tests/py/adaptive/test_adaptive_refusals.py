# sim.amr: what a run with adaptive tiles refuses, before any grid is built and for both forms of storage. Every case has a control: the same declarations without sim.amr are accepted.
import numpy as np
import pytest

AMR = dict(levels=1, block=4, buffer=2, u_ref=0.05, refine=0.05)

@pytest.fixture(autouse=True, params=["whole", "slots"])
def storage(request, monkeypatch):
    monkeypatch.setenv("TURBOLBM_AMR_TILES", request.param)

def box(lb, device, shape=(16, 16, 16), collision=None, **kw):
    if not any(isinstance(m, lb.PhaseField) for m in kw.get("modules", ())):   # it brings its own
        kw["collision"] = collision or lb.SRT(viscosity=0.05)
    return lb.Simulation(shape=shape, lattice="D3Q19", devices=device, **kw)

def add_refinement(lb, sim, out):
    sim.add_refinement((4, 4, 4), (12, 12, 12))

def implicit(lb, sim, out):
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())

def curved(lb, sim, out):
    sim.geometry.add(lb.Sphere((8.0, 8.0, 8.0), 2.2), kind="wall", interpolated=True)

def force(lb, sim, out):
    sim.geometry.add(lb.Sphere((8.0, 8.0, 8.0), 2.2), kind="wall", force=True)

def turbulence(lb, sim, out):
    sim.add(lb.SyntheticTurbulence(lo=(1, 1, 1), hi=(4, 14, 14), intensity=0.05, length_scale=3.0, convection=(0.03, 0, 0), n_modes=8))

def inlet_turbulence(lb, sim, out):
    sim.boundary("x-", lb.EquilibriumBoundary(1.0, (0.03, 0.0, 0.0)))
    sim.boundary("x+", lb.PressureOutlet(density=1.0))
    sim.add(lb.SyntheticTurbulence(lo=(0, 0, 0), hi=(1, 16, 16), intensity=0.05, length_scale=3.0, convection=(0.03, 0, 0), mode="velocity", n_modes=8))

def sponge(lb, sim, out):
    sim.boundary("x-", lb.VelocityInlet((0.03, 0.0, 0.0)))
    sim.boundary("x+", lb.PressureOutlet(density=1.0))
    sim.sponge("x+", 4)

def wall_function(lb, sim, out):
    sim.add(lb.Subgrid("wale"))
    sim.geometry.add(lb.Box((-1, -1, -1), (40, 40, 4.5)), kind="wall", wall_function=True)

def phase_field(lb, sim, out):
    sim.init("phi", "0.5 + 0.5*tanh(z - 8)")

def moving_body(lb, sim, out):
    sim.geometry.add(lb.Sphere((8.0, 8.0, 8.0), 2.2), kind="moving_wall", motion=lb.Motion(position=lambda t: (8.0, 8.0, 8.0 + 0.01 * t), point=(8.0, 8.0, 8.0)))

def images(lb, sim, out):
    sim.output.add(lb.Images(str(out / "img"), 10, cameras=[lb.Camera("a", position=(40, 40, 40), look_at=(8, 8, 8))], size=(64, 48)))

def slip(lb, sim, out):
    sim.boundary("y-", lb.FreeSlip())
    sim.boundary("y+", lb.FreeSlip())

def nothing(lb, sim, out):
    pass

FEATURES = {
    "add_refinement": (add_refinement, lambda lb: {}, "add_refinement"),
    "implicit walls": (implicit, lambda lb: {"wall_mode": "implicit"}, "wall_mode"),
    "curved walls": (curved, lambda lb: {}, "curved walls"),
    "force body": (force, lambda lb: {}, "force bodies"),
    "synthetic turbulence": (turbulence, lambda lb: {}, "synthetic turbulence"),
    "synthetic turbulence at an inlet": (inlet_turbulence, lambda lb: {}, "synthetic turbulence"),
    "sponge": (sponge, lambda lb: {}, "sponge"),
    "wall function": (wall_function, lambda lb: {"shape": (32, 32, 32), "collision": lb.Regularised(viscosity=0.001, sigma=0.9)}, "wall function"),
    "stochastic rounding": (nothing, lambda lb: {"storage": "f16s_sr"}, "_sr"),
    "strict": (nothing, lambda lb: {"policy": "strict"}, "strict"),
    "buoyancy": (nothing, lambda lb: {"modules": [lb.Thermal(tau=0.8, beta=1e-3, gravity=(0, 0, -1e-4))]}, "buoyancy"),
    "free surface": (lambda lb, sim, out: sim.fill(lb.Box((0, 0, 0), (16, 16, 8))), lambda lb: {"modules": [lb.FreeSurface(sigma=0.0)]}, "free surface"),
    "phase field": (phase_field, lambda lb: {"modules": [lb.PhaseField(rho_light=0.1, rho_heavy=1.0, nu_light=0.1, nu_heavy=0.1, sigma=1e-3, xi=4.0, mobility=0.1)]}, "phase"),
    "particles": (nothing, lambda lb: {"modules": [lb.Particles(capacity=16)]}, "particles"),
    "moving body": (moving_body, lambda lb: {}, "moving bodies"),
    "images": (images, lambda lb: {}, "image outputs"),
    "two arrays": (nothing, lambda lb: {"streaming": "two_array"}, "two_array"),
    "blocks": (nothing, lambda lb: {"blocks": (2, 1, 1)}, "block"),
    "free slip": (slip, lambda lb: {}, "wet faces"),
}

@pytest.mark.parametrize("what", FEATURES)
def test_refused_features(lb, device, tmp_path, what):
    build, options, text = FEATURES[what]
    for first in (False, True):   # sim.amr before and after the feature
        sim = box(lb, device, **options(lb))
        if first:
            sim.amr(**AMR)
        with pytest.raises((lb.ConfigurationError, ValueError), match="(?i)" + text) as e:
            build(lb, sim, tmp_path)
            if not first:
                sim.amr(**AMR)
            sim.finalize()
        print(what, "->", e.value)
    control = box(lb, device, **options(lb))
    build(lb, control, tmp_path)
    control.finalize()

def test_scalar_sensor_needs_thermal(lb, device):
    sim = box(lb, device)
    sim.amr(**(AMR | {"sensor": "scalar"}))
    with pytest.raises(lb.ConfigurationError, match="Thermal"):
        sim.finalize()

def test_buoyancy_is_not_switched_on_in_the_run(lb, device):
    sim = box(lb, device, modules=[lb.Thermal(tau=0.8, beta=0.0, gravity=(0, 0, -1e-4))])
    sim.amr(**AMR)
    sim.run(1)
    with pytest.raises((lb.ConfigurationError, ValueError), match="beta|buoyancy"):
        sim.set_parameter("beta", 1e-3)
    sim.run(1)
    assert np.isfinite(np.asarray(sim.field("u"))).all()

PARAMETERS = {
    "levels": (dict(levels=0), "levels"),
    "coarsen equal to refine": (dict(coarsen=0.05), "coarsen"),
    "coarsen above refine": (dict(coarsen=0.06), "coarsen"),
    "buffer equal to block": (dict(buffer=4), "buffer"),
    "odd block": (dict(block=5, shape=(20, 20, 20)), "block"),
    "small block": (dict(block=2, buffer=1), "block"),
    "shape": (dict(shape=(16, 18, 16)), "multiple"),
    "sensor": (dict(sensor="pressure"), "sensor"),
    "dwell": (dict(dwell=0), "dwell"),
    "u_ref": (dict(u_ref=0.0), "u_ref"),
    "refine": (dict(refine=float("nan")), "refine"),
    "max_tiles": (dict(max_tiles=[3, 4]), "max_tiles"),
    "no tiles": (dict(max_tiles=0), "max_tiles"),
    "region": (dict(region=((4, 4, 4), (4, 8, 8))), "region is empty"),
    "region without z": (dict(region=((4, 4), (8, 8))), "3 coordinates"),
    "region below a block": (dict(region=((2, 0, 0), (7, 16, 16))), "holds no whole block of 4 cells on axis 0"),
    "no list of tiles": (dict(max_tiles=[]), "max_tiles is an empty list"),
}

@pytest.mark.parametrize("what", PARAMETERS)
def test_refused_parameters(lb, device, what):
    par, text = PARAMETERS[what]
    par = dict(par)
    sim = box(lb, device, shape=par.pop("shape", (16, 16, 16)))
    with pytest.raises((lb.ConfigurationError, ValueError), match=text):
        sim.amr(**(AMR | par))
    control = box(lb, device)
    for key, v in (("levels", 1.9), ("block", 4.0), ("every", 0.5), ("buffer", 2.0), ("dwell", 1.5), ("max_tiles", 4.0), ("max_tiles", [4.5]), ("levels", True), ("region", ((0.5, 0, 0), (8, 8, 8)))):
        with pytest.raises(TypeError, match=f"amr: {key} must be an integer"):
            control.amr(**(AMR | {key: v}))
    control.amr(**AMR)
    with pytest.raises(lb.ConfigurationError, match="already"):
        control.amr(**AMR)
    for call in (lambda: control.amr_tiles(1.9), lambda: control.amr_field("u", 1.0), lambda: control.amr_composite("u", 0.5), lambda: control.amr_regrid(tiles={1.9: []})):
        with pytest.raises(TypeError, match="level must be an integer"):
            call()
