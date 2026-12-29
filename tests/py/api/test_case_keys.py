import inspect
from collections import defaultdict

import pytest

def kw(*callables):
    out = set()
    for c in callables:
        out |= {p for p in inspect.signature(c).parameters if p != "self"}
    return out

@pytest.fixture(scope="module")
def tables(lb):
    from turbolbm import _turbolbm as ext
    keys = list(ext._schema_keys())
    assert len(keys) == len(set(keys)) and len(keys) > 60
    t = defaultdict(set)
    for k in keys:
        table, _, key = k.rpartition(".")
        t[table].add(key)
    return t

def compare(py, toml, py_only, toml_only):
    assert py - toml == set(py_only), f"Python keywords without a key: {sorted(py - toml - set(py_only))}; listed but present as keys: {sorted(set(py_only) - (py - toml))}"
    assert toml - py == set(toml_only), f"keys without a Python keyword: {sorted(toml - py - set(toml_only))}; listed but present as keywords: {sorted(set(toml_only) - (toml - py))}"
    assert all(py_only.values()) and all(toml_only.values())

TRANSFORM_TABLES = {"geometry.transforms", "geometry.with.transforms", "fill.transforms", "fill.with.transforms"}
MESH_KEYS = {"path", "repair", "transforms"}
MESH_TOML_ONLY = {"transforms": "Python applies the transformations of a mesh by the methods scale, fit, rotate and at of lb.Mesh"}

def test_the_tables_are_the_known_ones(tables):
    assert set(tables) - TRANSFORM_TABLES == {"simulation", "simulation.collision", "simulation.units", "simulation.modules", "geometry", "geometry.with", "init", "boundary", "diagnostic", "output", "checkpoint", "particles",
                           "fill", "fill.with", "output.cameras", "sponge"}

def test_simulation_keys(lb, tables):
    compare(kw(lb.Simulation.__init__), tables["simulation"],
            py_only={"script": "the case file is the script of a run started by turbolbm-run; Python records its own script (IO-25)"},
            toml_only={"steps": "a case file says how long to run; Python calls run(n)"})

def test_collision_keys(lb, tables):
    compare(kw(lb.SRT.__init__, lb.TRT.__init__, lb.MRT.__init__, lb.Regularised.__init__, lb.Cumulant.__init__), tables["simulation.collision"],
            py_only={"projected": "SRT(projected=True) and TRT(projected=True) are the kinds SRT_PROJECTED and TRT_PROJECTED of the case file"},
            toml_only={"kind": "Python names the model by its class (SRT, TRT, MRT, Regularised: sigma = 1 is RR, any other value HRR; Cumulant)"})

def test_units_keys(lb, tables):
    compare(kw(lb.Units.__init__), tables["simulation.units"], py_only={}, toml_only={})

def test_module_keys(lb, tables):
    compare(kw(lb.Subgrid.__init__, lb.Thermal.__init__, lb.Particles.__init__, lb.FreeSurface.__init__, lb.PhaseField.__init__), tables["simulation.modules"], py_only={},
            toml_only={"kind": "Python names the module by its class (BodyForce, Subgrid, Thermal, Particles, FreeSurface, PhaseField)",
                       "vector": "Python: BodyForce(vector), the first positional argument of the class"})

SHAPES = ("Sphere", "Box", "Cylinder", "Cone", "Torus", "HalfSpace")

def test_geometry_keys(lb, tables):
    from turbolbm import _api
    shapes = [getattr(lb, n).__init__ for n in SHAPES + ("Mesh",)]
    compare(kw(*shapes, _api._Geometry.add), tables["geometry"],
            py_only={"motion": "moving bodies with a prescribed motion are not supported yet (IO-13); the case file has no such key yet",
                     "wall_function": "new and not validated for all flows; the case file has no such key yet"},
            toml_only={"op": "Python combines shapes with the operators | & -",
                       "with": "Python combines shapes with the operators | & -",
                       "name": "Python refers to a body by the handle that geometry.add returns; a case file by name", **MESH_TOML_ONLY})

def test_geometry_with_keys(lb, tables):
    shapes = [getattr(lb, n).__init__ for n in SHAPES + ("Mesh",)]
    compare(kw(*shapes), tables["geometry.with"] - {"shape", "op", "with"}, py_only={}, toml_only=MESH_TOML_ONLY)
    assert {"shape", "op", "with"} <= tables["geometry.with"]

def test_init_keys(lb, tables):
    compare(kw(lb.Simulation.init), tables["init"], py_only={}, toml_only={})

def test_boundary_keys(lb, tables):
    conds = [lb.Wall.__init__, lb.MovingWall.__init__, lb.VelocityInlet.__init__, lb.EquilibriumBoundary.__init__, lb.PressureOutlet.__init__, lb.CharacteristicBoundary.__init__,
             lb.RegularisedInlet.__init__, lb.RegularisedOutlet.__init__, lb.FreeSlip.__init__]
    compare(kw(lb.Simulation.boundary, *conds), tables["boundary"], py_only={}, toml_only={})

def test_sponge_keys(lb, tables):
    compare(kw(lb.Simulation.sponge), tables["sponge"], py_only={}, toml_only={})

def test_diagnostic_keys(lb, tables):
    compare(kw(lb.BodyForce.__init__), tables["diagnostic"],
            py_only={"target": "the body (a handle in Python, a geometry name or number in a case file: key `body`)"},
            toml_only={"kind": "Python names the diagnostic by its class (BodyForce)",
                       "body": "see `target`"})

def test_output_keys(lb, tables):
    compare(kw(lb.Fields.__init__, lb.ParticlesOutput.__init__, lb.Images.__init__), tables["output"],
            py_only={"q_criterion": "GFX-36: Python and C++ declare the Q surface; a case file has no key yet (as `slices`)",
                     "smooth_bodies": "GFX-37: a case file draws the default (smooth bodies); Python and C++ can switch it off"},
            toml_only={"kind": "Python names the output by its class (Fields, ParticlesOutput, Images)"})

def test_output_cameras_keys(lb, tables):
    compare(kw(lb.Camera.__init__), tables["output.cameras"], py_only={}, toml_only={})

def test_checkpoint_keys(lb, tables):
    compare(kw(lb.Simulation.checkpoint), tables["checkpoint"], py_only={}, toml_only={})

def test_particles_keys(lb, tables):
    from turbolbm import _api
    compare(kw(_api.ParticleHandle.add), tables["particles"], py_only={}, toml_only={"set": "Python names the particle set by sim.particles(name)"})

def test_fill_keys(lb, tables):
    shapes = [getattr(lb, n).__init__ for n in SHAPES]
    compare(kw(*shapes, lb.Simulation.fill) - {"shape"}, tables["fill"] - MESH_KEYS, py_only={},
            toml_only={"shape": "Python passes a shape object", "op": "Python combines shapes with the operators | & -", "with": "Python combines shapes with the operators | & -"})

def test_fill_with_keys(lb, tables):
    shapes = [getattr(lb, n).__init__ for n in SHAPES]
    compare(kw(*shapes), tables["fill.with"] - {"shape", "op", "with"} - MESH_KEYS, py_only={}, toml_only={})
    assert {"shape", "op", "with"} <= tables["fill.with"]
