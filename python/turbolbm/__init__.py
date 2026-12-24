"""TurboLBM: a GPU lattice Boltzmann solver."""
import os as _os

_here = _os.path.dirname(_os.path.abspath(__file__))

try:
    from ._paths import dll_dirs as _dll_dirs, modules_dir as _built_modules
except ImportError:
    _dll_dirs, _built_modules = [], None

if hasattr(_os, "add_dll_directory"):
    for _d in [_here] + list(_dll_dirs):
        if _os.path.isdir(_d):
            try:
                _os.add_dll_directory(_d)
            except OSError:
                pass

def _find_modules_dir():
    """The folder of the core modules: the path CMake recorded in the build tree, else a `modules` folder inside this package (an installed package)."""
    for cand in (_built_modules, _os.path.join(_here, "modules")):
        if cand and _os.path.isdir(_os.path.join(cand, "lattice")):
            return cand
    return None

from . import _api  # noqa: E402
from ._turbolbm import __version__  # noqa: E402
_api._DEFAULT_MODULES_DIR = _find_modules_dir()

from ._api import (  # noqa: E402
    Units, SRT, TRT, MRT, Regularised, Cumulant, Subgrid, BodyForce, SyntheticTurbulence, Simulation, Body, Motion, FreeSurface,
    Sphere, Box, Cylinder, Cone, Torus, HalfSpace,
    Wall, MovingWall, VelocityInlet, EquilibriumBoundary, PressureOutlet, CharacteristicBoundary, RegularisedInlet, RegularisedOutlet, FreeSlip, Outflow, Periodic,
    Fields, Mesh, Probes, PlaneSample, Reduce, RunningStatistics, Images, Camera, Window, Slice, QCriterion,
    Thermal, Particles, ParticlesOutput, PhaseField,
    ConfigurationError, NumericalError, DeviceError, InternalError,
)

__all__ = [
    "Units", "SRT", "TRT", "MRT", "Regularised", "Cumulant", "Subgrid", "BodyForce", "SyntheticTurbulence", "Simulation", "Body", "Motion", "FreeSurface",
    "Sphere", "Box", "Cylinder", "Cone", "Torus", "HalfSpace",
    "Wall", "MovingWall", "VelocityInlet", "EquilibriumBoundary", "PressureOutlet", "CharacteristicBoundary", "RegularisedInlet", "RegularisedOutlet", "FreeSlip", "Outflow", "Periodic",
    "Fields", "Mesh", "Probes", "PlaneSample", "Reduce", "RunningStatistics", "Images", "Camera", "Window", "Slice", "QCriterion",
    "Thermal", "Particles", "ParticlesOutput", "PhaseField",
    "ConfigurationError", "NumericalError", "DeviceError", "InternalError",
]
