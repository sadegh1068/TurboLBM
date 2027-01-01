"""Pure-Python layer of TurboLBM over the nanobind module _turbolbm.

Declarations are recorded and handed to the C++ Simulation in declaration order at the first call that needs the finalised simulation. A BodyForce(body) diagnostic marks its body as a force body whatever the call order.
"""
from __future__ import annotations

import contextlib
import copy as _copy
import errno
import numbers
import os
import sys
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from . import _turbolbm as _ext

_DEFAULT_MODULES_DIR = None

ConfigurationError = _ext.ConfigurationError
ConfigurationError.__doc__ = "A combination of settings or a set-up that TurboLBM cannot use (many invalid single values raise ValueError instead); a subclass of RuntimeError."
NumericalError = _ext.NumericalError
NumericalError.__doc__ = "The run cannot continue numerically, for example after a failed health check; a subclass of ArithmeticError."
DeviceError = _ext.DeviceError
DeviceError.__doc__ = "An OpenCL failure, for example no usable device or a failed OpenCL call; a subclass of RuntimeError."
InternalError = _ext.InternalError
InternalError.__doc__ = "An internal consistency check failed, which points to a bug in TurboLBM; a subclass of RuntimeError."

def _script_path(script):
    """Resolve the case script to record: a path string or None.

    None means the running script: the file of __main__ when the process was started as `python case.py` (-m, python -c, pytest and interactive sessions record nothing). False records nothing; a path records that file.
    """
    if script is False:
        return None
    if script is not None:
        return os.path.abspath(os.fspath(script))
    main = sys.modules.get("__main__")
    f = getattr(main, "__file__", None)
    if not f or getattr(main, "__spec__", None) is not None or not str(f).lower().endswith(".py"):
        return None
    try:
        a = os.path.abspath(f)
        if not os.path.isfile(a):
            return None
    except (OSError, ValueError):
        return None
    return a

def _default_modules_dir():
    """The module folder of this package, or "" to let the C++ library read TURBOLBM_MODULES_DIR or search above itself."""
    return "" if os.environ.get("TURBOLBM_MODULES_DIR") else _DEFAULT_MODULES_DIR or ""

def _vec3(v, what="vector"):
    """Convert a sequence of 2 or 3 numbers to a list of 3 floats (a missing third component is 0)."""
    if isinstance(v, (str, bytes)) or not hasattr(v, "__len__") or len(v) not in (2, 3):
        raise TypeError(f"{what} must be a sequence of 2 or 3 numbers")
    try:
        out = [float(x) for x in v]
    except (TypeError, ValueError) as e:
        raise TypeError(f"{what} must be a sequence of numbers") from e
    return out + [0.0] * (3 - len(out))

def _axis(a):
    if isinstance(a, str):
        try:
            return float("xyz".index(a.lower()))
        except ValueError:
            raise ValueError(f"IO-1: axis '{a}' must be 'x', 'y' or 'z'") from None
    return float(a)

def _reserved(req, what):
    return NotImplementedError(f"{req}: {what}: not supported yet")

class Units:
    """Unit converter from three (SI, lattice) reference pairs: Units(length=(si, lat), velocity=(si, lat), density=(si, lat))."""

    def __init__(self, length, velocity, density):
        self._pairs = (tuple(length), tuple(velocity), tuple(density))
        self._u = _ext._Units(length, velocity, density)

    m = property(lambda self: self._u.m)
    kg = property(lambda self: self._u.kg)
    s = property(lambda self: self._u.s)

    def length(self, x): return self._u.length(x)
    def velocity(self, x): return self._u.velocity(x)
    def density(self, x): return self._u.density(x)
    def viscosity(self, x): return self._u.viscosity(x)
    def time(self, x): return self._u.time(x)
    def acceleration(self, x): return self._u.acceleration(x)
    def surface_tension(self, x): return self._u.surface_tension(x)
    def force_density(self, x): return self._u.force_density(x)

    re = staticmethod(_ext._Units.re)
    ma = staticmethod(_ext._Units.ma)
    we = staticmethod(_ext._Units.we)
    fr = staticmethod(_ext._Units.fr)
    ca = staticmethod(_ext._Units.ca)
    viscosity_for_re = staticmethod(_ext._Units.viscosity_for_re)
    velocity_for_re = staticmethod(_ext._Units.velocity_for_re)
    velocity_for_we = staticmethod(_ext._Units.velocity_for_we)
    velocity_for_fr = staticmethod(_ext._Units.velocity_for_fr)

    def __repr__(self):
        return f"Units(length={self._pairs[0]}, velocity={self._pairs[1]}, density={self._pairs[2]})"

class SRT:
    """Single-relaxation-time (BGK) collision.

    viscosity: kinematic viscosity in lattice units (cells^2 per step), > 0 (required). projected (default False) selects the projected variant, which cannot be used with free surface.
    """

    def __init__(self, viscosity: float, projected: bool = False) -> None:
        self.viscosity, self.projected = viscosity, projected

    def _to_cpp(self) -> Any:
        c = _ext._Collision()
        c.kind, c.viscosity = "SRT_PROJECTED" if self.projected else "SRT", float(self.viscosity)
        return c

class TRT:
    """Two-relaxation-time collision.

    viscosity: kinematic viscosity in lattice units (cells^2 per step), > 0 (required). magic (default 3/16) is the dimensionless magic parameter Lambda, in the open range (0, 100); None keeps the library default, also 3/16. projected (default False) selects the projected variant, which cannot be used with free surface.
    """

    def __init__(self, viscosity: float, magic: float | None = 3 / 16, projected: bool = False) -> None:
        self.viscosity, self.magic, self.projected = viscosity, magic, projected

    def _to_cpp(self) -> Any:
        c = _ext._Collision()
        c.kind, c.viscosity = "TRT_PROJECTED" if self.projected else "TRT", float(self.viscosity)
        if self.magic is not None:
            c.magic = float(self.magic)
        return c

class MRT:
    """Multiple-relaxation-time collision (D2Q9, D3Q15 and D3Q19).

    viscosity: kinematic viscosity in lattice units (cells^2 per step), > 0 (default 0.1). preset (default "trt") sets the other relaxation rates: "trt", "unity", "kr-d3q19-shearwave" (D3Q19 only) or "kr-d3q15-cavity" (D3Q15 only). bulk_viscosity (lattice units, default None: the rate of the preset) sets the bulk viscosity.
    """

    def __init__(self, preset: str = "trt", viscosity: float = 0.1, bulk_viscosity: float | None = None) -> None:
        self.preset, self.viscosity, self.bulk_viscosity = preset, viscosity, bulk_viscosity

    def _to_cpp(self) -> Any:
        c = _ext._Collision()
        c.kind, c.viscosity, c.preset = "MRT", float(self.viscosity), str(self.preset)
        if self.bulk_viscosity is not None:
            c.bulk_viscosity = float(self.bulk_viscosity)
        return c

class Regularised:
    """Regularised collision, recursive (RR) or hybrid recursive (HRR); D2Q9 and D3Q19 only.

    viscosity: kinematic viscosity in lattice units (cells^2 per step), > 0 (required). sigma (default 0.9) is the dimensionless hybrid parameter, 0 < sigma <= 1; 1 selects RR, a smaller value HRR (one block only).
    """

    def __init__(self, viscosity: float, sigma: float = 0.9) -> None:
        self.viscosity, self.sigma = viscosity, sigma

    def _to_cpp(self) -> Any:
        c = _ext._Collision()
        c.viscosity = float(self.viscosity)
        if float(self.sigma) == 1.0:
            c.kind = "RR"
        else:
            c.kind, c.sigma = "HRR", float(self.sigma)
        return c

class Cumulant:
    """Cumulant collision (D3Q19 and D3Q27).

    viscosity: kinematic viscosity in lattice units (cells^2 per step), > 0 (required). bulk_rate (default 1.0, also used for None) is the dimensionless bulk relaxation rate, 0 < bulk_rate < 2.
    """

    def __init__(self, viscosity: float, bulk_rate: float | None = 1.0) -> None:
        self.viscosity, self.bulk_rate = viscosity, bulk_rate

    def _to_cpp(self) -> Any:
        c = _ext._Collision()
        c.kind, c.viscosity = "CUMULANT", float(self.viscosity)
        if self.bulk_rate is not None:
            c.bulk_rate = float(self.bulk_rate)
        return c

class Subgrid:
    """Subgrid-scale turbulence model, for sim.add.

    model: "smagorinsky" (default) or "wale". constant is the dimensionless model constant: the Smagorinsky constant in [0, 1] (default 0.1) or the WALE constant C_w in [0, 4] (default 0.5).
    """

    def __init__(self, model="smagorinsky", constant=None):
        self.model = model
        self.constant = constant if constant is not None else (0.5 if str(model).lower() == "wale" else 0.1)

class SyntheticTurbulence:
    """Divergence-free synthetic turbulence generator (Kraichnan-Shur Fourier modes).

    mode="force": volumetric divergence-free Guo forcing inside [lo, hi] (level-0 cell coordinates).
    mode="velocity": perturbs EquilibriumBoundary / MovingWall inlet cells inside [lo, hi].
    """

    def __init__(
        self,
        lo,
        hi,
        intensity=0.05,
        length_scale=4.0,
        convection=(0.0, 0.0, 0.0),
        mode="force",
        ramp=(0.0, 0.0, 0.0),
        n_modes=64,
        seed=42,
        force_gain=1.0,
    ):
        self.lo = _vec3(lo, "lo")
        self.hi = _vec3(hi, "hi")
        self.intensity = float(intensity)
        self.length_scale = float(length_scale)
        self.convection = _vec3(convection, "convection")
        self.mode = str(mode)
        self.ramp = _vec3(ramp, "ramp")
        self.n_modes = int(n_modes)
        self.seed = int(seed)
        self.force_gain = float(force_gain)

    def _to_cpp(self):
        c = _ext._SyntheticTurbulence()
        c.lo = self.lo
        c.hi = self.hi
        c.intensity = self.intensity
        c.length_scale = self.length_scale
        c.convection = self.convection
        c.mode = self.mode
        c.ramp = self.ramp
        c.n_modes = self.n_modes
        c.seed = self.seed
        c.force_gain = self.force_gain
        return c

    def __repr__(self):
        return (
            f"SyntheticTurbulence(lo={tuple(self.lo)}, hi={tuple(self.hi)}, "
            f"intensity={self.intensity}, length_scale={self.length_scale}, "
            f"convection={tuple(self.convection)}, mode={self.mode!r}, n_modes={self.n_modes})"
        )

class BodyForce:
    """Body force or force diagnostic; the argument decides.

    BodyForce(vector) is a body force (sim.add). BodyForce(body, every=100, flush=1000, name=None) is a force diagnostic (sim.diagnostics.add).
    """

    def __init__(self, target, every=None, flush=1000, name=None, start=0):
        if isinstance(target, Body):
            self.body, self.vector = target, None
        else:
            self.body, self.vector = None, _vec3(target, "the body force")
        self.every, self.flush, self.name, self.start = every, flush, name, start

class FreeSurface:
    """Free-surface model, for modules=[...] or sim.add.

    sigma, mark_epsilon and velocity_clamp are the initial values of the run parameters of the same names. curvature=True adds the module free_surface.curvature (field `curvature`). init_repair is "demote" (default) or "promote".

    Surface tension on moving drops has a limit: a small, slow drop gets a wrong speed and can stop in free flight, also on a fine grid. Use sigma > 0 for drops only if We = rho u^2 R / sigma (from rest: Bo = rho g R^2 / sigma) is at least 5 and at least half the drop radius R in cells, and, for a drop with a starting speed, u R / nu is below about 50. Otherwise use PhaseField. Numbers and an example: docs/VALIDATION.md, "Moving drops with surface tension".
    """

    def __init__(self, sigma=0.0, mark_epsilon=0.01, velocity_clamp=0.57735027, curvature=False, init_repair="demote"):
        self.sigma, self.mark_epsilon, self.velocity_clamp, self.curvature = float(sigma), float(mark_epsilon), float(velocity_clamp), bool(curvature)
        self.init_repair = str(init_repair)

    def _to_cpp(self):
        c = _ext._FreeSurface()
        c.sigma, c.mark_epsilon, c.velocity_clamp, c.curvature = self.sigma, self.mark_epsilon, self.velocity_clamp, self.curvature
        c.init_repair = self.init_repair
        return c

    def _apply(self, o):
        if o.free_surface is not None:
            raise ConfigurationError("ARCH-26: the module FreeSurface is declared twice")
        o.free_surface = self._to_cpp()

    def __repr__(self):
        return f"FreeSurface(sigma={self.sigma}, mark_epsilon={self.mark_epsilon}, velocity_clamp={self.velocity_clamp}, curvature={self.curvature}, init_repair={self.init_repair!r})"

class PhaseField:
    """Two-phase phase-field model, in lattice units, for modules=[...] or sim.add.

    D2Q9 and D3Q19 only. It replaces the lattice and collision modules (the Simulation's collision is not used). Set the initial phase field with sim.init("phi", ...); it is 0 (light fluid) where nothing is declared. The outputs add phi and p (the pressure rho cs^2 p*).
    """

    def __init__(self, rho_light, rho_heavy, nu_light, nu_heavy, sigma, xi, mobility, gravity=(0, 0, 0)):
        self.rho_light, self.rho_heavy, self.nu_light, self.nu_heavy = float(rho_light), float(rho_heavy), float(nu_light), float(nu_heavy)
        self.sigma, self.xi, self.mobility, self.gravity = float(sigma), float(xi), float(mobility), gravity

    def _to_cpp(self):
        p = _ext._PhaseField()
        p.rho_light, p.rho_heavy, p.nu_light, p.nu_heavy = self.rho_light, self.rho_heavy, self.nu_light, self.nu_heavy
        p.sigma, p.xi, p.mobility = self.sigma, self.xi, self.mobility
        p.gravity = _vec3(self.gravity, "gravity")
        return p

    def _apply(self, o):
        if o.phase_field is not None:
            raise ConfigurationError("ARCH-26: the module PhaseField is declared twice")
        o.phase_field = self._to_cpp()

class Body:
    """Handle of a body declared by sim.geometry.add."""

    def __init__(self, id, owner=None):
        self.id = int(id)
        self._owner = None if owner is None else weakref.ref(owner)

    def __repr__(self):
        return f"Body(id={self.id})"

class _Shape:
    type = ""

    def __init__(self, **args: Any) -> None:
        self._args = {k: v for k, v in args.items() if v is not None}
        self._op = "union"
        self._with = []

    def _combine(self, other: _Shape, op: str) -> _Shape:
        if not isinstance(other, _Shape):
            return NotImplemented
        if self._with and self._op != op:
            raise ValueError("IO-1: a boolean combination of shapes mixes operations; combine with one operation at a time")
        new = _copy.copy(self)
        new._op, new._with = op, self._with + [other]
        return new

    def __or__(self, other: _Shape) -> _Shape: return self._combine(other, "union")
    def __and__(self, other: _Shape) -> _Shape: return self._combine(other, "intersect")
    def __sub__(self, other: _Shape) -> _Shape: return self._combine(other, "subtract")

    def _to_cpp(self, si: bool = False) -> Any:
        s = _ext._ShapeSpec()
        s.type = self.type
        s.args = {k: ([float(x) for x in v] if hasattr(v, "__len__") else [float(v)]) for k, v in self._args.items()}
        s.op = self._op
        s.with_ = [w._to_cpp(si) for w in self._with]
        s.si = bool(si)
        return s

class Sphere(_Shape):
    """Solid sphere.

    center: 2 or 3 coordinates. radius: > 0. Lengths are in cells, or in metres when the shape is added with si=True.
    """

    type = "Sphere"

    def __init__(self, center: Sequence[float], radius: float) -> None:
        super().__init__(center=_vec3(center, "center"), radius=radius)

class Box(_Shape):
    """Axis-aligned solid box.

    lo, hi: the lower and upper corners, 2 or 3 coordinates each, lo <= hi on every axis. Lengths are in cells, or in metres when the shape is added with si=True.
    """

    type = "Box"

    def __init__(self, lo: Sequence[float], hi: Sequence[float]) -> None:
        super().__init__(lo=_vec3(lo, "lo"), hi=_vec3(hi, "hi"))

class Cylinder(_Shape):
    """Solid circular cylinder.

    center: 2 or 3 coordinates. radius: > 0. axis (default "z"): "x", "y", "z" or 0, 1, 2. length: total length along the axis, > 0, centred on center (default None: unbounded). Lengths are in cells, or in metres when the shape is added with si=True.
    """

    type = "Cylinder"

    def __init__(self, center: Sequence[float], radius: float, axis: str | float = "z", length: float | None = None) -> None:
        super().__init__(center=_vec3(center, "center"), radius=radius, axis=_axis(axis), length=length)

class Cone(_Shape):
    """Solid circular cone.

    base: centre of the base, 2 or 3 coordinates. axis: "x", "y", "z" or 0, 1, 2. radius: radius of the base, > 0. height: distance from the base to the tip along the axis, non-zero; a negative value points the tip towards the negative axis. Lengths are in cells, or in metres when the shape is added with si=True.
    """

    type = "Cone"

    def __init__(self, base: Sequence[float], axis: str | float, radius: float, height: float) -> None:
        super().__init__(base=_vec3(base, "base"), axis=_axis(axis), radius=radius, height=height)

class Torus(_Shape):
    """Solid torus.

    center: 2 or 3 coordinates. axis: the symmetry axis, "x", "y", "z" or 0, 1, 2. major: radius of the ring, >= 0. minor: radius of the tube, > 0. Lengths are in cells, or in metres when the shape is added with si=True.
    """

    type = "Torus"

    def __init__(self, center: Sequence[float], axis: str | float, major: float, minor: float) -> None:
        super().__init__(center=_vec3(center, "center"), axis=_axis(axis), major=major, minor=minor)

class HalfSpace(_Shape):
    """Solid half space on one side of a plane.

    point: a point on the plane, 2 or 3 coordinates. normal: a non-zero vector (2 or 3 components) that points out of the solid. Lengths are in cells, or in metres when the shape is added with si=True.
    """

    type = "HalfSpace"

    def __init__(self, point: Sequence[float], normal: Sequence[float]) -> None:
        super().__init__(point=_vec3(point, "point"), normal=_vec3(normal, "normal"))

class Mesh(_Shape):
    """Triangle mesh from a binary or ASCII STL or an OBJ file, usable as any shape.

    Booleans of meshes and other shapes work too. Mesh(path, repair=False).fit(64, axis="z").rotate("z", angle).at(center). The methods return a new Mesh and apply in call order, in the units of the declaration (metres with si=True); `angle` is in radians. The file is read when the shape is added to a simulation. On every grid, a refined patch included, the mesh covers the cells of the voxeliser in that grid's cells. repair=True resolves columns with an odd crossing count (a mesh that is not watertight, reported as a warning) by the vote of the two other axes.
    """
    type = "Mesh"

    def __init__(self, path: str | os.PathLike[str], repair: bool = False) -> None:
        super().__init__()
        if not isinstance(path, (str, os.PathLike)):
            raise TypeError("IO-4: path must be a str or os.PathLike")
        if not isinstance(repair, bool):
            raise TypeError("IO-5: repair must be True or False")
        self._path, self._repair, self._steps = os.path.abspath(os.fspath(path)), repair, []

    def _then(self, name: str, values: Sequence[float]) -> Mesh:
        if self._with:
            raise ValueError("IO-4: transform the mesh before combining it with other shapes (a transform of a combination would move the mesh only)")
        new = _copy.copy(self)
        new._steps = self._steps + [(name, [float(v) for v in values])]
        return new

    def scale(self, factor: float) -> Mesh:
        """Scale about the origin by `factor` (> 0)."""
        if isinstance(factor, bool) or not isinstance(factor, numbers.Real):
            raise TypeError("IO-4: scale needs a number")
        if not (np.isfinite(factor) and factor > 0):
            raise ValueError("IO-4: the scale factor must be finite and positive")
        return self._then("scale", [factor])

    def fit(self, extent: float | None = None, axis: str | float | None = None, height: float | None = None) -> Mesh:
        """Scale uniformly so that the extent along `axis` (default "z") is `extent`; fit(height=h) is fit(h, axis="z")."""
        if (extent is None) == (height is None):
            raise ValueError("IO-4: fit needs exactly one of extent and height")
        if height is not None:
            if axis is not None:
                raise ValueError("IO-4: fit(height=...) is along z; give extent and axis for another axis")
            extent = height
        axis = "z" if axis is None else axis
        if isinstance(extent, bool) or not isinstance(extent, numbers.Real):
            raise TypeError("IO-4: the extent of fit must be a number")
        if not (np.isfinite(extent) and extent > 0):
            raise ValueError("IO-4: the extent of fit must be finite and positive")
        a = _axis(axis)
        if a not in (0.0, 1.0, 2.0):
            raise ValueError("IO-4: the axis of fit must be 'x', 'y', 'z', 0, 1 or 2")
        return self._then("fit", [a, extent])

    def rotate(self, axis: str | Sequence[float], angle: float) -> Mesh:
        """Rotate by `angle` radians about `axis` ('x', 'y', 'z' or a vector) through the centre of the bounds, right-handed."""
        if isinstance(axis, str):
            v = [0.0, 0.0, 0.0]
            v[int(_axis(axis))] = 1.0
        else:
            v = _vec3(axis, "the rotation axis")
        if isinstance(angle, bool) or not isinstance(angle, numbers.Real):
            raise TypeError("IO-4: the rotation angle must be a number (radians)")
        if not np.isfinite(angle) or not any(v):
            raise ValueError("IO-4: the rotation needs a finite angle and a non-zero axis")
        return self._then("rotate", v + [angle])

    def at(self, center: Sequence[float]) -> Mesh:
        """Translate so that the centre of the bounds is `center`."""
        if isinstance(center, (str, bytes)) or not hasattr(center, "__len__"):
            raise TypeError("IO-4: center must be a sequence of 2 or 3 numbers")
        if len(center) not in (2, 3):
            raise ValueError("IO-4: center needs 2 or 3 numbers")
        c = _vec3(center, "center")
        if not np.all(np.isfinite(c)):
            raise ValueError("IO-4: center must be finite")
        return self._then("at", c)

    def _to_cpp(self, si: bool = False) -> Any:
        s = super()._to_cpp(si)
        s.path, s.transforms, s.repair = self._path, list(self._steps), self._repair
        return s

def _temperature(t, what="temperature"):
    """A temperature as a float or None."""
    if t is None:
        return None
    if isinstance(t, bool) or not isinstance(t, numbers.Real):
        raise TypeError(f"IO-29: {what} must be a number")
    return float(t)

class _Condition:
    kind = ""

    def __init__(self, velocity: Sequence[float] = (0.0, 0.0, 0.0), density: float = 1.0, temperature: float | None = None) -> None:
        self.velocity, self.density, self.temperature = _vec3(velocity, "velocity"), float(density), _temperature(temperature)

    def _to_cpp(self) -> Any:
        c = _ext._FaceCondition()
        c.kind, c.velocity, c.density = self.kind, self.velocity, self.density
        if self.temperature is not None:
            c.temperature = self.temperature
        return c

class Wall(_Condition):
    """Wall boundary: a given temperature makes the wall cells fixed-temperature cells, none makes them adiabatic."""
    kind = "Wall"

    def __init__(self, temperature: float | None = None) -> None:
        super().__init__(temperature=temperature)

class MovingWall(_Condition):
    """Wall face moving with a given velocity.

    velocity: 2 or 3 components in lattice units (cells per step), required. temperature: in lattice units (default None).

    Where faces meet whose walls move along themselves with different velocities, the shared edge and corner cells are at rest, which keeps the mass of a closed box constant. If one of the faces has a velocity normal to itself (more than 1e-6 of its largest component), such as a velocity inlet, these cells take the velocity of the face declared last. A plain wall wins over both.
    """

    kind = "MovingWall"

    def __init__(self, velocity: Sequence[float], temperature: float | None = None) -> None:
        super().__init__(velocity, temperature=temperature)

class VelocityInlet(_Condition):
    """Velocity inlet; the temperature is required when Thermal is declared."""
    kind = "VelocityInlet"

    def __init__(self, velocity: Sequence[float], temperature: float | None = None) -> None:
        super().__init__(velocity, temperature=temperature)

class EquilibriumBoundary(_Condition):
    """Equilibrium boundary at a given density and velocity; the temperature is required when Thermal is declared."""
    kind = "EquilibriumBoundary"

    def __init__(self, density: float, velocity: Sequence[float], temperature: float | None = None) -> None:
        super().__init__(velocity, density, temperature)

class Outflow(_Condition):
    """Convective outflow face of the phase field (PhaseField only; one face, one block)."""
    kind = "Outflow"

    def __init__(self) -> None:
        super().__init__()

class PressureOutlet(_Condition):
    """Pressure outlet face at a given density.

    density: in lattice units, > 0 (default 1.0).
    """

    kind = "PressureOutlet"

    def __init__(self, density: float = 1.0) -> None:
        super().__init__(density=density)

class CharacteristicBoundary(_Condition):
    """Regularised characteristic open face.

    sigma >= 0 is the relaxation coefficient. length > 0 (lattice cells) is the reference length (default: the box extent along the face normal). mach in [0, 1) is the constant Mach number of the face, density the far density. tangential_rate in [0, 1] is the relaxation of the tangential velocity at inflow (default sigma (1 - mach^2) c_s / length).
    """
    kind = "CharacteristicBoundary"

    def __init__(self, sigma: float = 0.25, length: float | None = None, mach: float = 0.0, density: float = 1.0, tangential_rate: float | None = None) -> None:
        super().__init__(density=density)
        self.sigma = float(sigma)
        self.length = None if length is None else float(length)
        self.mach = float(mach)
        self.tangential_rate = None if tangential_rate is None else float(tangential_rate)

    def _to_cpp(self) -> Any:
        c = super()._to_cpp()
        c.sigma, c.mach = self.sigma, self.mach
        if self.length is not None:
            c.length = self.length
        if self.tangential_rate is not None:
            c.tangential_rate = self.tangential_rate
        return c

class RegularisedInlet(_Condition):
    """Regularised velocity face (density from the known populations).

    `velocity` is the uniform velocity written into the field u at the face cells; it is an input read every step. For a profile, edit u at the face cells (sim.fields["u"]) after finalisation.
    """
    kind = "RegularisedInlet"

    def __init__(self, velocity: Sequence[float]) -> None:
        super().__init__(velocity)

class RegularisedOutlet(_Condition):
    """Regularised pressure face; the normal velocity comes from the known populations, the tangential velocity is 0."""
    kind = "RegularisedOutlet"

    def __init__(self, density: float = 1.0) -> None:
        super().__init__(density=density)

class FreeSlip(_Condition):
    """On-node free-slip (symmetry) face."""
    kind = "FreeSlip"

    def __init__(self) -> None:
        super().__init__()

class Periodic(_Condition):
    """Periodic face; faces without a condition are periodic too.

    It takes no parameters.
    """

    kind = "Periodic"

    def __init__(self) -> None:
        super().__init__()

class Thermal:
    """Thermal lattice.

    Give exactly one of alpha and tau (tau^T). T_ref defaults to T0, storage to the storage of the flow. Enables the thermal lattice of the dimension, and thermal.outlet when a pressure outlet exists.
    """

    def __init__(self, alpha=None, tau=None, beta=0.0, gravity=(0, 0, 0), T0=1.0, T_ref=None, storage=None):
        self.alpha, self.tau, self.beta, self.gravity, self.T0, self.T_ref, self.storage = alpha, tau, beta, gravity, T0, T_ref, storage

    def _to_cpp(self):
        t = _ext._Thermal()
        if self.alpha is not None:
            t.alpha = float(self.alpha)
        if self.tau is not None:
            t.tau = float(self.tau)
        t.beta, t.T0 = float(self.beta), float(self.T0)
        if self.T_ref is not None:
            t.T_ref = float(self.T_ref)
        t.gravity = _vec3(self.gravity, "gravity")
        if self.storage is not None:
            t.storage = str(self.storage)
        return t

    def _apply(self, opts):
        """Put the declaration into the options of the simulation (the one method a module class needs besides its entry in _MODULES)."""
        if opts.thermal is not None:
            raise ValueError("IO-29: module 'thermal' declared twice (one Thermal per simulation)")
        opts.thermal = self._to_cpp()

class Particles:
    """Particle set.

    kernel: phi2, phi3, phi4 or phi4c. integrator: euler or adams_bashforth. coupling: one_way or two_way. capacity=0 selects the default capacity.
    """

    def __init__(self, name="particles", kernel="phi2", integrator="euler", coupling="two_way", capacity=0):
        self.name, self.kernel, self.integrator, self.coupling, self.capacity = name, kernel, integrator, coupling, capacity

    def _to_cpp(self):
        p = _ext._Particles()
        p.name, p.kernel, p.integrator, p.coupling = str(self.name), str(self.kernel), str(self.integrator), str(self.coupling)
        p.capacity = int(self.capacity)
        return p

    def _apply(self, opts):
        if len(opts.particles) != 0:
            raise ValueError("IO-29: module 'particles' declared twice (one particle set per simulation)")
        opts.particles = [self._to_cpp()]

_MODULES = {"free_surface": FreeSurface, "particles": Particles, "thermal": Thermal}
_REFINEMENTS = ("free_surface.curvature",)

def _module_names():
    return ", ".join(sorted(_MODULES) + list(_REFINEMENTS))

def _apply_module(o, m):
    """Declare a module object or name on the C++ options `o` (the mechanism behind `modules=[...]` and sim.add). An object applies itself with `_apply(o)`; a name makes the object first."""
    if isinstance(m, str):
        if m == "free_surface.curvature":
            f = o.free_surface
            if f is None:
                raise ConfigurationError("ARCH-28: the module free_surface.curvature requires the module free_surface")
            f.curvature = True
            o.free_surface = f
            return
        cls = _MODULES.get(m)
        if cls is None:
            raise ConfigurationError(f"IO-29: unknown module name {m!r} (valid names: {_module_names()})")
        m = cls()
    if not hasattr(m, "_apply"):
        raise TypeError(f"IO-29: modules takes declarations or names of modules ({_module_names()}), not {type(m).__name__}")
    m._apply(o)

def _apply_modules(o, modules):
    """Declare modules=[...]: objects and names (a single one is accepted too). A name that refines another module (`.curvature`) is applied after the modules it requires."""
    mods = [modules] if isinstance(modules, str) or hasattr(modules, "_apply") else list(modules or ())
    for m in sorted(mods, key=lambda m: isinstance(m, str) and m in _REFINEMENTS):
        _apply_module(o, m)

class ParticlesOutput:
    """Particle output: positions and the listed attributes as point data, one file per sample step.

    Samples accumulate on the device and are flushed every `flush` samples (100 to 1000) and at the end of a run.
    """

    def __init__(self, path, particles="particles", attributes=("id",), every=1, flush=1000, formats=("vtkhdf",)):
        self.path, self.particles, self.every, self.flush = os.fspath(path), str(particles), every, flush
        self.attributes = [attributes] if isinstance(attributes, str) else list(attributes)
        self.formats = [formats] if isinstance(formats, str) else list(formats)

class Fields:
    """Field output: Fields(path, fields, every, box=None, stride=1, formats=("vtkhdf",), levels="root").

    levels="root": the unrefined grid, restricted to box and stride. levels="all": every level of a run with add_refinement or amr in one VTKHDF file of type OverlappingAMR (cell data), whose blocks may change from file to file. Not with box, stride or the format "vtk", and the run waits while the file is written. In 2D, level l has 2**l equal layers of cells in z, because the format needs cells of equal sides: its part of the file is 2**l times as large as the data of the run. The values are in SI units, or in the lattice units of the unrefined grid.
    """

    def __init__(self, path, fields, every, box=None, stride=1, formats=("vtkhdf",), levels="root"):
        self.path, self.fields, self.every, self.box, self.stride = os.fspath(path), list(fields), every, box, stride
        self.formats = [formats] if isinstance(formats, str) else list(formats)
        self.levels = levels

def _whole(what, v):
    """An integer, never a rounded float."""
    if isinstance(v, bool) or not isinstance(v, numbers.Integral):
        raise TypeError(f"{what} must be an integer, not {type(v).__name__} {v!r}")
    return int(v)

def _int_key(v, key, low=0):
    """An integer >= low for the key `key`. Another type (float, bool, text) raises TypeError and is never coerced; a value below `low` raises ConfigurationError."""
    if isinstance(v, bool) or not isinstance(v, numbers.Integral):
        raise TypeError(f"IO-30: {key} must be an integer, not {type(v).__name__} {v!r}")
    if int(v) < low:
        raise ConfigurationError(f"IO-30: {key} = {int(v)} must be at least {low}")
    return int(v)

def _real_key(v, key):
    if isinstance(v, bool) or not isinstance(v, numbers.Real):
        raise TypeError(f"IO-30: {key} must be a number, not {type(v).__name__} {v!r}")
    return float(v)

def _str_key(v, key, none=False):
    if v is None and none:
        return None
    if not isinstance(v, str):
        raise TypeError(f"IO-30: {key} must be a string, not {type(v).__name__} {v!r}")
    return v

def _floats_key(v, n, key):
    """A sequence of exactly n numbers for the key `key`, as a list of floats. A text or a non-sequence raises TypeError, a wrong length ConfigurationError."""
    if isinstance(v, (str, bytes)) or not hasattr(v, "__len__") or not hasattr(v, "__getitem__"):
        raise TypeError(f"IO-30: {key} must be a sequence of {n} numbers, not {type(v).__name__} {v!r}")
    if len(v) != n:
        raise ConfigurationError(f"IO-30: {key} must be a sequence of {n} numbers, not {v!r}")
    return [_real_key(x, key) for x in v]

class Camera:
    """Pinhole perspective camera, in lattice units and degrees.

    Its conditions are checked when the Images output that holds it is declared. A value of the wrong type is a TypeError.
    """

    def __init__(self, name, position, look_at, up=(0, 0, 1), fov=60.0, near=0.5):
        who = f"camera {name!r}"
        _str_key(name, "camera name")
        _floats_key(position, 3, f"{who}: position")
        _floats_key(look_at, 3, f"{who}: look_at")
        _floats_key(up, 3, f"{who}: up")
        _real_key(fov, f"{who}: fov")
        _real_key(near, f"{who}: near")
        self.name, self.position, self.look_at, self.up, self.fov, self.near = name, position, look_at, up, fov, near

    def _to_cpp(self):
        c = _ext._Camera()
        who = f"camera '{self.name}'"
        c.name = self.name
        c.position = _floats_key(self.position, 3, f"{who}: position")
        c.look_at = _floats_key(self.look_at, 3, f"{who}: look_at")
        c.up = _floats_key(self.up, 3, f"{who}: up")
        c.fov, c.near_distance = _real_key(self.fov, f"{who}: fov"), _real_key(self.near, f"{who}: near")
        return c

    def __repr__(self):
        return f"Camera({self.name!r}, {tuple(self.position)!r}, {tuple(self.look_at)!r}, up={tuple(self.up)!r}, fov={self.fov!r}, near={self.near!r})"

class Slice:
    """Axis-aligned plane coloured by a field.

    The plane passes through the cell centres of one layer. `position`: an int is a cell index, a float a fraction in [0, 1] of the extent along the axis. `field`: "u" (magnitude), "ux", "uy", "uz", "rho", "T", "phi" (phase field) or "fill" (free-surface fill level); a field the run does not have is refused at finalisation. `range`: (lo, hi), None for the default of the field. `colormap`: "viridis", "coolwarm" (diverging) or "grey". `opacity` in [0, 1] is screen-door transparency (a fixed pattern of pixels is drawn). Wall cells are shown by their faces, not by the slice.
    """

    def __init__(self, axis="z", position=0.5, field="u", range=None, colormap="viridis", opacity=1.0):
        self.axis, self.position, self.field, self.range, self.colormap, self.opacity = axis, position, field, range, colormap, opacity

    def _to_cpp(self):
        s = _ext._Slice()
        s.axis, s.field, s.colormap = _str_key(self.axis, "slices: axis"), _str_key(self.field, "slices: field"), _str_key(self.colormap, "slices: colormap")
        if isinstance(self.position, bool) or not isinstance(self.position, (int, float)):
            raise TypeError(f"GFX-34: slices: position must be an int (cell index) or a float (fraction), not {type(self.position).__name__} {self.position!r}")
        s.position, s.fraction = float(self.position), isinstance(self.position, float)
        if self.range is not None:
            s.range = _floats_key(self.range, 2, "slices: range")
        s.opacity = _real_key(self.opacity, "slices: opacity")
        return s

    def __repr__(self):
        return f"Slice({self.axis!r}, {self.position!r}, {self.field!r}, range={self.range!r}, colormap={self.colormap!r}, opacity={self.opacity!r})"

class QCriterion:
    """Isosurface of the Q-criterion.

    Draws the surface Q = value of Q = 1/2 (|Omega|^2 - |S|^2) of the velocity gradient (central differences in lattice units, one-sided next to walls) by marching cubes, coloured by |u| through `colormap` over `range` (None: (0, 0.1)). `value` is q0 in [1e-12, 1e3] in lattice units (None: 2e-6). Not available in a free-surface run, together with `scalar`, or on a flat grid. In lb.Window: Q switches it, = or numpad + and - multiply or divide q0 by 2, with Shift (or ] and [, or Ctrl with the wheel) by 1.25.
    """

    def __init__(self, value=None, range=None, colormap="viridis"):
        self.value, self.range, self.colormap = value, range, colormap

    def _to_cpp(self):
        q = _ext._QCriterion()
        if self.value is not None:
            q.value = _real_key(self.value, "q_criterion: value")
        q.colormap = _str_key(self.colormap, "q_criterion: colormap")
        if self.range is not None:
            q.range = _floats_key(self.range, 2, "q_criterion: range")
        return q

    def __repr__(self):
        return f"QCriterion(value={self.value!r}, range={self.range!r}, colormap={self.colormap!r})"

class Images:
    """Offline image output: one file per camera at every multiple of `every` steps.

    Files are `<path>/<name>_<camera>_<step, 10 digits>.<format>`. `slices`: a list of at most 3 lb.Slice, drawn on the device into the same depth test as walls, isosurface and tracers. `q_criterion`: an lb.QCriterion surface. `smooth_bodies`: the stationary wall shapes of sim.geometry.add (all but boxes) are drawn as the smooth surface of their signed distance instead of the cube faces of their wall cells; False draws the cube faces (picture only; for smooth walls in the flow use interpolated=True in sim.geometry.add). The keyword `outline` is reserved and refuses any value but None. A value of the wrong type is a TypeError (never coerced); a value out of range is a ConfigurationError.
    """

    def __init__(self, path, every, cameras, name="frame", size=(640, 480), mode="raster", scalar=None, iso=0.5, walls=True, tracers=None, colour_by=None, range=(0.0, 1.0), depth=1, refractive_index=1.333,
                 surface_colour=(0.3, 0.5, 0.9), wall_colour=(0.6, 0.6, 0.6), tracer_colour=(1.0, 1.0, 1.0), terminal_colour=(0.1, 0.2, 0.5), sky=((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), format="png",
                 outline=None, slices=None, q_criterion=None, smooth_bodies=True):
        self.path, self.every, self.cameras, self.name, self.size, self.mode = os.fspath(path), every, list(cameras), name, size, mode
        self.scalar, self.iso, self.walls, self.tracers, self.colour_by, self.range, self.depth = scalar, iso, walls, tracers, colour_by, range, depth
        self.refractive_index, self.surface_colour, self.wall_colour, self.tracer_colour, self.terminal_colour, self.sky, self.format = refractive_index, surface_colour, wall_colour, tracer_colour, terminal_colour, sky, format
        self.outline, self.slices, self.q_criterion, self.smooth_bodies = outline, slices, q_criterion, smooth_bodies

    def _to_cpp(self):
        if self.outline is not None:
            raise ConfigurationError("IO-30: key outline: the outline of the domain and the blocks is deferred (GFX-33)")
        if isinstance(self.sky, (str, bytes, os.PathLike)):
            raise ConfigurationError("IO-30: key sky: a sky given as an image path is deferred (GFX-33); the procedural sky takes two colours ((r, g, b), (r, g, b))")
        i = _ext._Images()
        i.path = self.path
        i.every = _int_key(self.every, "every")
        if not all(isinstance(c, Camera) for c in self.cameras):
            raise TypeError("IO-30: cameras must be a list of lb.Camera")
        i.cameras = [c._to_cpp() for c in self.cameras]
        i.name, i.mode, i.format = _str_key(self.name, "name"), _str_key(self.mode, "mode"), _str_key(self.format, "format")
        if isinstance(self.size, (str, bytes)) or not hasattr(self.size, "__len__"):
            raise TypeError(f"IO-30: size must be a pair of integers, not {type(self.size).__name__} {self.size!r}")
        if len(self.size) != 2:
            raise ConfigurationError(f"IO-30: size must be a pair of integers, not {self.size!r}")
        i.size = [_int_key(self.size[0], "size"), _int_key(self.size[1], "size")]
        if self.scalar is not None:
            i.scalar = _str_key(self.scalar, "scalar")
        if self.tracers is not None:
            i.tracers = _str_key(self.tracers, "tracers")
        if self.colour_by is not None:
            i.colour_by = _str_key(self.colour_by, "colour_by")
        if not isinstance(self.walls, bool):
            raise TypeError(f"IO-30: walls must be a bool, not {type(self.walls).__name__} {self.walls!r}")
        i.walls = self.walls
        i.iso, i.refractive_index = _real_key(self.iso, "iso"), _real_key(self.refractive_index, "refractive_index")
        i.range = _floats_key(self.range, 2, "range")
        i.depth = _int_key(self.depth, "depth")
        i.surface_colour = _floats_key(self.surface_colour, 3, "surface_colour")
        i.wall_colour = _floats_key(self.wall_colour, 3, "wall_colour")
        i.tracer_colour = _floats_key(self.tracer_colour, 3, "tracer_colour")
        i.terminal_colour = _floats_key(self.terminal_colour, 3, "terminal_colour")
        if not hasattr(self.sky, "__len__") or len(self.sky) != 2:
            raise ConfigurationError(f"IO-30: sky must be two colours (nadir, zenith), not {self.sky!r}")
        i.sky = [_floats_key(self.sky[0], 3, "sky"), _floats_key(self.sky[1], 3, "sky")]
        if self.slices is not None:
            if isinstance(self.slices, (str, bytes)) or not hasattr(self.slices, "__iter__") or not all(isinstance(s, Slice) for s in self.slices):
                raise TypeError(f"GFX-34: slices must be a list of lb.Slice, not {self.slices!r}")
            i.slices = [s._to_cpp() for s in self.slices]
        if self.q_criterion is not None:
            if not isinstance(self.q_criterion, QCriterion):
                raise TypeError(f"GFX-36: q_criterion must be an lb.QCriterion or None, not {self.q_criterion!r}")
            i.q_criterion = self.q_criterion._to_cpp()
        if not isinstance(self.smooth_bodies, bool):
            raise TypeError(f"GFX-37: smooth_bodies must be a bool, not {type(self.smooth_bodies).__name__} {self.smooth_bodies!r}")
        i.smooth_bodies = self.smooth_bodies
        return i

    def __repr__(self):
        return f"Images({self.path!r}, {self.every!r}, {self.cameras!r}, name={self.name!r}, size={tuple(self.size)!r}, mode={self.mode!r})"

class Window:
    """Live window, declared with sim.output.add(lb.Window(...)) before the run.

    A native Win32 window (Windows only; NotImplementedError elsewhere) shows a frame every `every` steps, rendered on the device at a step boundary; the solver is never held longer than one frame. `camera`: an lb.Camera for the start view (None: the whole domain). `mode`: "raster" or "ray" ("raytrace"). `slices`: a list of at most 3 lb.Slice. The other keywords are the drawing keys of lb.Images (scalar, iso, walls, tracers, colour_by, range, depth, refractive_index, surface_colour, wall_colour, tracer_colour, terminal_colour, sky, q_criterion, smooth_bodies). `headless=True` (or TURBOLBM_WINDOW_HEADLESS=1 when None) opens no window and runs the same render path (for tests).

    Mouse: left drag orbits, wheel zooms, right drag or the arrow keys pan.
    Keys: P pauses or resumes stepping, Space switches slices on or off, X, Y, Z set the axis of the first slice, PageUp and PageDown move it, F selects its next field, R switches raster and raytrace, Q switches the Q-criterion surface (needs q_criterion), = or numpad + and - multiply or divide its value by 2 (with Shift, or ] and [, or Ctrl with the wheel: by 1.25), H shows or hides the key help.

    A colour bar shows the first slice; the title and a status line show the step, the rate in MLUPS and the slice. Closing the window ends the live view, not the run; sim.window_open tells whether it is open. After a run, sim.show() keeps the view turning until the window is closed.
    """

    _DRAWING = ("scalar", "iso", "walls", "tracers", "colour_by", "range", "depth", "refractive_index", "surface_colour", "wall_colour", "tracer_colour", "terminal_colour", "sky", "q_criterion", "smooth_bodies")

    def __init__(self, size=(960, 720), camera=None, every=10, mode="raster", slices=None, headless=None, **drawing):
        if sys.platform != "win32":
            raise NotImplementedError(f"GFX-35: lb.Window: the live window exists on Windows only (a native Win32 window with GDI); this platform is {sys.platform}")
        bad = sorted(set(drawing) - set(self._DRAWING))
        if bad:
            raise TypeError(f"Window() got unexpected keyword arguments {bad}; the drawing keys are {list(self._DRAWING)}")
        if camera is not None and not isinstance(camera, Camera):
            raise TypeError(f"GFX-35: camera must be an lb.Camera or None, not {type(camera).__name__}")
        self.size, self.camera, self.every, self.mode, self.slices, self.headless, self.drawing = size, camera, every, mode, slices, headless, dict(drawing)

    def _to_cpp(self):
        view = Images("", self.every, [] if self.camera is None else [self.camera], name="window", size=self.size, mode=self.mode, slices=self.slices, **self.drawing)
        w = _ext._Window()
        w.view = view._to_cpp()
        if self.headless is not None:
            if not isinstance(self.headless, bool):
                raise TypeError(f"GFX-35: headless must be a bool or None, not {type(self.headless).__name__}")
            w.headless = self.headless
        return w

    def __repr__(self):
        return f"Window(size={tuple(self.size)!r}, every={self.every!r}, mode={self.mode!r}, slices={self.slices!r})"

class Probes:
    """Probes: not available yet; creating one raises NotImplementedError."""

    def __init__(self, *args, **kwargs):
        raise _reserved("IO-11", "lb.Probes")

class PlaneSample:
    """Plane sampling: not available yet; creating one raises NotImplementedError."""

    def __init__(self, *args, **kwargs):
        raise _reserved("IO-11", "lb.PlaneSample")

class Reduce:
    """Reductions: not available yet; creating one raises NotImplementedError."""

    def __init__(self, *args, **kwargs):
        raise _reserved("IO-10", "lb.Reduce")

class RunningStatistics:
    """Running statistics: not available yet; creating one raises NotImplementedError."""

    def __init__(self, *args, **kwargs):
        raise _reserved("IO-12", "lb.RunningStatistics")

class _Rec:
    """Python-side record of a declared body."""

    def __init__(self, id, force):
        self.id, self.force = id, force

def _check_owner(sim, body):
    if not isinstance(body, Body):
        raise TypeError("a body (the result of sim.geometry.add) is needed")
    if body._owner is not None and body._owner() is not sim:
        raise ValueError(f"IO-13: body {body.id} was declared by another simulation")

class _Geometry:
    def __init__(self, sim):
        self._sim = sim

    def add(self, shape, kind="wall", velocity=None, motion=None, si=False, force=False, temperature=None, interpolated=False, wall_function=False):
        """wall_function=True: the wall takes the shear stress of the law of the wall (Reichardt, valid at every y+) from the velocity 5 cells off the wall (less in narrow gaps), for turbulent flow that the grid does not resolve at the wall; a number of 1 to 6 sets another distance. It needs Regularised with sigma of at most 0.9 and Subgrid("wale"), in a refined patch at least 10 cells of the patch between the wall and the edge of the patch, and switches interpolated=True on. It fades to plain no-slip where the first cell lies in the viscous sublayer (y+ below 2.5 to 5), where the flow next to the wall runs against the flow further out and where the pressure rises strongly along the wall, and leaves out corners, edges and thin gaps. See sim.wall_function(). interpolated=True: the links of the wall cells of the shape take linear interpolated bounce-back (kind wall; stationary walls only, one block, D2Q9 or D3Q19), so a curved body such as a Sphere or a Cylinder acts on the flow at its true surface instead of at the staircase of its cells (see examples/live_window_demo.py). lb.Images and lb.Window draw such shapes smooth either way (smooth_bodies=True; picture only)."""
        if not isinstance(shape, _Shape):
            raise TypeError("geometry.add needs a shape (Sphere, Box, Cylinder, Cone, Torus, HalfSpace, Mesh or a combination)")
        if not isinstance(interpolated, bool):
            raise TypeError("BND-18: interpolated must be True or False")
        sim = self._sim
        spec = shape._to_cpp(si)
        if isinstance(wall_function, bool):
            wall_function = 5.0 if wall_function else 0.0
        elif not isinstance(wall_function, numbers.Real):
            raise TypeError("BND-21: wall_function must be True, False or a distance in cells")
        elif not 1.0 <= float(wall_function) <= 6.0:
            raise ValueError("BND-21: the sampling distance of a wall function must be 1 to 6 cells")
        spec.interpolated = interpolated or wall_function > 0
        spec.wall_function = float(wall_function)
        if motion is not None:
            if temperature is not None and (callable(temperature) or not isinstance(temperature, numbers.Real) or isinstance(temperature, bool)):
                raise ValueError("EXT-50: the temperature of a moving body is a constant (a number): a table or a callable is not supported (IO-29)")
            return self._add_moving(spec, kind, velocity, motion, si, bool(force), _temperature(temperature))
        temp = _temperature(temperature, "the temperature of a body")
        vel = None if velocity is None else _vec3(velocity, "velocity")
        if sim._finalised:
            return Body(sim._c.geometry_add(spec, kind, vel, bool(force), temp).id, sim)
        rec = _Rec(len(sim._bodies) + 1, bool(force))

        def op(c):
            b = c.geometry_add(spec, kind, vel, rec.force, temp)
            if b.id != rec.id:
                raise InternalError(f"body numbering differs: Python {rec.id}, C++ {b.id}")
        op(sim._c)
        sim._bodies.append(rec)
        sim._log.append(op)
        return Body(rec.id, sim)

    def _add_moving(self, spec, kind, velocity, motion, si, force, temperature=None):
        """Add a body of kind moving_wall with a prescribed motion. With `si` the times are seconds and the lengths metres, converted here with the units of the simulation."""
        sim = self._sim
        if not isinstance(motion, Motion):
            raise NotImplementedError("IO-6: motion must be a lb.Motion (other forms of motion: not supported yet)")
        if str(kind).lower() != "moving_wall":
            raise ValueError(f"IO-6: a body with a motion has the kind 'moving_wall', not '{kind}'")
        if velocity is not None:
            raise ValueError("IO-6: a body with a motion takes its wall velocity from the motion; do not give `velocity`")
        if si and sim._units is None:
            raise ValueError("IO-2: a motion given in SI units needs the units option")
        cm = motion._to_cpp(sim._units if si else None)
        if sim._finalised:
            return Body(sim._c.geometry_add_moving(spec, cm, force, temperature).id, sim)
        rec = _Rec(len(sim._bodies) + 1, force)

        def op(c):
            b = c.geometry_add_moving(spec, cm, rec.force, temperature)
            if b.id != rec.id:
                raise InternalError(f"body numbering differs: Python {rec.id}, C++ {b.id}")
        op(sim._c)
        sim._bodies.append(rec)
        sim._log.append(op)
        return Body(rec.id, sim)

def _pad3(f):
    """Convert a position callable to a function returning three floats (a missing third component is 0)."""
    def pos(t):
        v = [float(x) for x in f(t)]
        if len(v) not in (2, 3):
            raise ValueError("IO-6: a position callable returns 2 or 3 numbers")
        return tuple(v + [0.0] * (3 - len(v)))
    return pos

class Motion:
    """Prescribed rigid motion of a body.

    position: a callable t -> (x, y, z) or a table (times, values) of 3-vectors. angle: a callable t -> radians or a table (times, values) of numbers. t is in steps (seconds with si=True in geometry.add), lengths in cells (metres with si=True). A point p0 of the shape (declared at rest) is at P + Rot(axis, angle(t)) (p0 - P) + position(t), with P = `point`. A callable is stored in checkpoints by its __name__ and must be given again to Simulation.restart(motions={name: fn}).
    """

    def __init__(self, position=None, angle=None, axis="z", point=(0.0, 0.0, 0.0), threshold=0.25):
        self.position, self.angle, self.threshold = position, angle, float(threshold)
        self.axis = int(_axis(axis))
        self.point = _vec3(point, "point")

    @staticmethod
    def _table(t, what):
        try:
            times, values = t
            return [float(x) for x in times], list(values)
        except (TypeError, ValueError) as e:
            raise TypeError(f"the {what} of a Motion is a callable or a table (times, values)") from e

    @staticmethod
    def _callable_name(f):
        return str(getattr(f, "__name__", "") or "callable")

    def _to_cpp(self, units=None):
        m = _ext._Motion()
        m.axis, m.threshold = self.axis, self.threshold
        length = 1.0 / units.m if units is not None else 1.0
        tscale = 1.0 / units.s if units is not None else 1.0
        m.point = [x * length for x in self.point]
        times = None
        if self.position is not None:
            if callable(self.position):
                f = self.position
                m.position_name = self._callable_name(f)
                m.set_position_fn(_pad3(f))
                m.time_unit, m.length_unit = (units.s, units.m) if units is not None else (1.0, 1.0)
            else:
                t, vals = self._table(self.position, "position")
                times = [x * tscale for x in t]
                m.position = [[x * length for x in _vec3(v, "position")] for v in vals]
        if self.angle is not None:
            if callable(self.angle):
                f = self.angle
                m.angle_name = self._callable_name(f)
                m.set_angle_fn(lambda t, f=f: float(f(t)))
                m.time_unit, m.length_unit = (units.s, units.m) if units is not None else (1.0, 1.0)
            else:
                t, vals = self._table(self.angle, "angle")
                t = [x * tscale for x in t]
                if times is not None and times != t:
                    raise ValueError("IO-6: the position and the angle tables of a Motion must have the same times")
                times = t
                m.angle = [float(v) for v in vals]
        if times is not None:
            m.times = times
        return m

class _Diagnostic:
    def __init__(self, sim, name):
        self._sim, self.name = sim, name

    def values(self):
        """Rows [t, Fx, Fy, Fz, Tx, Ty, Tz] of the force diagnostic, an (n, 7) float64 array (cumulative)."""
        return self._sim._do(lambda c: c.diagnostic_values(self.name))

class _Diagnostics:
    def __init__(self, sim):
        self._sim = sim

    def add(self, diag):
        if not isinstance(diag, BodyForce) or diag.body is None:
            raise TypeError("diagnostics.add needs a diagnostic: BodyForce(body, ...) (a BodyForce with a vector is a forcing: use sim.add)")
        sim, body = self._sim, diag.body
        _check_owner(sim, body)
        name = diag.name if diag.name is not None else f"force_{body.id}"
        every = 100 if diag.every is None else int(diag.every)
        flush, start = int(diag.flush), int(diag.start)

        def op(c):
            c.diagnostic_force(name, _cpp_body(body), every, flush, start)
        if sim._finalised:
            op(sim._c)
            return _Diagnostic(sim, name)
        if not 1 <= body.id <= len(sim._bodies):
            raise ValueError(f"IO-13: body {body.id} does not belong to this simulation")
        rec = sim._bodies[body.id - 1]
        was = rec.force
        try:
            if not was:
                rec.force = True
                sim._rebuild()
            op(sim._c)
        except BaseException:
            if not was:
                rec.force = False
                sim._rebuild()
            raise
        sim._log.append(op)
        return _Diagnostic(sim, name)

    def __getitem__(self, name):
        return _Diagnostic(self._sim, name)

class _Output:
    def __init__(self, sim):
        self._sim = sim

    def add(self, out):
        if isinstance(out, ParticlesOutput):
            a = (out.path, out.particles, out.attributes, int(out.every), int(out.flush), out.formats)
            self._sim._declare(lambda c: c.output_particles(*a))
            return
        if isinstance(out, Images):
            a = out._to_cpp()
            self._sim._declare(lambda c: c.output_images(a))
            return
        if isinstance(out, Window):
            w = out._to_cpp()
            self._sim._declare(lambda c: c.live_window(w))
            return
        if not isinstance(out, Fields):
            raise TypeError("output.add needs an output object: Fields(...), ParticlesOutput(...), Images(...) or Window(...)")
        box = None if out.box is None else (tuple(int(x) for x in out.box[0]), tuple(int(x) for x in out.box[1]))
        a = (out.path, out.fields, int(out.every), box, int(out.stride), out.formats, out.levels)
        self._sim._declare(lambda c: c.output_fields(*a))

class _Field:
    def __init__(self, sim, name):
        self._sim, self.name = sim, name

    def _read(self):
        sim = self._sim
        try:
            arr, element, valid = sim._do(lambda c: c.field_host(self.name))
        except ValueError as e:
            if "unknown field" in str(e):
                raise KeyError(str(e)) from None
            raise
        sim._valid[self.name] = sim._c.time if valid is None else valid
        return arr, element, valid

    @property
    def valid_time(self):
        """The time at which the array of the last host() read was valid; None before a read and after an edit (until the next host())."""
        return self._sim._valid.get(self.name)

    def host(self):
        """A copy of the field: (Nx, Ny, Nz) or (Nx, Ny, Nz, c), Fortran order, float32 (celltype: unsigned integer)."""
        return self._read()[0]

    @contextlib.contextmanager
    def edit(self):
        """Context manager yielding a writable copy; on exit the edit is uploaded to the device. An exception in the block uploads nothing."""
        base, element, valid = self._read()
        work = np.array(base, order="F", copy=True)
        yield work
        self._sim._do(lambda c: c.field_upload(self.name, base, work, element, valid))
        self._sim._valid[self.name] = None

class _FieldMap:
    def __init__(self, sim):
        self._sim = sim

    def __getitem__(self, name):
        return _Field(self._sim, str(name))

def _cpp_body(b):
    c = _ext._Body()
    c.id = b.id
    return c

def _points(a, what):
    """An array of n points as a list of n lists of 3 floats."""
    arr = np.asarray(a, dtype=np.float64)
    if arr.ndim == 1 and arr.size in (2, 3):
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] not in (2, 3):
        raise ValueError(f"IO-26: {what} must be an array of shape (n, 3) (or (n, 2) in two dimensions)")
    if arr.shape[1] == 2:
        arr = np.concatenate([arr, np.zeros((arr.shape[0], 1))], axis=1)
    return arr.tolist()

class ParticleHandle:
    """Handle of a particle set, from sim.particles(name): add, set_force, positions, ids, active, counters. Reads happen between steps, one transfer each."""

    def __init__(self, sim, name):
        self._sim, self.name = sim, str(name)

    def add(self, positions, kind="tracer", force=None, si=False):
        """Create particles at the positions ((n, 3) array, lattice coordinates or metres with si=True).

        kind is "tracer" or "force". "force" requires an (n, 3) array F_p; for a buoyant particle a usual choice is F_p = (rho_p - rho_f) V_p g with V_p = pi d_p^3 / 6, d_p <= 1 cell, in lattice units (the particle still moves with the fluid). Ids follow the order of creation.
        """
        pos = _points(positions, "positions")
        frc = [] if force is None else _points(force, "force")
        name, kind, si = self.name, str(kind), bool(si)
        self._sim._declare(lambda c: c.particles(name).add(pos, kind, frc, si))

    def set_force(self, ids, forces):
        i = [int(x) for x in np.asarray(ids).reshape(-1)]
        f = _points(forces, "forces")
        name = self.name
        self._sim._do(lambda c: c.particles(name).set_force(i, f))

    def positions(self):
        """(n, 3) float64 array of index + offset of the owned particles in ascending id (lattice coordinates)."""
        name = self.name
        return np.array(self._sim._do(lambda c: c.particles(name).positions()), dtype=np.float64).reshape(-1, 3)

    def ids(self):
        name = self.name
        return np.array(self._sim._do(lambda c: c.particles(name).ids()), dtype=np.int64)

    def active(self):
        name = self.name
        return np.array(self._sim._do(lambda c: c.particles(name).active()), dtype=np.uint8)

    def counters(self):
        """dict(lost_count=(walls, domain faces, outlets), lost_force=(3 floats), next_id=int)."""
        name = self.name
        c = self._sim._do(lambda c: c.particles(name).counters())
        return {"lost_count": tuple(int(v) for v in c.lost_count), "lost_force": tuple(float(v) for v in c.lost_force), "next_id": int(c.next_id)}

class Simulation:
    """A lattice Boltzmann simulation on a regular grid.

    shape: (Nx, Ny) or (Nx, Ny, Nz) in cells, each at least 1; a 2D lattice needs Nz = 1.
    lattice (default "D3Q19"): "D2Q9", "D3Q15", "D3Q19" or "D3Q27".
    collision: SRT, TRT, MRT, Regularised or Cumulant (default None: TRT with viscosity 0.1 in lattice units).
    storage (default "f32"): population storage, "f32", "f16s", "f16c", "f16s_sr" or "f16c_sr".
    devices (default "auto": the device named by TURBOLBM_DEVICE, else a GPU, else a CPU): "gpu", "cpu" or "<platform>:<device>"; a comma-separated list for several blocks.
    wall_mode (default "one_step"): reflection rule of the walls, "one_step" or "implicit".
    policy (default "auto"): "auto" or "strict"; "strict" refuses to recompute a stale derived field on read and turns some warnings into errors.
    units: an lb.Units for input in SI units (default None).
    health (default True): check during run() that the state is finite and not too fast.
    streaming: "two_array" or "inplace" (default None: in place).
    blocks (default (1, 1, 1)): number of blocks along x, y and z, each at least 1.
    modules_dir: folder of the kernel modules (default None: TURBOLBM_MODULES_DIR if set, else the folder of the package).
    script: case script to record; a path, False for none, or None (default) for the running script.
    modules: module declarations or names, such as Thermal(...) or "free_surface" (default None).
    """

    def __init__(self, shape: Sequence[int], lattice: str = "D3Q19",
                 collision: SRT | TRT | MRT | Regularised | Cumulant | None = None, storage: str = "f32",
                 devices: str = "auto", wall_mode: str = "one_step", policy: str = "auto",
                 units: Units | None = None, health: bool = True, streaming: str | None = None,
                 blocks: Sequence[int] = (1, 1, 1), modules_dir: str | os.PathLike[str] | None = None,
                 script: str | os.PathLike[str] | bool | None = None,
                 modules: str | FreeSurface | Thermal | Particles | PhaseField |
                 Iterable[str | FreeSurface | Thermal | Particles | PhaseField] | None = None) -> None:
        shape = tuple(int(n) for n in shape)
        if len(shape) == 2:
            shape = shape + (1,)
        if len(shape) != 3:
            raise ValueError("shape must have 2 or 3 entries")
        if any(n < 0 for n in shape):
            raise ValueError("shape entries must be positive")
        o = _ext._Options()
        o.shape = list(shape)
        o.lattice, o.storage, o.devices, o.wall_mode, o.policy, o.health = str(lattice), str(storage), str(devices), str(wall_mode), str(policy), bool(health)
        if collision is not None:
            if not hasattr(collision, "_to_cpp"):
                raise TypeError("collision must be SRT, TRT or MRT")
            o.collision = collision._to_cpp()
        if units is not None:
            if not isinstance(units, Units):
                raise TypeError("units must be a lb.Units")
            o.units = [tuple(map(float, p)) for p in units._pairs]
        o.blocks = [int(b) for b in blocks]
        _apply_modules(o, modules)
        if streaming is not None:
            o.streaming = str(streaming)
        o.modules_dir = _default_modules_dir() if modules_dir is None else os.fspath(modules_dir)
        sp = _script_path(script)
        if sp is not None:
            o.script = sp
        self._opts: Any = o
        self._init_state(_ext._Simulation(o), finalised=False)
        self._units: Units | None = units

    def _init_state(self, c: Any, finalised: bool) -> None:
        self._c: Any = c
        self._finalised: bool = finalised
        self._log: list[Callable[[Any], Any]] = []
        self._bodies: list[_Rec] = []
        self._valid: dict[str, Any] = {}
        self._units: Units | None = None
        self._failed: BaseException | None = None

    @classmethod
    def restart(cls, path: str | os.PathLike[str], script: str | os.PathLike[str] | bool | None = None,
                motions: Mapping[str, Callable[..., Any]] | None = None, blocks: Sequence[int] | None = None,
                images: Iterable[Images] | None = None, window: Window | None = None,
                modules_dir: str | os.PathLike[str] | None = None) -> "Simulation":
        """Continue from a checkpoint (a root directory gives the newest, ckpt_<step> that one).

        `script` is recorded as for Simulation (None: the running script; False: keep the stored one; a path: that file). `motions` maps the names of the callable motions of the checkpoint to the callables, called exactly as at declaration (a callable declared with si=True is given again in SI, seconds in and metres out; the units are stored in the checkpoint); a missing name is refused. A changed callable cannot be detected (only its name is stored), and a bit-identical restart holds only for a pure function of time. `blocks`: blocks per axis of the restarted run (None keeps the stored partition). `images`: None keeps the image outputs stored in the checkpoint; [] restarts without image outputs; a list of lb.Images replaces them. A restore that changes only the halo width (graphics on in one run, off in the other) needs no `blocks`. `window`: an lb.Window for the restarted run (a window is not stored in a checkpoint).

        Pass the same `modules_dir` used for the original run to keep custom kernels.
        None uses TURBOLBM_MODULES_DIR if set, otherwise the package modules.
        """
        p = os.fspath(path)
        if not os.path.exists(p):
            raise FileNotFoundError(errno.ENOENT, "no such checkpoint", p)
        sim = object.__new__(cls)
        sim._opts: Any = None
        fns = dict(motions or {})
        pos = {k: _pad3(f) for k, f in fns.items()}
        ang = {k: (lambda t, f=f: float(f(t))) for k, f in fns.items()}
        blk = None if blocks is None else [int(b) for b in blocks]
        imgs = None if images is None else [i._to_cpp() for i in images]
        if window is not None and not isinstance(window, Window):
            raise TypeError("GFX-35: window must be an lb.Window or None")
        win = None if window is None else window._to_cpp()
        modules = _default_modules_dir() if modules_dir is None else os.fspath(modules_dir)
        sim._init_state(_ext._Simulation.restart(p, _script_path(script) or "", pos, ang, blk, imgs, win, modules), finalised=True)
        return sim

    def _declare(self, op: Callable[[Any], Any]) -> None:
        """Apply a declaration to the C++ simulation at once; it is recorded only when C++ accepted it."""
        op(self._c)
        if not self._finalised:
            self._log.append(op)

    def _rebuild(self) -> None:
        """A new C++ simulation from the options and the accepted declarations (its declaration calls cannot be undone)."""
        c = _ext._Simulation(self._opts)
        for op in self._log:
            op(c)
        self._c = c

    def _do(self, fn: Callable[[Any], Any]) -> Any:
        """Finalise the C++ simulation if needed, then call fn(c). Only a failed finalisation rebuilds the C++ object; after a successful one it is never replaced."""
        if not self._finalised:
            try:
                self._c.finalize()
            except BaseException:
                self._rebuild()
                raise
            self._finalised = True
        return fn(self._c)

    def add(self, module: Any) -> None:
        """Add physics to the simulation, before the first run().

        module: BodyForce(vector), Subgrid(model, constant), FreeSurface(...), PhaseField(...), Thermal(...), Particles(...), SyntheticTurbulence(...) or the name of a module.
        """
        if isinstance(module, BodyForce):
            if module.vector is None:
                raise TypeError("sim.add(BodyForce(body)) is a diagnostic: use sim.diagnostics.add; sim.add takes BodyForce(vector)")
            v = module.vector
            self._declare(lambda c: c.add_body_force(v))
        elif isinstance(module, Subgrid):
            m, k = str(module.model), float(module.constant)
            self._declare(lambda c: c.add_subgrid(m, k))
        elif isinstance(module, SyntheticTurbulence):
            sc = module._to_cpp()
            self._declare(lambda c: c.add_synthetic_turbulence(sc))
        elif isinstance(module, str) or hasattr(module, "_apply"):
            if self._finalised:
                raise ConfigurationError("IO-1: sim.add of a module after finalisation")
            _apply_module(self._opts, module)
            self._rebuild()
        else:
            raise TypeError("sim.add needs a module: BodyForce(vector), Subgrid(model, constant), FreeSurface(...), Thermal(...), Particles(...) or a module name")

    def sponge(self, faces: str | Iterable[str], thickness: int, strength: float = 1.0, density: float = 1.0,
               velocity: Sequence[float] = (0.0, 0.0, 0.0)) -> None:
        """Add absorbing (sponge) layers on `faces` ("x-", ...); one call, one target. Call before finalisation.

        thickness >= 4 cells. strength: chi of every layer (0 <= chi < 4 / omega, SRT only). density, velocity: the target state (lattice units).
        """
        if self._finalised:
            raise ConfigurationError("IO-1: sim.sponge after finalisation")
        if self._opts.sponge is not None:
            raise ConfigurationError("BND-18: one sponge declaration per simulation (one call, one target)")
        if isinstance(faces, str):
            faces = [faces]
        sp = _ext._Sponge()
        sp.faces = [str(f) for f in faces]
        if isinstance(thickness, bool) or not isinstance(thickness, numbers.Integral) or thickness < 0:
            raise TypeError("BND-9: the sponge thickness must be a non-negative integer (cells)")
        sp.thickness = int(thickness)
        sp.strength = float(strength)
        sp.density = float(density)
        sp.velocity = _vec3(velocity, "velocity")
        self._opts.sponge = sp
        self._rebuild()

    def boundary(self, face: str, condition: _Condition) -> None:
        """Set the condition on one face of the box, before the first run().

        face: "x-", "x+", "y-", "y+", "z-" or "z+". condition: Wall, MovingWall, VelocityInlet, EquilibriumBoundary, PressureOutlet, CharacteristicBoundary, RegularisedInlet, RegularisedOutlet, FreeSlip, Outflow or Periodic. In a refined run, declare plain walls after inlets and outlets.
        """
        if not isinstance(condition, _Condition):
            raise TypeError("sim.boundary needs a condition: Wall, MovingWall, VelocityInlet, EquilibriumBoundary, PressureOutlet, CharacteristicBoundary, RegularisedInlet, RegularisedOutlet, FreeSlip, Outflow or Periodic")
        cc = condition._to_cpp()
        self._declare(lambda c: c.boundary(str(face), cc))

    def init(self, field: str, expression: str, si: bool = False, **constants: float) -> None:
        """Set the initial values of a field with a formula, before the first run().

        field: "rho", "u", "T" (with Thermal), "fill_level" (with FreeSurface) or "phi" (with PhaseField).
        expression: for example "1 + 0.01*sin(2*pi*x/Nx)"; for "u" one formula per direction, separated by commas. x, y and z are the indices of the cell, starting at 0; Nx, Ny and Nz are the numbers of cells. It can use pi, e, + - * / ** (not ^), comparisons, where(condition, a, b), sqrt, exp, log, log10, abs, floor, ceil, min, max, pow, atan2 and the trigonometric and hyperbolic functions.
        si: True for SI units (needs units). constants: further names in the formula, for example amplitude=0.01.
        """
        consts = {k: float(v) for k, v in constants.items()}
        self._declare(lambda c: c.init(str(field), str(expression), consts, bool(si)))

    def add_refinement(self, lo: Sequence[int], hi: Sequence[int], parent: int = 0) -> int:
        """Add a static 2:1 cell-centered refined box [lo, hi) in parent interior coordinates. Returns patch index (1, 2, ...).

        Leave at least one parent cell between the box and a moving wall or velocity inlet, and three between the box and a pressure outlet or an inlet with synthetic turbulence. Moving walls and pressure cells inside a box must be at least four fine cells away from its edge. Set-ups that break these rules are refused.

        TRT, and MRT with the preset "trt", can blow up next to a refined patch at low viscosity. Keep the viscosity of the unrefined grid at nu >= U sqrt(magic) / 2.4 and nu >= magic / 19.5, U being the largest velocity of the whole run (0.181 U and 0.0097 for the default magic 3/16), or use Regularised(sigma=1). At very low viscosity, sigma=1 can blow up as well, even without refinement. In a channel at Re_tau = 2000 with nu = 3.5e-5 on the finest grid, 0.9999 blew up and the default 0.9 kept running. warnings() reports a set-up below these limits, but it knows only the velocity at set-up: it cannot see a flow that speeds up later.
        """
        lo3 = [int(x) for x in lo]
        hi3 = [int(x) for x in hi]
        if len(lo3) == 2:
            lo3.append(0)
        if len(hi3) == 2:
            hi3.append(1)
        if len(lo3) != 3 or len(hi3) != 3:
            raise ValueError("add_refinement: lo and hi must have 2 (2D) or 3 (3D) integer coordinates")
        p = int(parent)
        res = []
        self._declare(lambda c: res.append(c.add_refinement(tuple(lo3), tuple(hi3), p)))
        return int(res[-1])

    def amr(self, levels: int = 1, block: int = 16, sensor: str = "vorticity", u_ref: float = 0.05, refine: float = 0.05, coarsen: float | None = None, every: int | None = None, buffer: int = 4, dwell: int = 2,
            max_tiles: int | Sequence[int] | None = None, region: tuple[Sequence[int], Sequence[int]] | None = None, fill: bool = True) -> None:
        """Adaptive refinement: fine tiles where a sensor finds that the flow needs them. A declaration: call it before the first run().

        levels: levels of tiles; each has half the cell size of the one below. block: cells per axis (of the level below) that one tile covers; even, at least 4, and the shape is a multiple of it.
        sensor: "vorticity" (|curl u| / u_ref), "gradient" (|grad u| / u_ref) or "scalar" (|grad T| / u_ref, with u_ref a temperature), per cell of the level that is examined: the change across one cell. refine=0.05 asks for about 20 cells across a shear layer. The default is for thin layers in calm surroundings; it refines most of a turbulent jet or wake, where 0.2 to 0.4 is the place to start.
        coarsen: below it a tile is switched off (None: refine / 2) after `dwell` evaluations in a row.
        every: steps between two evaluations; 0: only the start of the run and amr_regrid() choose tiles. None: the steps in which a feature with twice the velocity u_ref crosses the buffer, buffer / (2 u_ref 2^(levels - 1)), at most 80: 40 with the defaults; 16 for "scalar".
        buffer: cells around a feature that are refined too. The feature must not cross them between two evaluations. Keep it at 3 or more: an edge of the refined region closer than that to a thin layer disturbs it.
        max_tiles: the largest number of tiles in use, one int or one per level. None: every block, as far as the memory allows. Levels that fit are stored as one grid and take the memory of all their blocks, whatever max_tiles is, up to 85 % of the memory of a GPU together with the unrefined grid. Other levels take memory per tile. When a wanted block finds no tile the run warns: a feature that is refined in part only can give a larger error than no refinement.
        region: (lo, hi) in cells of the unrefined grid; only blocks inside are refined.
        fill: refine more blocks than the sensor asks for where that makes the run faster: a coarse gap that costs less than the edges around it, or the whole domain when most of it is refined (the sensor then looks less often). False: the blocks of the sensor alone.

        Walls at rest can lie in tiles. Blocks near another boundary (inlets, outlets, moving walls, fixed temperatures) are not refined. Curved walls (interpolated=True) and bodies that measure their force stay on the unrefined grid, with tiles at least 4 of its cells away. Synthetic turbulence at an inlet (mode="velocity") is made on the unrefined grid, which holds only eddies of at least a few of its cells; the tiles refine what arrives and add none of their own. Synthetic turbulence as a volume force, the wall function, wet faces and sponge layers cannot be used with adaptive refinement yet. Field outputs hold the unrefined grid, or every level with Fields(levels="all"). A checkpoint holds the tiles in use, and a restart goes on with the same bits as long as the levels are stored in the same form with room for as many tiles. On a device with another amount of memory this can change; the run then warns, because it can choose other tiles.
        Reading or changing the state between two run() calls costs about the time of one step, because the tiles are then averaged onto the cells below them.
        """
        a = _ext._Amr()
        a.levels, a.block, a.sensor, a.u_ref, a.refine = _whole("amr: levels", levels), _whole("amr: block", block), str(sensor), float(u_ref), float(refine)
        a.coarsen = None if coarsen is None else float(coarsen)
        a.every, a.buffer, a.dwell, a.fill = None if every is None else _whole("amr: every", every), _whole("amr: buffer", buffer), _whole("amr: dwell", dwell), bool(fill)
        cap = [] if max_tiles is None else [max_tiles] if isinstance(max_tiles, numbers.Real) else list(max_tiles)
        if max_tiles is not None and not cap:
            raise ValueError("amr: max_tiles is an empty list; give one number, one per level, or None")
        a.max_tiles = [min(_whole("amr: max_tiles", v), 2**32 - 1) for v in cap]
        if region is not None:
            lo, hi = ([_whole("amr: region", v) for v in p] for p in region)
            if len(lo) not in (2, 3) or len(hi) != len(lo) or min(lo + hi) < 0:
                raise ValueError("amr: region must be (lo, hi) with 2 (2D) or 3 (3D) integer coordinates >= 0")
            if len(lo) == 2:
                lo, hi = lo + [0], hi + [0]   # refused in 3D
            a.region = (tuple(lo), tuple(hi))
        self._declare(lambda c: c.amr(a))

    def _amr_dim(self) -> int:
        return 2 if self._c.patch_info(0).interior[2] == 1 else 3   # a 3D shape is a multiple of `block` on z

    def amr_regrid(self, tiles: Mapping[int, Iterable[Sequence[int]]] | None = None) -> None:
        """Choose the tiles now, between two runs: by the sensor, or tiles={level: [(i, j[, k]), ...]}, the blocks to refine.

        A level that is not named gets only the tiles that finer ones need; blocks that cannot be refined and max_tiles still apply. At the next multiple of `every` the sensor decides again; amr(every=0) keeps the choice. New tiles are filled from the level below.
        """
        choice = None
        if tiles is not None:
            choice = {}
            self.finalize()
            dim = self._amr_dim()
            for level, blocks in dict(tiles).items():
                level = _whole("amr_regrid: level", level)
                rows = [tuple(_whole("amr_regrid: tiles", v) for v in b) for b in blocks]
                if level < 1 or any(len(b) not in (dim, 3) or min(b) < 0 for b in rows):
                    raise ValueError("amr_regrid: tiles must map a level >= 1 to blocks of 2 (2D) or 3 (3D) indices >= 0")
                choice[level] = [b + (0,) * (3 - len(b)) for b in rows]
        self._do(lambda c: c.amr_regrid(choice))

    def amr_tiles(self, level: int) -> np.ndarray:
        """The blocks of `level` in use: int array (n, 2 or 3), ordered by i + nx (j + ny k)."""
        level = _whole("amr_tiles: level", level)
        t = self._do(lambda c: c.amr_tiles(level))
        return np.array(t, dtype=np.int64).reshape(-1, 3)[:, :self._amr_dim()]

    def amr_info(self) -> dict[str, Any]:
        """Dict: block, levels (level, tiles, capacity, candidates, cells, whole: stored as one grid), regrids, added, removed, dropped, blocked, cost, seconds.

        regrids, added and removed count after the start of the run. dropped (wanted blocks without a free tile) and blocked (wanted blocks that cannot be refined) are summed over the start and all regrids. cost estimates the time of a step with the present tiles over that on a uniform grid of the finest cells, from measurements on one GPU: above 1 the uniform grid is the faster one.
        """
        return self._do(lambda c: c.amr_info())

    def amr_field(self, name: str, level: int) -> tuple[np.ndarray, np.ndarray]:
        """(tiles, array): the tiles of amr_tiles(level) and their cells, (n, nx, ny, nz[, C]) with nz = 1 in 2D.

        Cell i of tile t is centred at t * block / 2**(level - 1) - 1/2 + (i + 1/2) / 2**level on each axis, in cells of the unrefined grid, whose cell i is centred at i. The values are in the lattice units of `level` (nu_t is 2**level times its value on the unrefined grid). A wall cell reads as fluid at rest.
        """
        level = _whole("amr_field: level", level)
        tiles, arr = self._do(lambda c: c.amr_field(str(name), level))
        return np.array(tiles, dtype=np.int64).reshape(-1, 3)[:, :self._amr_dim()], arr

    def amr_composite(self, name: str, level: int | None = None) -> np.ndarray:
        """The whole domain as one array (Nx, Ny, Nz[, C]) with the cells of `level` (None: the finest).

        Each cell has the value of the finest level, up to `level`, that covers it. For "rho", "u", "T", "nu_t" and "wale_nu_t", all in the lattice units of the unrefined grid; other fields are refused: read them per level. Refused above 2 GiB.
        """
        level = None if level is None else _whole("amr_composite: level", level)
        return self._do(lambda c: c.amr_composite(str(name), level))

    def _level_boxes(self) -> tuple[int, tuple[int, ...], list[tuple]]:
        """(dim, shape, boxes): boxes = [(level, lo, n, source)] from coarse to fine, lo and n in cells of the level, source a patch number or (level, tile number)."""
        self.finalize()
        patches = self.patches
        try:
            info = self.amr_info()
        except ValueError:   # no amr in this run
            info = None
        dim = self._amr_dim() if info else 3 if any(p["interior"][2] > 1 for p in patches) else 2
        boxes = [(p["level"], tuple(round((p["origin"][d] + 0.5) / p["dx"] - 0.5) for d in range(dim)), p["interior"][:dim], p["index"]) for p in patches]
        if info:
            w = 2 * info["block"]
            for row in info["levels"]:
                level = row["level"]
                boxes += [(level, tuple(int(v) * w for v in t), (w,) * dim, (level, i)) for i, t in enumerate(self.amr_tiles(level))]
        return dim, patches[0]["interior"], sorted(boxes, key=lambda b: b[0])

    @staticmethod
    def _unit_name(what: str, name: Any) -> str:
        """The name of a field whose factor between the units of the levels is known."""
        if str(name) not in ("rho", "u", "T", "nu_t", "wale_nu_t", "force_static"):
            raise ValueError(f"{what}: '{name}' has no conversion between the units of the levels; read it per level with field and amr_field")
        return str(name)

    def _box_values(self, name: str, source: Any, dim: int, cache: dict) -> np.ndarray:
        """The values of one box of _level_boxes, (nx, ny[, nz][, C]), in the lattice units of the unrefined grid. A level of tiles is read once per field."""
        if isinstance(source, tuple):
            level, i = source
            if (name, level) not in cache:
                cache[name, level] = self.amr_field(name, level)[1]
            v = cache[name, level][i]
        else:
            level, v = self._c.patch_info(source).level, self.field(name, source)
        if dim == 2:
            v = v[:, :, 0]
        power = {"nu_t": -1, "wale_nu_t": -1, "force_static": 1}.get(name, 0)
        return v if power * level == 0 else v * np.float32(2.0 ** (power * level))

    def amr_slice(self, axis: int | str, position: float, fields: str | Iterable[str], path: Any = None) -> list[dict[str, Any]]:
        """One plane through every level of a run with add_refinement or amr, for plots.

        axis: the normal, "x", "y" or "z" (or 0, 1, 2). position: in cells of the unrefined grid, whose cell i is centred at i. Each level gives its layer of cells that holds the plane. fields: a name or a list of names, of "rho", "u", "T", "nu_t", "wale_nu_t" and "force_static". In 2D, "z" gives the whole domain, "x" and "y" a line.
        Returns one dict per box (the unrefined grid, a patch or a block) that the plane cuts, from coarse to fine: level, dx, axes (the in-plane axes), position (of the cell centres), origin (the lower corner of the first cell, so that the edges are origin + dx * arange(n + 1)), covered (True where a later entry has finer values), and one array (n1, n2[, C]) per field in the lattice units of the unrefined grid.
        path: also writes them to this .npz file, as the arrays level, dx, position, origin, axes, covered_<i> and <name>_<i>.
        """
        a = "xyz".index(axis) if axis in ("x", "y", "z") else axis
        if a not in (0, 1, 2):
            raise ValueError("amr_slice: axis must be x, y or z")
        names = [self._unit_name("amr_slice", f) for f in ([fields] if isinstance(fields, str) else fields)]
        dim, shape, boxes = self._level_boxes()
        at = float(position)
        if not -0.5 <= at < shape[a] - 0.5:
            raise ValueError(f"amr_slice: position {at} is outside the domain, -0.5 to {shape[a] - 0.5}")
        plane = [d for d in range(dim) if d != a]
        cache: dict = {}
        out = []
        for level, lo, n, source in boxes:
            dx = 0.5 ** level
            layer = int(np.floor((at + 0.5) / dx))
            if a < dim and not lo[a] <= layer < lo[a] + n[a]:
                continue
            covered = np.zeros([n[d] for d in plane], dtype=bool)
            for flevel, flo, fn, _ in boxes:
                if flevel != level + 1 or (a < dim and not flo[a] <= 2 * layer < flo[a] + fn[a]):
                    continue
                covered[tuple(slice(max(flo[d] // 2 - lo[d], 0), max((flo[d] + fn[d]) // 2 - lo[d], 0)) for d in plane)] = True
            entry = {"level": level, "dx": dx, "axes": tuple("xyz"[d] for d in plane), "position": -0.5 + (layer + 0.5) * dx if a < dim else 0.0,
                     "origin": tuple(-0.5 + lo[d] * dx for d in plane), "covered": covered}
            for name in names:
                v = self._box_values(name, source, dim, cache)
                entry[name] = np.array(np.take(v, layer - lo[a], axis=a) if a < dim else v)
            out.append(entry)
        if path is not None:
            data = {k: np.array([e[k] for e in out]) for k in ("level", "dx", "position", "origin")}
            data["axes"] = np.array(["xyz"[d] for d in plane])
            for i, e in enumerate(out):
                for k in ["covered", *names]:
                    data[f"{k}_{i}"] = e[k]
            np.savez_compressed(path, **data)
        return out

    def amr_sample(self, points: Any, name: str) -> tuple[np.ndarray, np.ndarray]:
        """The values of a field at points of a run with add_refinement or amr: (values (n[, C]), levels (n,)).

        points: (n, 2) or (n, 3), in cells of the unrefined grid, whose cell i is centred at i. name: as in amr_slice. The value is that of the finest cell that holds the point, without interpolation, in the lattice units of the unrefined grid.
        """
        name = self._unit_name("amr_sample", name)
        dim, shape, boxes = self._level_boxes()
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        if pts.ndim != 2 or pts.shape[1] != dim:
            raise ValueError(f"amr_sample: points must be an (n, {dim}) array")
        if not ((pts >= -0.5) & (pts < np.array(shape[:dim]) - 0.5)).all():
            raise ValueError("amr_sample: a point is outside the domain")
        cache: dict = {}
        values, levels = None, np.zeros(len(pts), dtype=np.int64)
        for level, lo, n, source in boxes:
            cell = np.floor((pts + 0.5) * 2 ** level).astype(np.int64) - np.array(lo)
            inside = ((cell >= 0) & (cell < np.array(n))).all(axis=1)
            if values is not None and not inside.any():
                continue
            v = self._box_values(name, source, dim, cache)
            if values is None:   # the unrefined grid holds every point
                values = np.zeros((len(pts),) + v.shape[dim:], dtype=v.dtype)
            values[inside] = v[tuple(cell[inside].T)]
            levels[inside] = level
        return values, levels

    @property
    def patches(self) -> list[dict[str, Any]]:
        """Metadata dicts for all patches (patch 0 is the coarse root; patches 1..N are refined boxes)."""
        n = self._c.patch_count()
        out = []
        for i in range(n):
            info = self._c.patch_info(i)
            out.append({
                "index": int(info.index),
                "parent": int(info.parent),
                "level": int(info.level),
                "lo": tuple(int(v) for v in info.lo),
                "hi": tuple(int(v) for v in info.hi),
                "interior": tuple(int(v) for v in info.interior),
                "origin": tuple(float(v) for v in info.origin),
                "dx": float(info.dx),
                "step": int(self._c.patch_time(i)),
            })
        return out

    def field(self, name: str, patch: int = 0) -> np.ndarray:
        """Read field `name` on `patch` (0 = coarse root, 1..N = refined patches) as a NumPy array of its valid interior."""
        arr, _elem, _vt = self._do(lambda c: c.field_host_patch(str(name), int(patch)))
        return arr

    def wall_function(self, patch: int = 0) -> dict:
        """The cells with a wall function on `patch` and their state after the last step, in lattice units of that patch.

        cell: (E, 3) cell indices as in sim.field(name, patch); normal: (E, 3), into the fluid; distance: to the wall; sample: distance of the sampled velocity; stress: (E, 3) wall shear stress of the law of the wall; weight: 0 = plain no-slip, 1 = law of the wall; u_tau: friction velocity of the law; friction: (E, 3) what the wall takes, averaged over the wall cells around and about 100 steps; share: the wall moves along itself with weight times share times the velocity off the wall; pressure_rise: along the flow over the sampling distance, in wall stresses (the wall function fades out between 10 and 30).
        """
        cell, geo, st = self._do(lambda c: c.wall_function_data(int(patch)))
        U = st[18:21]
        return {"cell": cell, "normal": geo[:3].T.copy(), "distance": geo[3].copy(), "sample": geo[4].copy(),
                "stress": (st[0] * U / np.maximum(np.sqrt((U * U).sum(axis=0)), 1e-20)).T.copy(), "weight": st[3].copy(), "u_tau": np.sqrt(st[0]),
                "friction": st[12:15].T.copy(), "share": st[17].copy(),
                "pressure_rise": st[2] * geo[4] / np.maximum(st[15], 1e-20)}

    def field_slice(self, name: str, z: int | Iterable[int], patch: int = 0,
                    box: tuple[tuple[int, int], tuple[int, int]] | tuple[int, int, int, int] | None = None) -> np.ndarray:
        """Extract a compact 2D/3D sub-volume of f32 field `name` directly on GPU at selected interior z-indices.

        z: int or sequence of ints in [0, nz).
        box: optional ((x0, y0), (x1, y1)) or (x0, y0, x1, y1) half-open interior bounds.
        Returns float32 array of shape (nx_crop, ny_crop, len(z)[, C]).
        """
        z_list = [int(z)] if isinstance(z, numbers.Integral) else [int(v) for v in z]
        xy_box = None
        if box is not None:
            if len(box) == 2:
                xy_box = (int(box[0][0]), int(box[0][1]), int(box[1][0]), int(box[1][1]))
            elif len(box) == 4:
                xy_box = tuple(int(v) for v in box)
            else:
                raise ValueError("field_slice: box must be ((x0, y0), (x1, y1)) or (x0, y0, x1, y1)")
        return self._do(lambda c: c.field_slice(str(name), z_list, int(patch), xy_box))

    def probe_lines_z(self, name: str, ij: Any, patch: int = 0) -> np.ndarray:
        """Extract full-span interior z-lines of f32 field `name` directly on GPU at (ix, iy) points.

        Returns float32 array of shape (len(ij), nz[, C]).
        """
        ij_list = [(int(p[0]), int(p[1])) for p in ij]
        return self._do(lambda c: c.probe_lines_z(str(name), ij_list, int(patch)))

    def spanwise_stats_reset(self, patch: int | None = 0) -> None:
        """Reset GPU-resident spanwise/time turbulence statistics accumulator on `patch` (or all patches if patch is None)."""
        if patch is None:
            for p in range(self._c.patch_count()):
                self._do(lambda c, pid=p: c.spanwise_stats_reset(pid))
            return
        self._do(lambda c: c.spanwise_stats_reset(int(patch)))

    def spanwise_stats_accum(self, patch: int | None = 0) -> None:
        """Accumulate one GPU-side spanwise-averaged sample of (u, rho) moments with zero host readback."""
        if patch is None:
            for p in range(self._c.patch_count()):
                self._do(lambda c, pid=p: c.spanwise_stats_accum(pid))
            return
        self._do(lambda c: c.spanwise_stats_accum(int(patch)))

    def spanwise_stats_read(self, patch: int = 0) -> Any:
        """Download finalized 2D (nx, ny) turbulence statistics dict (U, V, W, Urms, Vrms, Wrms, uv, uuv, uvv, rho, count)."""
        return self._do(lambda c: c.spanwise_stats_read(int(patch)))

    def fill(self, shape: _Shape, si: bool = False) -> None:
        """Fill the liquid of the free-surface model with a shape, before finalisation: the fill level is the volume of the plane per cell; several calls are united."""
        if not isinstance(shape, _Shape):
            raise TypeError("fill needs a shape (Sphere, Box, Cylinder, Cone, Torus, HalfSpace or a combination)")
        spec = shape._to_cpp(si)
        self._declare(lambda c: c.fill(spec))

    def mass_total(self) -> dict[str, Any]:
        """dict(mass, fluid_mass, n_f, n_i, n_g, n_inv5, step); `mass` is the exact total, `fluid_mass` is read after a bring-up of the density."""
        return self._do(lambda c: c.mass_total())

    def curvature_sums(self, kappa_t: float) -> dict[str, Any]:
        """dict(abs_dev, sum, count) of the interface curvature (kappa_t in [-1, 1])."""
        return self._do(lambda c: c.curvature_sums(float(kappa_t)))

    def curvature(self) -> np.ndarray:
        """The field `curvature` (module free_surface.curvature) as a float32 array (Nx, Ny, Nz)."""
        try:
            return self.fields["curvature"].host()
        except KeyError as e:
            raise ConfigurationError("section 1.8, FS-56: the field curvature needs the module free_surface.curvature (FreeSurface(curvature=True))") from e

    def checkpoint(self, path: str | os.PathLike[str], every: int, keep: int = 2) -> None:
        """Write a checkpoint into the folder `path` every `every` steps, as path/ckpt_<step>, and keep the newest `keep` of them.

        A new run needs a folder without checkpoints: if `path` already holds some, the simulation stops with a ValueError before the first step and changes nothing. To continue the earlier run, use Simulation.restart(path); otherwise choose another folder or empty this one. A restarted run writes into the folder it was restarted from, and its first checkpoint deletes the later ones there.
        """
        p = os.fspath(path)
        self._declare(lambda c: c.checkpoint(p, int(every), int(keep)))

    def particles(self, name: str = "particles") -> ParticleHandle:
        """The handle of the particle set `name` (add, set_force, positions, ids, active, counters). The set is declared with Particles(...) in `modules`."""
        if self._opts is not None and name not in [p.name for p in self._opts.particles]:
            raise ValueError(f"IO-29: no particle set named '{name}' is declared (Particles in `modules`)")
        return ParticleHandle(self, name)

    @property
    def geometry(self) -> _Geometry:
        """Bodies in the flow: sim.geometry.add(shape, ...)."""
        return _Geometry(self)

    @property
    def diagnostics(self) -> _Diagnostics:
        """Time series: sim.diagnostics.add(lb.BodyForce(body, ...)) records the force on a body."""
        return _Diagnostics(self)

    @property
    def output(self) -> _Output:
        """Files and pictures written during the run: sim.output.add(lb.Fields(...)), Images, Window or ParticlesOutput."""
        return _Output(self)

    @property
    def fields(self) -> _FieldMap:
        """The present fields: sim.fields["u"].host() returns a numpy array of shape (Nx, Ny, Nz) or (Nx, Ny, Nz, components). In a refined run this is the coarse grid; field() reads a patch."""
        return _FieldMap(self)

    def finalize(self) -> None:
        """Build the kernels and the initial state now. The first run() does this by itself; afterwards the setup can't change."""
        self._do(lambda c: c.finalize())

    def run(self, steps: int | None = None, until: int | None = None) -> None:
        """Advance by `steps` steps, or up to the absolute step `until`; give exactly one.

        The GIL is released while the C++ loop runs. A finished run continues in the same process: run(until=N) after run() returned works (N below `time` is refused, N equal to it does nothing); outputs, the manifest and the diagnostics continue and nothing is written twice.

        A stop by the STOP file returns normally (`stopped` is True). A stop by Ctrl+C ends the C++ run cleanly first (checkpoint, manifest "stopped", `stopped` True, Python's own signal handler restored) and then raises KeyboardInterrupt. If Ctrl+C comes too late to stop the run, the run finishes its steps (`stopped` False) and KeyboardInterrupt follows. Unless health=False, the run checks every 1000 steps, before every checkpoint and at the end of run() (at most once every 10 steps) that the state is finite and not too fast. A failed health check raises NumericalError; the simulation stays as it was at the failure, and no checkpoint of the failed state is written.
        """
        if (steps is None) == (until is None):
            raise TypeError("run() takes exactly one of steps and until")
        n = int(steps) if steps is not None else int(until)
        if self._failed is not None:
            raise type(self._failed)(*self._failed.args)
        try:
            self._do((lambda c: c.run(n)) if steps is not None else (lambda c: c.run_until(n)))
        except NumericalError as e:
            self._failed = e
            raise
        if self._c.stop_reason == "signal":
            raise KeyboardInterrupt()

    def write_checkpoint(self) -> None:
        """Write a checkpoint now, into the folder set with checkpoint()."""
        self._do(lambda c: c.write_checkpoint())

    def set_parameter(self, name: str, value: float | Iterable[float]) -> None:
        """Change a parameter between two calls of run(), for example "gravity" with Thermal or PhaseField, or "alpha" (thermal diffusivity). Invalid values are not always refused."""
        v = [float(value)] if isinstance(value, numbers.Real) else [float(x) for x in value]
        self._do(lambda c: c.set_parameter(str(name), v))

    def forces(self, body: Body) -> dict[str, Any]:
        """Force and torque on a force body now: dict(force=array(3), torque=array(3), links=int, step=int).

        In a refined run the whole surface of the body must lie on one grid (one refined patch, or the part without patches), at least one parent cell away from the edge of every patch; otherwise a ConfigurationError says which patch is in the way. Two or more parent cells give a more accurate force.
        """
        _check_owner(self, body)
        f = self._do(lambda c: c.forces(_cpp_body(body)))
        return {"force": np.array(f.force, dtype=np.float64), "torque": np.array(f.torque, dtype=np.float64), "links": int(f.links), "step": int(f.step)}

    @property
    def time(self) -> int:
        """Number of steps since the start."""
        return self._c.time

    def show(self) -> None:
        """Show the present time in the live window until it is closed; no step is taken.

        The view is redrawn after every change of the view (orbit, zoom, slices, F, R, H); the state is unchanged. P does nothing here. Returns at once without a window, when it is closed, or headless. Ctrl+C ends it with KeyboardInterrupt, as in run().
        """
        if self._failed is not None:
            raise type(self._failed)(*self._failed.args)
        if self._do(lambda c: c.show()):
            raise KeyboardInterrupt()

    @property
    def window_open(self) -> bool:
        """True while the live window is shown (made at finalisation; False once the user closed it; a headless window stays open)."""
        return self._finalised and self._c.window_open()

    @property
    def stopped(self) -> bool:
        """True if the last run() stopped early; stop_reason says why."""
        return self._c.stopped

    @property
    def stop_reason(self) -> str:
        """Why the last run stopped early: "none", "signal" (Ctrl+C) or "file" (a STOP file)."""
        return self._c.stop_reason

    def describe(self) -> str:
        """A text about the finished setup: modules, fields, memory per cell and the kernels of each step."""
        return self._do(lambda c: c.describe())

    def warnings(self) -> list[str]:
        """The warnings about this setup, as a list of texts."""
        return self._do(lambda c: c.warnings())

    def reinitialize(self, *args: Any, **kwargs: Any) -> Any:
        """Reserved, not available yet."""
        raise _reserved("ARCH-25", "sim.reinitialize")
