#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <string>
#include <utility>
#include <vector>

#include "base/error.hpp"
#include "turbolbm/turbolbm.hpp"
#include "sim/case/case.hpp"
#include "sim/units/units.hpp"
#include "sim/version.hpp"

#ifndef TURBOLBM_VERSION_STRING
#define TURBOLBM_VERSION_STRING "unknown"
#endif

namespace nb = nanobind;
using namespace nb::literals;

namespace {

struct ConfigurationTag { const char* what() const noexcept { return ""; } };
struct NumericalTag { const char* what() const noexcept { return ""; } };
struct DeviceTag { const char* what() const noexcept { return ""; } };
struct InternalTag { const char* what() const noexcept { return ""; } };

PyObject* g_configuration = nullptr;
PyObject* g_numerical = nullptr;
PyObject* g_device = nullptr;
PyObject* g_internal = nullptr;

nb::object owned_array(std::vector<std::byte>&& bytes, nb::dlpack::dtype dt, const std::vector<std::size_t>& shape, const std::vector<std::int64_t>& strides) {
    auto* store = new std::vector<std::byte>(std::move(bytes));
    nb::capsule owner(store, [](void* p) noexcept { delete static_cast<std::vector<std::byte>*>(p); });
    nb::ndarray<nb::numpy> a(store->data(), shape.size(), shape.data(), owner, strides.data(), dt);
    return nb::cast(a);
}

nb::dlpack::dtype dtype_of(const std::string& element) {
    if (element == "f32") return nb::dtype<float>();
    if (element == "f64") return nb::dtype<double>();
    if (element == "u8") return nb::dtype<std::uint8_t>();
    if (element == "u16") return nb::dtype<std::uint16_t>();
    if (element == "u32") return nb::dtype<std::uint32_t>();
    if (element == "i32") return nb::dtype<std::int32_t>();
    if (element == "i64") return nb::dtype<std::int64_t>();
    throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument, "ARCH-25: element type '" + element + "' has no NumPy dtype");
}

nb::tuple field_array_to_tuple(turbolbm::FieldArray&& a) {
    const nb::dlpack::dtype dt = dtype_of(a.element);
    std::vector<std::size_t> shape{a.shape[0], a.shape[1], a.shape[2]};
    std::vector<std::int64_t> strides{1, static_cast<std::int64_t>(a.shape[0]), static_cast<std::int64_t>(a.shape[0]) * a.shape[1]};
    if (a.components > 1) {
        shape.push_back(a.components);
        strides.push_back(static_cast<std::int64_t>(a.shape[0]) * a.shape[1] * a.shape[2]);
    }
    nb::object arr = owned_array(std::move(a.bytes), dt, shape, strides);
    nb::object vt = a.valid_time ? nb::object(nb::int_(*a.valid_time)) : nb::none();
    return nb::make_tuple(arr, a.element, vt);
}

nb::tuple field_host(turbolbm::Simulation& s, const std::string& name) {
    turbolbm::FieldArray a;
    {
        nb::gil_scoped_release release;
        a = s.field_host(name);
    }
    return field_array_to_tuple(std::move(a));
}

nb::tuple field_host_patch(turbolbm::Simulation& s, const std::string& name, std::size_t patch) {
    turbolbm::FieldArray a;
    {
        nb::gil_scoped_release release;
        a = s.field_host_patch(name, patch);
    }
    return field_array_to_tuple(std::move(a));
}

nb::tuple amr_field(turbolbm::Simulation& s, const std::string& name, std::uint32_t level) {
    turbolbm::AmrField a;
    {
        nb::gil_scoped_release release;
        a = s.amr_field(name, level);
    }
    const std::int64_t nx = a.shape[0], ny = a.shape[1], nz = a.shape[2], n = static_cast<std::int64_t>(a.tiles.size());
    std::vector<std::size_t> shape{a.tiles.size(), a.shape[0], a.shape[1], a.shape[2]};
    std::vector<std::int64_t> strides{nx * ny * nz, 1, nx, nx * ny};
    if (a.components > 1) {
        shape.push_back(a.components);
        strides.push_back(n * nx * ny * nz);
    }
    return nb::make_tuple(a.tiles, owned_array(std::move(a.bytes), dtype_of(a.element), shape, strides));
}

nb::object amr_composite(turbolbm::Simulation& s, const std::string& name, std::optional<std::uint32_t> level) {
    turbolbm::FieldArray a;
    {
        nb::gil_scoped_release release;
        a = s.amr_composite(name, level);
    }
    return field_array_to_tuple(std::move(a))[0];
}

nb::dict amr_info(turbolbm::Simulation& s) {
    turbolbm::AmrInfo a;
    {
        nb::gil_scoped_release release;
        a = s.amr_info();
    }
    nb::dict d;
    d["block"] = a.block;
    nb::list levels;
    for (const turbolbm::AmrInfo::Level& l : a.levels) {
        nb::dict e;
        e["level"] = l.level;
        e["tiles"] = l.tiles;
        e["capacity"] = l.capacity;
        e["candidates"] = l.candidates;
        e["cells"] = l.cells;
        e["whole"] = l.whole;
        levels.append(e);
    }
    d["levels"] = levels;
    d["regrids"] = a.regrids;
    d["added"] = a.added;
    d["removed"] = a.removed;
    d["dropped"] = a.dropped;
    d["blocked"] = a.blocked;
    d["cost"] = a.cost;
    d["seconds"] = a.seconds;
    return d;
}

nb::object field_slice(turbolbm::Simulation& s, const std::string& name, const std::vector<std::uint32_t>& z_indices,
                       std::size_t patch, std::optional<std::array<std::uint32_t, 4>> xy_box) {
    turbolbm::FieldArray a;
    {
        nb::gil_scoped_release release;
        a = s.field_slice(name, z_indices, patch, xy_box);
    }
    nb::tuple tup = field_array_to_tuple(std::move(a));
    return tup[0];
}

nb::object probe_lines_z(turbolbm::Simulation& s, const std::string& name,
                         const std::vector<std::array<std::uint32_t, 2>>& ij_list, std::size_t patch) {
    turbolbm::ProbeLines r;
    {
        nb::gil_scoped_release release;
        r = s.probe_lines_z(name, ij_list, patch);
    }
    std::vector<std::byte> bytes(r.data.size() * sizeof(float));
    if (!r.data.empty()) std::memcpy(bytes.data(), r.data.data(), bytes.size());
    std::vector<std::size_t> shape{r.n_probes, r.nz};
    std::vector<std::int64_t> strides;
    if (r.components > 1) {
        shape.push_back(r.components);
        strides = {static_cast<std::int64_t>(r.nz) * r.components, static_cast<std::int64_t>(r.components), 1};
    } else {
        strides = {static_cast<std::int64_t>(r.nz), 1};
    }
    return owned_array(std::move(bytes), nb::dtype<float>(), shape, strides);
}

nb::object f32_2d_fortran(std::vector<float>&& v, std::uint32_t nx, std::uint32_t ny) {
    std::vector<std::byte> bytes(v.size() * sizeof(float));
    if (!v.empty()) std::memcpy(bytes.data(), v.data(), bytes.size());
    return owned_array(std::move(bytes), nb::dtype<float>(), {nx, ny}, {1, static_cast<std::int64_t>(nx)});
}

template <class T>
nb::object owned_rows(const std::vector<T>& v, std::size_t rows, std::size_t columns) {
    std::vector<std::byte> bytes(v.size() * sizeof(T));
    if (!v.empty()) std::memcpy(bytes.data(), v.data(), bytes.size());
    return owned_array(std::move(bytes), nb::dtype<T>(), {rows, columns}, {static_cast<std::int64_t>(columns), 1});
}

nb::tuple wall_function_data(turbolbm::Simulation& s, std::size_t patch) {
    turbolbm::WallFunctionData r;
    {
        nb::gil_scoped_release release;
        r = s.wall_function_data(patch);
    }
    const std::size_t n = r.cells.size() / 3;
    return nb::make_tuple(owned_rows(r.cells, n, 3), owned_rows(r.geometry, 9, n), owned_rows(r.state, 27, n));
}

nb::dict spanwise_stats_read(turbolbm::Simulation& s, std::size_t patch) {
    turbolbm::SpanwiseStats r;
    {
        nb::gil_scoped_release release;
        r = s.spanwise_stats_read(patch);
    }
    nb::dict d;
    d["count"] = r.count;
    d["U"] = f32_2d_fortran(std::move(r.u), r.nx, r.ny);
    d["V"] = f32_2d_fortran(std::move(r.v), r.nx, r.ny);
    d["W"] = f32_2d_fortran(std::move(r.w), r.nx, r.ny);
    d["Urms"] = f32_2d_fortran(std::move(r.urms), r.nx, r.ny);
    d["Vrms"] = f32_2d_fortran(std::move(r.vrms), r.nx, r.ny);
    d["Wrms"] = f32_2d_fortran(std::move(r.wrms), r.nx, r.ny);
    d["uv"] = f32_2d_fortran(std::move(r.uv), r.nx, r.ny);
    d["uuv"] = f32_2d_fortran(std::move(r.uuv), r.nx, r.ny);
    d["uvv"] = f32_2d_fortran(std::move(r.uvv), r.nx, r.ny);
    d["rho"] = f32_2d_fortran(std::move(r.rho), r.nx, r.ny);
    return d;
}

using FArray = nb::ndarray<nb::numpy, nb::f_contig, nb::device::cpu>;

turbolbm::FieldArray to_field_array(const std::string& name, const FArray& a, const std::string& element, std::optional<std::uint64_t> valid_time) {
    if (a.ndim() != 3 && a.ndim() != 4) throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument, "ARCH-25: an array of '" + name + "' has 3 or 4 axes");
    if (!(a.dtype() == dtype_of(element))) throw nb::type_error(("ARCH-25: an array of '" + name + "' must have the dtype of its field (" + element + ")").c_str());
    std::size_t count = 1;
    for (std::size_t d = 0; d < a.ndim(); ++d) count *= a.shape(d);
    if (a.nbytes() != count * (a.dtype().bits / 8)) throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument, "ARCH-25: an array of '" + name + "' has an unexpected memory layout");
    turbolbm::FieldArray f;
    f.field = name;
    f.element = element;
    for (std::size_t d = 0; d < 3; ++d) f.shape[d] = static_cast<std::uint32_t>(a.shape(d));
    f.components = a.ndim() == 4 ? static_cast<std::uint32_t>(a.shape(3)) : 1;
    f.bytes.resize(a.nbytes());
    if (a.nbytes() != 0) std::memcpy(f.bytes.data(), a.data(), a.nbytes());
    f.valid_time = valid_time;
    return f;
}

nb::object diagnostic_values(turbolbm::Simulation& s, const std::string& name) {
    std::vector<std::array<double, 7>> rows;
    {
        nb::gil_scoped_release release;
        rows = s.diagnostic_values(name);
    }
    std::vector<std::byte> bytes(rows.size() * 7 * sizeof(double));
    if (!rows.empty()) std::memcpy(bytes.data(), rows.data(), bytes.size());
    return owned_array(std::move(bytes), nb::dtype<double>(), {rows.size(), 7}, {7, 1});
}

}

NB_MODULE(_turbolbm, m) {
    m.def("_schema_keys", []() { return turbolbm::sim::cases::schema_keys(); });
    m.attr("graphics") = TURBOLBM_GRAPHICS != 0;
    m.attr("__version__") = TURBOLBM_VERSION_STRING;
    m.def("_build_info", []() { return std::string("turbolbm ") + TURBOLBM_VERSION_STRING + " (" + turbolbm::sim::layer_name() + ")"; });

    g_configuration = nb::exception<ConfigurationTag>(m, "ConfigurationError", PyExc_RuntimeError).ptr();
    g_numerical = nb::exception<NumericalTag>(m, "NumericalError", PyExc_ArithmeticError).ptr();
    g_device = nb::exception<DeviceTag>(m, "DeviceError", PyExc_RuntimeError).ptr();
    g_internal = nb::exception<InternalTag>(m, "InternalError", PyExc_RuntimeError).ptr();
    nb::register_exception_translator([](const std::exception_ptr& p, void*) {
        try {
            std::rethrow_exception(p);
        } catch (const turbolbm::Error& e) {
            PyObject* cls = PyExc_RuntimeError;
            switch (e.kind()) {
                case turbolbm::ErrorKind::InvalidArgument: cls = PyExc_ValueError; break;
                case turbolbm::ErrorKind::Configuration: cls = g_configuration; break;
                case turbolbm::ErrorKind::Device: cls = g_device; break;
                case turbolbm::ErrorKind::Io: cls = PyExc_OSError; break;
                case turbolbm::ErrorKind::Numerical: cls = g_numerical; break;
                case turbolbm::ErrorKind::Internal: cls = g_internal; break;
            }
            PyErr_SetString(cls, e.what());
        }
    });

    nb::class_<turbolbm::sim::Units>(m, "_Units")
        .def(nb::init<std::pair<double, double>, std::pair<double, double>, std::pair<double, double>>(), "length"_a, "velocity"_a, "density"_a)
        .def_prop_ro("m", &turbolbm::sim::Units::m)
        .def_prop_ro("kg", &turbolbm::sim::Units::kg)
        .def_prop_ro("s", &turbolbm::sim::Units::s)
        .def("length", &turbolbm::sim::Units::length)
        .def("velocity", &turbolbm::sim::Units::velocity)
        .def("density", &turbolbm::sim::Units::density)
        .def("viscosity", &turbolbm::sim::Units::viscosity)
        .def("time", &turbolbm::sim::Units::time)
        .def("acceleration", &turbolbm::sim::Units::acceleration)
        .def("surface_tension", &turbolbm::sim::Units::surface_tension)
        .def("force_density", &turbolbm::sim::Units::force_density)
        .def_static("re", &turbolbm::sim::Units::re)
        .def_static("ma", &turbolbm::sim::Units::ma)
        .def_static("we", &turbolbm::sim::Units::we)
        .def_static("fr", &turbolbm::sim::Units::fr)
        .def_static("ca", &turbolbm::sim::Units::ca)
        .def_static("viscosity_for_re", &turbolbm::sim::Units::viscosity_for_re)
        .def_static("velocity_for_re", &turbolbm::sim::Units::velocity_for_re)
        .def_static("velocity_for_we", &turbolbm::sim::Units::velocity_for_we)
        .def_static("velocity_for_fr", &turbolbm::sim::Units::velocity_for_fr);

    nb::class_<turbolbm::Collision>(m, "_Collision")
        .def(nb::init<>())
        .def_rw("kind", &turbolbm::Collision::kind)
        .def_rw("viscosity", &turbolbm::Collision::viscosity)
        .def_rw("magic", &turbolbm::Collision::magic)
        .def_rw("preset", &turbolbm::Collision::preset)
        .def_rw("bulk_viscosity", &turbolbm::Collision::bulk_viscosity)
        .def_rw("sigma", &turbolbm::Collision::sigma)
        .def_rw("bulk_rate", &turbolbm::Collision::bulk_rate);

    nb::class_<turbolbm::FreeSurface>(m, "_FreeSurface")
        .def(nb::init<>())
        .def_rw("sigma", &turbolbm::FreeSurface::sigma)
        .def_rw("mark_epsilon", &turbolbm::FreeSurface::mark_epsilon)
        .def_rw("velocity_clamp", &turbolbm::FreeSurface::velocity_clamp)
        .def_rw("curvature", &turbolbm::FreeSurface::curvature)
        .def_rw("init_repair", &turbolbm::FreeSurface::init_repair);

    nb::class_<turbolbm::Sponge>(m, "_Sponge")
        .def(nb::init<>())
        .def_rw("faces", &turbolbm::Sponge::faces)
        .def_rw("thickness", &turbolbm::Sponge::thickness)
        .def_rw("strength", &turbolbm::Sponge::strength)
        .def_rw("density", &turbolbm::Sponge::density)
        .def_rw("velocity", &turbolbm::Sponge::velocity);

    nb::class_<turbolbm::PhaseField>(m, "_PhaseField")
        .def(nb::init<>())
        .def_rw("rho_light", &turbolbm::PhaseField::rho_light)
        .def_rw("rho_heavy", &turbolbm::PhaseField::rho_heavy)
        .def_rw("nu_light", &turbolbm::PhaseField::nu_light)
        .def_rw("nu_heavy", &turbolbm::PhaseField::nu_heavy)
        .def_rw("sigma", &turbolbm::PhaseField::sigma)
        .def_rw("xi", &turbolbm::PhaseField::xi)
        .def_rw("mobility", &turbolbm::PhaseField::mobility)
        .def_rw("gravity", &turbolbm::PhaseField::gravity);

    nb::class_<turbolbm::Camera>(m, "_Camera")
        .def(nb::init<>())
        .def_rw("name", &turbolbm::Camera::name)
        .def_rw("position", &turbolbm::Camera::position)
        .def_rw("look_at", &turbolbm::Camera::look_at)
        .def_rw("up", &turbolbm::Camera::up)
        .def_rw("fov", &turbolbm::Camera::fov)
        .def_rw("near_distance", &turbolbm::Camera::near_distance);
    nb::class_<turbolbm::Slice>(m, "_Slice")
        .def(nb::init<>())
        .def_rw("axis", &turbolbm::Slice::axis)
        .def_rw("position", &turbolbm::Slice::position)
        .def_rw("fraction", &turbolbm::Slice::fraction)
        .def_rw("field", &turbolbm::Slice::field)
        .def_rw("range", &turbolbm::Slice::range)
        .def_rw("colormap", &turbolbm::Slice::colormap)
        .def_rw("opacity", &turbolbm::Slice::opacity);
    nb::class_<turbolbm::QCriterion>(m, "_QCriterion")
        .def(nb::init<>())
        .def_rw("value", &turbolbm::QCriterion::value)
        .def_rw("range", &turbolbm::QCriterion::range)
        .def_rw("colormap", &turbolbm::QCriterion::colormap);
    nb::class_<turbolbm::Images>(m, "_Images")
        .def(nb::init<>())
        .def_rw("path", &turbolbm::Images::path)
        .def_rw("every", &turbolbm::Images::every)
        .def_rw("cameras", &turbolbm::Images::cameras)
        .def_rw("name", &turbolbm::Images::name)
        .def_rw("size", &turbolbm::Images::size)
        .def_rw("mode", &turbolbm::Images::mode)
        .def_rw("scalar", &turbolbm::Images::scalar)
        .def_rw("tracers", &turbolbm::Images::tracers)
        .def_rw("colour_by", &turbolbm::Images::colour_by)
        .def_rw("iso", &turbolbm::Images::iso)
        .def_rw("walls", &turbolbm::Images::walls)
        .def_rw("range", &turbolbm::Images::range)
        .def_rw("depth", &turbolbm::Images::depth)
        .def_rw("refractive_index", &turbolbm::Images::refractive_index)
        .def_rw("surface_colour", &turbolbm::Images::surface_colour)
        .def_rw("wall_colour", &turbolbm::Images::wall_colour)
        .def_rw("tracer_colour", &turbolbm::Images::tracer_colour)
        .def_rw("terminal_colour", &turbolbm::Images::terminal_colour)
        .def_rw("sky", &turbolbm::Images::sky)
        .def_rw("format", &turbolbm::Images::format)
        .def_rw("slices", &turbolbm::Images::slices)
        .def_rw("q_criterion", &turbolbm::Images::q_criterion)
        .def_rw("smooth_bodies", &turbolbm::Images::smooth_bodies);
    nb::class_<turbolbm::Window>(m, "_Window")
        .def(nb::init<>())
        .def_rw("view", &turbolbm::Window::view)
        .def_rw("headless", &turbolbm::Window::headless);

    nb::class_<turbolbm::Options>(m, "_Options")
        .def(nb::init<>())
        .def_rw("shape", &turbolbm::Options::shape)
        .def_rw("lattice", &turbolbm::Options::lattice)
        .def_rw("collision", &turbolbm::Options::collision)
        .def_rw("storage", &turbolbm::Options::storage)
        .def_rw("devices", &turbolbm::Options::devices)
        .def_rw("wall_mode", &turbolbm::Options::wall_mode)
        .def_rw("policy", &turbolbm::Options::policy)
        .def_rw("health", &turbolbm::Options::health)
        .def_rw("units", &turbolbm::Options::units)
        .def_rw("blocks", &turbolbm::Options::blocks)
        .def_rw("streaming", &turbolbm::Options::streaming)
        .def_rw("script", &turbolbm::Options::script)
        .def_rw("modules_dir", &turbolbm::Options::modules_dir)
        .def_rw("thermal", &turbolbm::Options::thermal)
        .def_rw("particles", &turbolbm::Options::particles)
        .def_rw("free_surface", &turbolbm::Options::free_surface)
        .def_rw("sponge", &turbolbm::Options::sponge)
        .def_rw("phase_field", &turbolbm::Options::phase_field);

    nb::class_<turbolbm::Thermal>(m, "_Thermal")
        .def(nb::init<>())
        .def_rw("alpha", &turbolbm::Thermal::alpha)
        .def_rw("tau", &turbolbm::Thermal::tau)
        .def_rw("beta", &turbolbm::Thermal::beta)
        .def_rw("T0", &turbolbm::Thermal::T0)
        .def_rw("T_ref", &turbolbm::Thermal::T_ref)
        .def_rw("gravity", &turbolbm::Thermal::gravity)
        .def_rw("storage", &turbolbm::Thermal::storage);
    nb::class_<turbolbm::Particles>(m, "_Particles")
        .def(nb::init<>())
        .def_rw("name", &turbolbm::Particles::name)
        .def_rw("kernel", &turbolbm::Particles::kernel)
        .def_rw("integrator", &turbolbm::Particles::integrator)
        .def_rw("coupling", &turbolbm::Particles::coupling)
        .def_rw("capacity", &turbolbm::Particles::capacity);
    nb::class_<turbolbm::ParticleCounters>(m, "_ParticleCounters")
        .def_ro("lost_count", &turbolbm::ParticleCounters::lost_count)
        .def_ro("lost_force", &turbolbm::ParticleCounters::lost_force)
        .def_ro("next_id", &turbolbm::ParticleCounters::next_id);
    nb::class_<turbolbm::ParticleHandle>(m, "_ParticleHandle")
        .def("add", &turbolbm::ParticleHandle::add, "positions"_a, "kind"_a = "tracer", "force"_a = std::vector<std::array<double, 3>>{}, "si"_a = false, nb::call_guard<nb::gil_scoped_release>())
        .def("set_force", &turbolbm::ParticleHandle::set_force, "ids"_a, "forces"_a, nb::call_guard<nb::gil_scoped_release>())
        .def("positions", &turbolbm::ParticleHandle::positions, nb::call_guard<nb::gil_scoped_release>())
        .def("ids", &turbolbm::ParticleHandle::ids, nb::call_guard<nb::gil_scoped_release>())
        .def("active", &turbolbm::ParticleHandle::active, nb::call_guard<nb::gil_scoped_release>())
        .def("counters", &turbolbm::ParticleHandle::counters, nb::call_guard<nb::gil_scoped_release>());

    nb::class_<turbolbm::ShapeSpec>(m, "_ShapeSpec")
        .def(nb::init<>())
        .def_rw("type", &turbolbm::ShapeSpec::type)
        .def_rw("args", &turbolbm::ShapeSpec::args)
        .def_rw("op", &turbolbm::ShapeSpec::op)
        .def_rw("with_", &turbolbm::ShapeSpec::with)
        .def_rw("si", &turbolbm::ShapeSpec::si)
        .def_rw("path", &turbolbm::ShapeSpec::path)
        .def_rw("transforms", &turbolbm::ShapeSpec::transforms)
        .def_rw("repair", &turbolbm::ShapeSpec::repair)
        .def_rw("interpolated", &turbolbm::ShapeSpec::interpolated)
        .def_rw("wall_function", &turbolbm::ShapeSpec::wall_function);

    nb::class_<turbolbm::Motion>(m, "_Motion")
        .def(nb::init<>())
        .def_rw("times", &turbolbm::Motion::times)
        .def_rw("position", &turbolbm::Motion::position)
        .def_rw("angle", &turbolbm::Motion::angle)
        .def_rw("axis", &turbolbm::Motion::axis)
        .def_rw("point", &turbolbm::Motion::point)
        .def_rw("threshold", &turbolbm::Motion::threshold)
        .def_rw("time_unit", &turbolbm::Motion::time_unit)
        .def_rw("length_unit", &turbolbm::Motion::length_unit)
        .def_rw("position_name", &turbolbm::Motion::position_name)
        .def_rw("angle_name", &turbolbm::Motion::angle_name)
        .def("set_position_fn", [](turbolbm::Motion& mo, std::function<std::array<double, 3>(double)> f) { mo.position_fn = std::move(f); })
        .def("set_angle_fn", [](turbolbm::Motion& mo, std::function<double(double)> f) { mo.angle_fn = std::move(f); });

    nb::class_<turbolbm::Body>(m, "_Body").def(nb::init<>()).def_rw("id", &turbolbm::Body::id);

    nb::class_<turbolbm::FaceCondition>(m, "_FaceCondition")
        .def(nb::init<>())
        .def_rw("kind", &turbolbm::FaceCondition::kind)
        .def_rw("velocity", &turbolbm::FaceCondition::velocity)
        .def_rw("density", &turbolbm::FaceCondition::density)
        .def_rw("temperature", &turbolbm::FaceCondition::temperature)
        .def_rw("sigma", &turbolbm::FaceCondition::sigma)
        .def_rw("length", &turbolbm::FaceCondition::length)
        .def_rw("mach", &turbolbm::FaceCondition::mach)
        .def_rw("tangential_rate", &turbolbm::FaceCondition::tangential_rate);

    nb::class_<turbolbm::SyntheticTurbulence>(m, "_SyntheticTurbulence")
        .def(nb::init<>())
        .def_rw("lo", &turbolbm::SyntheticTurbulence::lo)
        .def_rw("hi", &turbolbm::SyntheticTurbulence::hi)
        .def_rw("intensity", &turbolbm::SyntheticTurbulence::intensity)
        .def_rw("length_scale", &turbolbm::SyntheticTurbulence::length_scale)
        .def_rw("convection", &turbolbm::SyntheticTurbulence::convection)
        .def_rw("ramp", &turbolbm::SyntheticTurbulence::ramp)
        .def_rw("mode", &turbolbm::SyntheticTurbulence::mode)
        .def_rw("n_modes", &turbolbm::SyntheticTurbulence::n_modes)
        .def_rw("seed", &turbolbm::SyntheticTurbulence::seed)
        .def_rw("force_gain", &turbolbm::SyntheticTurbulence::force_gain);

    nb::class_<turbolbm::RefinementPatch>(m, "_RefinementPatch")
        .def_ro("index", &turbolbm::RefinementPatch::index)
        .def_ro("parent", &turbolbm::RefinementPatch::parent)
        .def_ro("level", &turbolbm::RefinementPatch::level)
        .def_ro("lo", &turbolbm::RefinementPatch::lo)
        .def_ro("hi", &turbolbm::RefinementPatch::hi)
        .def_ro("interior", &turbolbm::RefinementPatch::interior)
        .def_ro("origin", &turbolbm::RefinementPatch::origin)
        .def_ro("dx", &turbolbm::RefinementPatch::dx);

    nb::class_<turbolbm::Simulation::ForceValue>(m, "_ForceValue")
        .def_ro("force", &turbolbm::Simulation::ForceValue::force)
        .def_ro("torque", &turbolbm::Simulation::ForceValue::torque)
        .def_ro("links", &turbolbm::Simulation::ForceValue::links)
        .def_ro("step", &turbolbm::Simulation::ForceValue::step);

    nb::class_<turbolbm::Amr>(m, "_Amr")
        .def(nb::init<>())
        .def_rw("levels", &turbolbm::Amr::levels)
        .def_rw("block", &turbolbm::Amr::block)
        .def_rw("sensor", &turbolbm::Amr::sensor)
        .def_rw("u_ref", &turbolbm::Amr::u_ref)
        .def_rw("refine", &turbolbm::Amr::refine)
        .def_rw("coarsen", &turbolbm::Amr::coarsen, nb::arg().none())
        .def_rw("every", &turbolbm::Amr::every, nb::arg().none())
        .def_rw("buffer", &turbolbm::Amr::buffer)
        .def_rw("dwell", &turbolbm::Amr::dwell)
        .def_rw("max_tiles", &turbolbm::Amr::max_tiles)
        .def_rw("region", &turbolbm::Amr::region, nb::arg().none())
        .def_rw("fill", &turbolbm::Amr::fill);

    nb::class_<turbolbm::Simulation>(m, "_Simulation")
        .def(nb::init<turbolbm::Options>(), "options"_a)
        .def_static("restart",
                    [](const std::filesystem::path& p, const std::filesystem::path& script, const std::map<std::string, std::function<std::array<double, 3>(double)>>& position,
                       const std::map<std::string, std::function<double(double)>>& angle, std::optional<std::array<std::uint32_t, 3>> blocks, std::optional<std::vector<turbolbm::Images>> images,
                       std::optional<turbolbm::Window> window, const std::filesystem::path& modules_dir) {
                        turbolbm::RestartOptions o;
                        o.motions.position = position;
                        o.motions.angle = angle;
                        o.blocks = blocks;
                        o.images = std::move(images);
                        o.window = std::move(window);
                        o.modules_dir = modules_dir;
                        return turbolbm::Simulation::restart(p, script, o);
                    },
                    "path"_a, "script"_a = std::filesystem::path(), "position"_a = std::map<std::string, std::function<std::array<double, 3>(double)>>{},
                    "angle"_a = std::map<std::string, std::function<double(double)>>{}, "blocks"_a.none() = nb::none(), "images"_a.none() = nb::none(), "window"_a.none() = nb::none(),
                    "modules_dir"_a = std::filesystem::path())
        .def("add_body_force", &turbolbm::Simulation::add_body_force)
        .def("add_subgrid", &turbolbm::Simulation::add_subgrid)
        .def("add_synthetic_turbulence", &turbolbm::Simulation::add_synthetic_turbulence, "spec"_a)
        .def("geometry_add", &turbolbm::Simulation::geometry_add, "spec"_a, "kind"_a, "velocity"_a.none() = nb::none(), "force_body"_a = false, "temperature"_a.none() = nb::none())
        .def("geometry_add_moving", &turbolbm::Simulation::geometry_add_moving, "spec"_a, "motion"_a, "force_body"_a = false, "temperature"_a.none() = nb::none())
        .def("boundary", &turbolbm::Simulation::boundary)
        .def("init", &turbolbm::Simulation::init, "field"_a, "expression"_a, "constants"_a = std::map<std::string, double>{}, "si"_a = false)
        .def("add_refinement", &turbolbm::Simulation::add_refinement, "lo"_a, "hi"_a, "parent"_a = 0u)
        .def("amr", &turbolbm::Simulation::amr, "settings"_a)
        .def("amr_regrid", &turbolbm::Simulation::amr_regrid, "tiles"_a.none() = nb::none(), nb::call_guard<nb::gil_scoped_release>())
        .def("amr_tiles", &turbolbm::Simulation::amr_tiles, "level"_a)
        .def("amr_info", &amr_info)
        .def("amr_field", &amr_field, "name"_a, "level"_a)
        .def("amr_composite", &amr_composite, "name"_a, "level"_a.none() = nb::none())
        .def("patch_count", &turbolbm::Simulation::patch_count)
        .def("patch_info", &turbolbm::Simulation::patch_info, "patch"_a)
        .def("patch_time", &turbolbm::Simulation::patch_time, "patch"_a)
        .def("field_host_patch", &field_host_patch, "name"_a, "patch"_a)
        .def("wall_function_data", &wall_function_data, "patch"_a = 0)
        .def("field_slice", &field_slice, "name"_a, "z_indices"_a, "patch"_a = 0, "xy_box"_a.none() = nb::none())
        .def("probe_lines_z", &probe_lines_z, "name"_a, "ij_list"_a, "patch"_a = 0)
        .def("spanwise_stats_reset", &turbolbm::Simulation::spanwise_stats_reset, "patch"_a = 0, nb::call_guard<nb::gil_scoped_release>())
        .def("spanwise_stats_accum", &turbolbm::Simulation::spanwise_stats_accum, "patch"_a = 0, nb::call_guard<nb::gil_scoped_release>())
        .def("spanwise_stats_read", &spanwise_stats_read, "patch"_a = 0)
        .def("diagnostic_force", &turbolbm::Simulation::diagnostic_force, "name"_a, "body"_a, "every"_a, "flush"_a = 1000, "start"_a = 0)
        .def("diagnostic_values", &diagnostic_values)
        .def("forces", &turbolbm::Simulation::forces)
        .def("output_fields", &turbolbm::Simulation::output_fields, "path"_a, "fields"_a, "every"_a, "box"_a.none() = nb::none(), "stride"_a = 1,
             "formats"_a = std::vector<std::string>{"vtkhdf"}, "levels"_a = "root")
        .def("output_images", &turbolbm::Simulation::output_images, "images"_a)
        .def("live_window", &turbolbm::Simulation::live_window, "window"_a)
        .def("window_open", &turbolbm::Simulation::window_open)
        .def("show", &turbolbm::Simulation::show, nb::call_guard<nb::gil_scoped_release>())
        .def("output_particles", &turbolbm::Simulation::output_particles, "path"_a, "set"_a, "attributes"_a, "every"_a, "flush"_a = 1000, "formats"_a = std::vector<std::string>{"vtkhdf"})
        .def("particles", &turbolbm::Simulation::particles, "name"_a, nb::keep_alive<0, 1>())
        .def("checkpoint", &turbolbm::Simulation::checkpoint, "path"_a, "every"_a, "keep"_a = 2)
        .def("write_checkpoint", &turbolbm::Simulation::write_checkpoint, nb::call_guard<nb::gil_scoped_release>())
        .def("set_parameter", &turbolbm::Simulation::set_parameter)
        .def("finalize", &turbolbm::Simulation::finalize, nb::call_guard<nb::gil_scoped_release>())
        .def("run", &turbolbm::Simulation::run, "steps"_a, nb::call_guard<nb::gil_scoped_release>())
        .def("run_until", &turbolbm::Simulation::run_until, "end_step"_a, nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("stop_reason", [](const turbolbm::Simulation& s) {
            switch (s.stop_reason()) {
                case turbolbm::StopReason::signal: return "signal";
                case turbolbm::StopReason::file: return "file";
                case turbolbm::StopReason::none: break;
            }
            return "none";
        })
        .def_prop_ro("stopped", &turbolbm::Simulation::stopped)
        .def_prop_ro("time", &turbolbm::Simulation::time)
        .def("field_names", &turbolbm::Simulation::field_names)
        .def("field_host", &field_host)
        .def("field_upload",
             [](turbolbm::Simulation& s, const std::string& name, const FArray& base, const FArray& edited, const std::string& element, std::optional<std::uint64_t> valid_time) {
                 const turbolbm::FieldArray b = to_field_array(name, base, element, valid_time);
                 const turbolbm::FieldArray e = to_field_array(name, edited, element, std::nullopt);
                 if (b.shape != e.shape || b.components != e.components) throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument, "ARCH-25: the edited array of '" + name + "' has another shape than the array it was read as");
                 nb::gil_scoped_release release;
                 s.field_upload(name, b, e);
             },
             "name"_a, "base"_a, "edited"_a, "element"_a, "valid_time"_a.none() = nb::none())
        .def("fill", &turbolbm::Simulation::fill, "shape"_a)
        .def("mass_total", [](turbolbm::Simulation& s) {
            turbolbm::FsMass r;
            {
                nb::gil_scoped_release release;
                r = s.mass_total();
            }
            nb::dict d;
            d["mass"] = r.mass;
            d["fluid_mass"] = r.fluid_mass;
            d["n_f"] = r.n_f;
            d["n_i"] = r.n_i;
            d["n_g"] = r.n_g;
            d["n_inv5"] = r.n_inv5;
            d["step"] = r.step;
            return d;
        })
        .def("curvature_sums", [](turbolbm::Simulation& s, double kappa_t) {
            turbolbm::FsCurvature r;
            {
                nb::gil_scoped_release release;
                r = s.curvature_sums(kappa_t);
            }
            nb::dict d;
            d["abs_dev"] = r.abs_dev;
            d["sum"] = r.sum;
            d["count"] = r.count;
            return d;
        }, "kappa_t"_a)
        .def("describe", &turbolbm::Simulation::describe)
        .def("warnings", &turbolbm::Simulation::warnings);
}
