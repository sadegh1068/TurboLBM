#include "sim/io/output/vtkhdf.hpp"

#include <hdf5.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "sim/io/output/detail.hpp"

namespace turbolbm::sim::out {

namespace {

[[noreturn]] void fail(const std::string& what) { throw Error(ErrorKind::Io, "IO-15: " + what); }

class Handle {
public:
    Handle(hid_t id, herr_t (*close)(hid_t), const std::string& what) : id_(id), close_(close) {
        if (id_ < 0) fail("HDF5 failed to " + what);
    }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    ~Handle() {
        if (id_ >= 0) close_(id_);
    }
    hid_t get() const { return id_; }
    void close_checked(const std::string& what) {
        const hid_t id = id_;
        id_ = -1;
        if (close_(id) < 0) fail("HDF5 failed to " + what);
    }

private:
    hid_t id_;
    herr_t (*close_)(hid_t);
};

class QuietErrors {
public:
    QuietErrors() {
        H5Eget_auto2(H5E_DEFAULT, &func_, &data_);
        H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
    }
    QuietErrors(const QuietErrors&) = delete;
    QuietErrors& operator=(const QuietErrors&) = delete;
    ~QuietErrors() { H5Eset_auto2(H5E_DEFAULT, func_, data_); }

private:
    H5E_auto2_t func_ = nullptr;
    void* data_ = nullptr;
};

void check(herr_t r, const std::string& what) {
    if (r < 0) fail("HDF5 failed to " + what);
}

void attr_array(hid_t obj, const char* name, hid_t file_type, hid_t mem_type, hsize_t n, const void* data) {
    const hsize_t dims[1] = {n};
    Handle sp(H5Screate_simple(1, dims, nullptr), H5Sclose, "create a dataspace");
    Handle a(H5Acreate2(obj, name, file_type, sp.get(), H5P_DEFAULT, H5P_DEFAULT), H5Aclose, std::string("create attribute ") + name);
    check(H5Awrite(a.get(), mem_type, data), std::string("write attribute ") + name);
}

void attr_scalar(hid_t obj, const char* name, hid_t file_type, hid_t mem_type, const void* data) {
    Handle sp(H5Screate(H5S_SCALAR), H5Sclose, "create a dataspace");
    Handle a(H5Acreate2(obj, name, file_type, sp.get(), H5P_DEFAULT, H5P_DEFAULT), H5Aclose, std::string("create attribute ") + name);
    check(H5Awrite(a.get(), mem_type, data), std::string("write attribute ") + name);
}

void write_contents(const std::filesystem::path& tmp, const Snapshot& s, bool& created) {
    Handle file(H5Fcreate(detail::utf8(tmp).c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT), H5Fclose, "create " + detail::utf8(tmp));
    created = true;
    Handle root(H5Gcreate2(file.get(), "/VTKHDF", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, "create group /VTKHDF");

    const std::int64_t version[2] = {2, 1};
    attr_array(root.get(), "Version", H5T_STD_I64LE, H5T_NATIVE_INT64, 2, version);

    {
        Handle t(H5Tcopy(H5T_C_S1), H5Tclose, "copy a string type");
        check(H5Tset_size(t.get(), 9), "set the string size");
        check(H5Tset_strpad(t.get(), H5T_STR_NULLPAD), "set the string padding");
        check(H5Tset_cset(t.get(), H5T_CSET_ASCII), "set the character set");
        attr_scalar(root.get(), "Type", t.get(), t.get(), "ImageData");
    }

    const std::int64_t extent[6] = {0, std::int64_t(s.grid[0]) - 1, 0, std::int64_t(s.grid[1]) - 1, 0, std::int64_t(s.grid[2]) - 1};
    attr_array(root.get(), "WholeExtent", H5T_STD_I64LE, H5T_NATIVE_INT64, 6, extent);

    const std::array<double, 3> units = s.m_kg_s ? *s.m_kg_s : std::array<double, 3>{1.0, 1.0, 1.0};
    const double origin[3] = {double(s.origin_cell[0]) * units[0], double(s.origin_cell[1]) * units[0], double(s.origin_cell[2]) * units[0]};
    const double spacing[3] = {double(s.stride) * units[0], double(s.stride) * units[0], double(s.stride) * units[0]};
    const double direction[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    attr_array(root.get(), "Origin", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 3, origin);
    attr_array(root.get(), "Spacing", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 3, spacing);
    attr_array(root.get(), "Direction", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 9, direction);

    const std::uint64_t step = s.step;
    const std::int64_t valid = s.valid_time ? std::int64_t(*s.valid_time) : std::int64_t(-1);
    const std::uint8_t si = s.m_kg_s ? 1 : 0;
    attr_scalar(root.get(), "turbolbm_step", H5T_STD_U64LE, H5T_NATIVE_UINT64, &step);
    attr_scalar(root.get(), "turbolbm_valid_time", H5T_STD_I64LE, H5T_NATIVE_INT64, &valid);
    attr_array(root.get(), "turbolbm_units", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 3, units.data());
    attr_scalar(root.get(), "turbolbm_si", H5T_STD_U8LE, H5T_NATIVE_UINT8, &si);

    Handle pd(H5Gcreate2(root.get(), "PointData", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, "create group PointData");
    const std::size_t N = detail::cell_count(s);
    for (const auto& f : s.fields) {
        std::vector<hsize_t> dims;
        if (s.grid[2] > 1) dims.push_back(s.grid[2]);
        if (s.grid[2] > 1 || s.grid[1] > 1) dims.push_back(s.grid[1]);
        dims.push_back(s.grid[0]);
        if (f.components > 1) dims.push_back(f.components);
        Handle sp(H5Screate_simple(int(dims.size()), dims.data(), nullptr), H5Sclose, "create a dataspace");
        const bool flt = detail::is_float(f);
        Handle d(H5Dcreate2(pd.get(), f.name.c_str(), flt ? H5T_IEEE_F32LE : H5T_STD_U8LE, sp.get(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose,
                 "create dataset " + f.name);
        if (flt) {
            const std::vector<float> buf = detail::interleave(detail::float_values(s, f), N, f.components);
            check(H5Dwrite(d.get(), H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data()), "write dataset " + f.name);
        } else {
            const std::vector<std::uint8_t> buf = detail::interleave(std::get<std::vector<std::uint8_t>>(f.soa), N, f.components);
            check(H5Dwrite(d.get(), H5T_NATIVE_UINT8, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data()), "write dataset " + f.name);
        }
        const std::int32_t dim[3] = {f.si_dim[0], f.si_dim[1], f.si_dim[2]};
        attr_array(d.get(), "turbolbm_si_dim", H5T_STD_I32LE, H5T_NATIVE_INT32, 3, dim);
        d.close_checked("close dataset " + f.name);
    }
    pd.close_checked("close group PointData");
    root.close_checked("close group /VTKHDF");
    file.close_checked("close " + detail::utf8(tmp));
}

std::size_t box_cells(const AmrBox& b) { return std::size_t(b.n[0]) * b.n[1] * b.n[2]; }

std::size_t level_cells(const std::vector<AmrBox>& boxes) {
    std::size_t n = 0;
    for (const AmrBox& b : boxes) n += box_cells(b);
    return n;
}

/* Per cell of a level 8 if a box of the next level covers it, else 0. */
std::vector<std::uint8_t> covered_cells(const std::vector<AmrBox>& level, const std::vector<AmrBox>* finer) {
    std::vector<std::size_t> start(level.size() + 1, 0);
    std::array<std::uint32_t, 3> bin{1, 1, 1};
    for (std::size_t b = 0; b < level.size(); ++b) {
        start[b + 1] = start[b] + box_cells(level[b]);
        for (std::size_t a = 0; a < 3; ++a) bin[a] = std::max(bin[a], level[b].n[a]);
    }
    std::vector<std::uint8_t> ghost(start.back(), 0);
    if (finer == nullptr) return ghost;
    std::map<std::array<std::uint32_t, 3>, std::vector<std::size_t>> bins;   // the boxes by place, so that a finer one is compared with its neighbours only
    for (std::size_t b = 0; b < level.size(); ++b)
        for (std::uint32_t z = level[b].lo[2] / bin[2]; z <= (level[b].lo[2] + level[b].n[2] - 1) / bin[2]; ++z)
            for (std::uint32_t y = level[b].lo[1] / bin[1]; y <= (level[b].lo[1] + level[b].n[1] - 1) / bin[1]; ++y)
                for (std::uint32_t x = level[b].lo[0] / bin[0]; x <= (level[b].lo[0] + level[b].n[0] - 1) / bin[0]; ++x) bins[{x, y, z}].push_back(b);
    for (const AmrBox& c : *finer) {
        std::array<std::uint32_t, 3> lo{}, hi{};
        for (std::size_t a = 0; a < 3; ++a) {
            lo[a] = c.lo[a] / 2;
            hi[a] = (c.lo[a] + c.n[a] + 1) / 2;
        }
        for (std::uint32_t z = lo[2] / bin[2]; z <= (hi[2] - 1) / bin[2]; ++z)
            for (std::uint32_t y = lo[1] / bin[1]; y <= (hi[1] - 1) / bin[1]; ++y)
                for (std::uint32_t x = lo[0] / bin[0]; x <= (hi[0] - 1) / bin[0]; ++x) {
                    const auto at = bins.find({x, y, z});
                    if (at == bins.end()) continue;
                    for (const std::size_t b : at->second) {
                        const AmrBox& p = level[b];
                        std::array<std::uint32_t, 3> from{}, to{};
                        bool meet = true;
                        for (std::size_t a = 0; a < 3; ++a) {
                            from[a] = std::max(lo[a], p.lo[a]);
                            to[a] = std::min(hi[a], p.lo[a] + p.n[a]);
                            meet = meet && from[a] < to[a];
                        }
                        if (!meet) continue;
                        for (std::uint32_t k = from[2]; k < to[2]; ++k)
                            for (std::uint32_t j = from[1]; j < to[1]; ++j)
                                std::memset(ghost.data() + start[b] + (from[0] - p.lo[0]) + std::size_t(p.n[0]) * ((j - p.lo[1]) + std::size_t(p.n[1]) * (k - p.lo[2])), 8, to[0] - from[0]);
                    }
                }
    }
    return ghost;
}

/* Each box, one cell thick, repeated `layers` times along z. */
template <class T>
std::vector<T> extrude(const std::vector<T>& v, const std::vector<AmrBox>& boxes, std::uint32_t components, std::uint32_t layers) {
    std::vector<T> r;
    r.reserve(v.size() * layers);
    auto from = v.begin();
    for (const AmrBox& b : boxes) {
        const auto to = from + static_cast<std::ptrdiff_t>(box_cells(b) * components);
        for (std::uint32_t k = 0; k < layers; ++k) r.insert(r.end(), from, to);
        from = to;
    }
    return r;
}

void fixed_string(hid_t obj, const char* name, const char* value) {
    Handle t(H5Tcopy(H5T_C_S1), H5Tclose, "copy a string type");
    check(H5Tset_size(t.get(), std::strlen(value)), "set the string size");
    check(H5Tset_strpad(t.get(), H5T_STR_NULLPAD), "set the string padding");
    check(H5Tset_cset(t.get(), H5T_CSET_ASCII), "set the character set");
    attr_scalar(obj, name, t.get(), t.get(), value);
}

void write_dataset(hid_t group, const std::string& name, hid_t file_type, hid_t mem_type, int rank, const hsize_t* dims, const void* data) {
    Handle sp(H5Screate_simple(rank, dims, nullptr), H5Sclose, "create a dataspace");
    Handle d(H5Dcreate2(group, name.c_str(), file_type, sp.get(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose, "create dataset " + name);
    if (dims[0] != 0) check(H5Dwrite(d.get(), mem_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data), "write dataset " + name);
    d.close_checked("close dataset " + name);
}

void write_amr_contents(const std::filesystem::path& tmp, AmrOutput& s, bool& created) {
    Handle file(H5Fcreate(detail::utf8(tmp).c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT), H5Fclose, "create " + detail::utf8(tmp));
    created = true;
    Handle root(H5Gcreate2(file.get(), "/VTKHDF", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, "create group /VTKHDF");
    const std::int64_t version[2] = {2, 1};
    attr_array(root.get(), "Version", H5T_STD_I64LE, H5T_NATIVE_INT64, 2, version);
    fixed_string(root.get(), "Type", "OverlappingAMR");
    fixed_string(root.get(), "GridDescription", "XYZ");

    const std::array<double, 3> units = s.m_kg_s ? *s.m_kg_s : std::array<double, 3>{1.0, 1.0, 1.0};
    const double origin[3] = {-0.5 * units[0], -0.5 * units[0], -0.5 * units[0]};
    attr_array(root.get(), "Origin", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 3, origin);

    for (std::size_t l = 0; l < s.levels.size(); ++l) {
        const std::vector<AmrBox>& boxes = s.levels[l];
        const std::string name = "Level" + std::to_string(l);
        Handle level(H5Gcreate2(root.get(), name.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, "create group " + name);
        const double dx = units[0] / static_cast<double>(1u << l);
        const double spacing[3] = {dx, dx, dx};
        attr_array(level.get(), "Spacing", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 3, spacing);

        const std::uint32_t layers = s.dim == 2 ? 1u << l : 1u;
        std::vector<std::int32_t> amr_box;
        amr_box.reserve(boxes.size() * 6);
        for (const AmrBox& b : boxes)
            for (std::size_t a = 0; a < 3; ++a) {
                const bool flat = a == 2 && s.dim == 2;
                amr_box.push_back(static_cast<std::int32_t>(flat ? 0 : b.lo[a]));
                amr_box.push_back(static_cast<std::int32_t>(flat ? layers - 1 : b.lo[a] + b.n[a] - 1));
            }
        const hsize_t box_dims[2] = {boxes.size(), 6};
        write_dataset(level.get(), "AMRBox", H5T_STD_I32LE, H5T_NATIVE_INT32, 2, box_dims, amr_box.data());

        Handle cd(H5Gcreate2(level.get(), "CellData", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, "create group CellData");
        Handle pd(H5Gcreate2(level.get(), "PointData", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, "create group PointData");
        Handle fd(H5Gcreate2(level.get(), "FieldData", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, "create group FieldData");
        const std::size_t cells = level_cells(boxes);
        for (std::size_t n = 0; n < s.fields.size(); ++n) {
            const AmrFieldInfo& f = s.fields[n];
            std::vector<float> v = s.values(l, n);
            if (v.size() != cells * f.components) fail("field '" + f.name + "' holds " + std::to_string(v.size()) + " values on level " + std::to_string(l) + ", expected " + std::to_string(cells) + " cells x " + std::to_string(f.components));
            double k = s.m_kg_s ? detail::si_factor(f.si_dim, *s.m_kg_s) : 1.0;
            k *= std::ldexp(1.0, -static_cast<int>(l) * (f.si_dim[0] + 3 * f.si_dim[1] + f.si_dim[2]));
            if (k != 1.0)
                for (float& x : v) x = float(double(x) * k);
            if (layers > 1) v = extrude(v, boxes, f.components, layers);
            const hsize_t dims[2] = {cells * layers, f.components};
            write_dataset(cd.get(), f.name, H5T_IEEE_F32LE, H5T_NATIVE_FLOAT, f.components > 1 ? 2 : 1, dims, v.data());
            Handle d(H5Dopen2(cd.get(), f.name.c_str(), H5P_DEFAULT), H5Dclose, "open dataset " + f.name);
            const std::int32_t si_dim[3] = {f.si_dim[0], f.si_dim[1], f.si_dim[2]};
            attr_array(d.get(), "turbolbm_si_dim", H5T_STD_I32LE, H5T_NATIVE_INT32, 3, si_dim);
        }
        std::vector<std::uint8_t> ghost = covered_cells(boxes, l + 1 < s.levels.size() ? &s.levels[l + 1] : nullptr);
        if (layers > 1) ghost = extrude(ghost, boxes, 1, layers);
        const hsize_t ghost_dims[1] = {ghost.size()};
        write_dataset(cd.get(), "vtkGhostType", H5T_STD_U8LE, H5T_NATIVE_UINT8, 1, ghost_dims, ghost.data());
        fd.close_checked("close group FieldData");
        pd.close_checked("close group PointData");
        cd.close_checked("close group CellData");
        level.close_checked("close group " + name);
    }

    const std::uint64_t step = s.step;
    const std::int64_t valid = s.valid_time ? std::int64_t(*s.valid_time) : std::int64_t(-1);
    const std::uint8_t si = s.m_kg_s ? 1 : 0;
    const std::int32_t dim = s.dim;
    attr_scalar(root.get(), "turbolbm_step", H5T_STD_U64LE, H5T_NATIVE_UINT64, &step);
    attr_scalar(root.get(), "turbolbm_valid_time", H5T_STD_I64LE, H5T_NATIVE_INT64, &valid);
    attr_array(root.get(), "turbolbm_units", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 3, units.data());
    attr_scalar(root.get(), "turbolbm_si", H5T_STD_U8LE, H5T_NATIVE_UINT8, &si);
    attr_scalar(root.get(), "turbolbm_dim", H5T_STD_I32LE, H5T_NATIVE_INT32, &dim);
    root.close_checked("close group /VTKHDF");
    file.close_checked("close " + detail::utf8(tmp));
}

}

void write_vtkhdf(const std::filesystem::path& path, const Snapshot& s) {
    detail::validate(s, "IO-15");
    detail::check_vtkhdf_shape(s);
    std::lock_guard<std::mutex> hdf5_lock(detail::hdf5_mutex());
    const QuietErrors quiet;
    const auto tmp = detail::tmp_path(path);
    bool created = false;
    try {
        write_contents(tmp, s, created);
    } catch (...) {
        if (created) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
        }
        throw;
    }
    detail::commit(tmp, path);
}

void write_vtkhdf_amr(const std::filesystem::path& path, AmrOutput& s) {
    std::lock_guard<std::mutex> hdf5_lock(detail::hdf5_mutex());
    const QuietErrors quiet;
    const auto tmp = detail::tmp_path(path);
    bool created = false;
    try {
        write_amr_contents(tmp, s, created);
    } catch (...) {
        if (created) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
        }
        throw;
    }
    detail::commit(tmp, path);
}

}
