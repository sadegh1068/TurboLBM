#include <doctest/doctest.h>
#include <hdf5.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "sim/io/output/series.hpp"
#include "sim/io/output/vtkhdf.hpp"
#include "../../common/text_util.hpp"

namespace {

namespace fs = std::filesystem;
namespace out = turbolbm::sim::out;
using u32 = std::uint32_t;
using turbolbm::test::fresh_dir;

out::AmrBox box(std::array<u32, 3> lo, std::array<u32, 3> n) { return out::AmrBox{lo, n}; }

u32 cells(const out::AmrBox& b) { return b.n[0] * b.n[1] * b.n[2]; }

float value(std::size_t l, std::size_t f, u32 c, u32 n) { return float(100000 * l + 10000 * f + 1000 * c + n); }

out::AmrOutput make(int dim, std::vector<std::vector<out::AmrBox>> levels) {
    out::AmrOutput a;
    a.step = 7;
    a.dim = dim;
    a.levels = std::move(levels);
    a.fields = {{"rho", 1, {-3, 1, 0}}, {"u", 3, {1, 0, -1}}, {"nu_t", 1, {2, 0, -1}}};
    return a;
}

std::function<std::vector<float>(std::size_t, std::size_t)> values_of(const out::AmrOutput& a) {
    return [&a](std::size_t l, std::size_t f) {
        u32 n = 0;
        for (const out::AmrBox& b : a.levels[l]) n += cells(b);
        const u32 comps = a.fields[f].components;
        std::vector<float> v(std::size_t(n) * comps);
        for (u32 i = 0; i < n; ++i)
            for (u32 c = 0; c < comps; ++c) v[std::size_t(i) * comps + c] = value(l, f, c, i);
        return v;
    };
}

struct File {
    hid_t id;
    explicit File(const fs::path& p) : id(H5Fopen(p.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)) { REQUIRE(id >= 0); }
    ~File() { H5Fclose(id); }
    template <class T>
    std::vector<T> data(const std::string& path, hid_t type) const {
        const hid_t d = H5Dopen2(id, path.c_str(), H5P_DEFAULT);
        REQUIRE_MESSAGE(d >= 0, path);
        const hid_t sp = H5Dget_space(d);
        std::vector<T> v(static_cast<std::size_t>(H5Sget_simple_extent_npoints(sp)));
        if (!v.empty()) REQUIRE(H5Dread(d, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data()) >= 0);
        H5Sclose(sp);
        H5Dclose(d);
        return v;
    }
    std::vector<double> attr(const std::string& obj, const char* name) const {
        const hid_t a = H5Aopen_by_name(id, obj.c_str(), name, H5P_DEFAULT, H5P_DEFAULT);
        REQUIRE_MESSAGE(a >= 0, obj << " " << name);
        const hid_t sp = H5Aget_space(a);
        std::vector<double> v(static_cast<std::size_t>(H5Sget_simple_extent_npoints(sp)));
        REQUIRE(H5Aread(a, H5T_NATIVE_DOUBLE, v.data()) >= 0);
        H5Sclose(sp);
        H5Aclose(a);
        return v;
    }
};

std::vector<std::uint8_t> ghost_by_search(const out::AmrOutput& a, std::size_t l) {
    std::vector<std::uint8_t> g;
    for (const out::AmrBox& b : a.levels[l])
        for (u32 k = 0; k < b.n[2]; ++k)
            for (u32 j = 0; j < b.n[1]; ++j)
                for (u32 i = 0; i < b.n[0]; ++i) {
                    const std::array<u32, 3> at{b.lo[0] + i, b.lo[1] + j, b.lo[2] + k};
                    bool covered = false;
                    if (l + 1 < a.levels.size())
                        for (const out::AmrBox& f : a.levels[l + 1]) {
                            bool in = true;
                            for (int x = 0; x < a.dim; ++x) in = in && f.lo[x] <= 2 * at[x] && 2 * at[x] < f.lo[x] + f.n[x];
                            covered = covered || in;
                        }
                    g.push_back(covered ? 8 : 0);
                }
    return g;
}

void check_levels(const fs::path& p, const out::AmrOutput& a) {
    const File f(p);
    const std::array<double, 3> u = a.m_kg_s ? *a.m_kg_s : std::array<double, 3>{1.0, 1.0, 1.0};
    CHECK(f.attr("/VTKHDF", "Origin") == std::vector<double>{-0.5 * u[0], -0.5 * u[0], -0.5 * u[0]});
    CHECK(f.attr("/VTKHDF", "turbolbm_valid_time") == std::vector<double>{7.0});
    for (std::size_t l = 0; l < a.levels.size(); ++l) {
        const std::string g = "/VTKHDF/Level" + std::to_string(l);
        const u32 layers = a.dim == 2 ? 1u << l : 1u;
        const double dx = u[0] / double(1u << l);
        CHECK(f.attr(g, "Spacing") == std::vector<double>{dx, dx, dx});
        std::vector<std::int32_t> want_box;
        std::vector<std::uint8_t> want_ghost;
        const std::vector<std::uint8_t> flat = ghost_by_search(a, l);
        std::size_t first = 0;
        for (const out::AmrBox& b : a.levels[l]) {
            for (int x = 0; x < 2; ++x) {
                want_box.push_back(std::int32_t(b.lo[x]));
                want_box.push_back(std::int32_t(b.lo[x] + b.n[x] - 1));
            }
            want_box.push_back(a.dim == 2 ? 0 : std::int32_t(b.lo[2]));
            want_box.push_back(a.dim == 2 ? std::int32_t(layers) - 1 : std::int32_t(b.lo[2] + b.n[2] - 1));
            for (u32 k = 0; k < layers; ++k) want_ghost.insert(want_ghost.end(), flat.begin() + std::ptrdiff_t(first), flat.begin() + std::ptrdiff_t(first + cells(b)));
            first += cells(b);
        }
        CHECK(f.data<std::int32_t>(g + "/AMRBox", H5T_NATIVE_INT32) == want_box);
        CHECK(f.data<std::uint8_t>(g + "/CellData/vtkGhostType", H5T_NATIVE_UINT8) == want_ghost);
        for (std::size_t n = 0; n < a.fields.size(); ++n) {
            const out::AmrFieldInfo& info = a.fields[n];
            double k = a.m_kg_s ? std::pow(u[0], info.si_dim[0]) * std::pow(u[1], info.si_dim[1]) * std::pow(u[2], info.si_dim[2]) : 1.0;
            if (info.name == "nu_t") k /= double(1u << l);
            const std::vector<float> got = f.data<float>(g + "/CellData/" + info.name, H5T_NATIVE_FLOAT);
            std::vector<float> want;
            u32 at = 0;
            for (const out::AmrBox& b : a.levels[l]) {
                for (u32 z = 0; z < layers; ++z)
                    for (u32 i = 0; i < cells(b); ++i)
                        for (u32 c = 0; c < info.components; ++c) want.push_back(float(double(value(l, n, c, at + i)) * k));
                at += cells(b);
            }
            CHECK_MESSAGE(got == want, "level " << l << " field " << info.name);
        }
    }
}

}

TEST_CASE("IO-15 levels: 3D boxes of different sizes, covered cells, lattice units of the root") {
    const fs::path d = fresh_dir("vtkhdf_amr_3d");
    out::AmrOutput a = make(3, {{box({0, 0, 0}, {8, 6, 5})},
                                {box({2, 0, 0}, {4, 4, 4}), box({6, 2, 2}, {8, 6, 4}), box({0, 8, 6}, {2, 2, 2})},
                                {box({6, 2, 2}, {4, 2, 4}), box({10, 4, 4}, {16, 12, 8}), box({26, 10, 10}, {2, 4, 2})}});
    a.values = values_of(a);
    a.valid_time = 7;
    out::write_vtkhdf_amr(d / "a.vtkhdf", a);
    check_levels(d / "a.vtkhdf", a);
    CHECK_FALSE(fs::exists(d / "a.vtkhdf.tmp"));
}

TEST_CASE("IO-15 levels: 2D layers and SI units; the series lists the file") {
    const fs::path d = fresh_dir("vtkhdf_amr_2d");
    out::AmrOutput a = make(2, {{box({0, 0, 0}, {8, 6, 1})},
                                {box({4, 2, 0}, {6, 4, 1}), box({10, 8, 0}, {4, 4, 1})},
                                {box({10, 6, 0}, {4, 4, 1})}});
    a.m_kg_s = std::array<double, 3>{0.5, 2.0, 0.25};
    a.values = [&a, v = values_of(a)](std::size_t l, std::size_t f) {
        a.valid_time = 7;
        return v(l, f);
    };
    {
        out::FieldOutput series(d, "fields", true, false);
        series.write_amr(a);
    }
    check_levels(d / "fields_0000000007.vtkhdf", a);
    CHECK(fs::exists(d / "fields.vtkhdf.series"));
}

TEST_CASE("IO-15 levels: values of another size are refused and no file is left") {
    const fs::path d = fresh_dir("vtkhdf_amr_bad");
    out::AmrOutput a = make(3, {{box({0, 0, 0}, {4, 4, 4})}});
    a.values = [](std::size_t, std::size_t) { return std::vector<float>(5); };
    CHECK_THROWS_AS(out::write_vtkhdf_amr(d / "a.vtkhdf", a), turbolbm::Error);
    CHECK_FALSE(fs::exists(d / "a.vtkhdf"));
    CHECK_FALSE(fs::exists(d / "a.vtkhdf.tmp"));
}
