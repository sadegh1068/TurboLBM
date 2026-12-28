#pragma once

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "domain/partition.hpp"
#include "l1_device.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"
#include "reference/pair_rig.hpp"
#include "sim/core/blocks.hpp"
#include "sim/core/driver.hpp"
#include "sim_core/m12b_rig.hpp"

#include "../../common/m54_fs_init_rig.hpp"

namespace turbolbm_m54 {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
namespace dm = turbolbm::domain;
using namespace turbolbm::test::m54;

inline md::ModelConfig fs_config(const Dims& dims) {
    const turbolbm_m13b::Row row{turbolbm_m13b::LatSpec{"d3q19", dims}, turbolbm_m13b::Coll::srt, md::Elem::f32, md::WallMode::one_step};
    md::ModelConfig cfg = turbolbm_m13b::config_of(row, "streaming.inplace");
    cfg.modules.push_back("free_surface");
    return cfg;
}

inline md::ModelRegistry fs_registry(const Dims& dims) {
    const md::ModelConfig cfg = fs_config(dims);
    return md::build_registry(md::resolve(turbolbm_m13b::modules(), cfg), cfg);
}

struct Case {
    Dims dims{14, 12, 10};
    std::vector<FsKind> kind;
    std::vector<float> phi_in, rho, u;
    std::uint32_t x_cut = 8, y_cut = 6;

    std::size_t N() const { return cells_of(dims); }
};

inline Case make_case() {
    Case c;
    const Dims d = c.dims;
    const std::size_t N = c.N();
    c.kind = closed_box_kind(d);
    c.phi_in.assign(N, 0.0f);
    c.rho.assign(N, 1.0f);
    c.u.assign(3 * N, 0.0f);
    for (std::uint32_t z = 1; z + 1 < d[2]; ++z)
        for (std::uint32_t y = 1; y + 1 < d[1]; ++y)
            for (std::uint32_t x = 1; x + 1 < d[0]; ++x) {
                const std::size_t n = index_of(d, x, y, z);
                float v = 0.0f;
                if (x <= 7 && z <= 4) v = 1.0f;
                if (x <= 7 && z == 5) v = 0.5f;
                const double bx = x - 4.0, by = y - 6.0, bz = z - 2.0;
                if (bx * bx + by * by + bz * bz < 2.2 * 2.2) v = 0.0f;
                const double r = std::sqrt((x - 9.0) * (x - 9.0) + (y - 4.0) * (y - 4.0) + (z - 7.0) * (z - 7.0));
                const double drop = std::fmin(std::fmax(0.5 - (r - 2.5), 0.0), 1.0);
                if (drop > 0.0 && v == 0.0f) v = static_cast<float>(drop);
                c.phi_in[n] = v;
                c.rho[n] = static_cast<float>(1.0 + 0.02 * std::sin(0.7 * x + 0.3 * y + 0.5 * z));
                c.u[0 * N + n] = static_cast<float>(0.03 * std::sin(0.4 * x + 0.9 * y));
                c.u[1 * N + n] = static_cast<float>(0.02 * std::cos(0.5 * y + 0.7 * z));
                c.u[2 * N + n] = static_cast<float>(0.025 * std::sin(0.3 * x + 0.6 * z + 1.0));
            }
    for (std::uint32_t z = 1; z <= 2; ++z)
        for (std::uint32_t y = 1; y <= 2; ++y)
            for (std::uint32_t x = 6; x <= 7; ++x) c.kind[index_of(d, x, y, z)] = FsKind::wall;
    return c;
}

inline FsInitGrid grid_of_case(const Case& c) {
    FsInitGrid g = make_grid(c.dims, {false, false, false}, "d3q19", c.phi_in, c.kind);
    g.rho = c.rho;
    g.u = c.u;
    return g;
}

inline std::vector<std::byte> bytes_of_f32(const std::vector<float>& v) {
    std::vector<std::byte> b(v.size() * sizeof(float));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}
inline std::vector<float> f32_of_bytes(const std::vector<std::byte>& b) {
    std::vector<float> v(b.size() / sizeof(float));
    std::memcpy(v.data(), b.data(), v.size() * sizeof(float));
    return v;
}

inline std::vector<std::byte> kind_words(const md::ModelRegistry& reg, const std::vector<FsKind>& kind) {
    const md::BitGroup* k = reg.celltypes.find("kind");
    REQUIRE(k != nullptr);
    const std::size_t w = md::elem_bytes(reg.celltypes.elem());
    const std::uint32_t code[2] = {k->code("fluid"), k->code("wall")};
    std::vector<std::byte> out(kind.size() * w);
    for (std::size_t n = 0; n < kind.size(); ++n) std::memcpy(&out[n * w], &code[kind[n] == FsKind::wall ? 1 : 0], w);
    return out;
}

inline std::uint32_t word_at(const std::vector<std::byte>& words, std::size_t w, std::size_t n) {
    std::uint32_t v = 0;
    std::memcpy(&v, &words[n * w], w);
    return v;
}

inline std::vector<std::uint8_t> group_codes(const md::ModelRegistry& reg, const std::vector<std::byte>& words, const char* group) {
    const md::BitGroup* g = reg.celltypes.find(group);
    REQUIRE(g != nullptr);
    const std::size_t w = md::elem_bytes(reg.celltypes.elem());
    std::vector<std::uint8_t> out(words.size() / w);
    for (std::size_t n = 0; n < out.size(); ++n) out[n] = static_cast<std::uint8_t>((word_at(words, w, n) & g->mask()) >> g->offset);
    return out;
}

struct State {
    std::vector<std::byte> words, phi, mass, mex, rho, u;
};

inline std::size_t byte_diff(const std::vector<std::byte>& a, const std::vector<std::byte>& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d += a[i] != b[i] ? 1u : 0u;
    return d;
}

struct Diff {
    std::size_t words = 0, phi = 0, mass = 0, mex = 0, rho = 0, u = 0;
    std::size_t total() const { return words + phi + mass + mex + rho + u; }
};
inline Diff diff_of(const State& a, const State& b) { return {byte_diff(a.words, b.words), byte_diff(a.phi, b.phi), byte_diff(a.mass, b.mass), byte_diff(a.mex, b.mex), byte_diff(a.rho, b.rho), byte_diff(a.u, b.u)}; }

struct Cuts {
    std::vector<std::uint32_t> x, y, z;
};

inline std::unique_ptr<sm::BlockGroup> make_group(const Case& c, const Cuts& cuts, sm::FsInitFault fault = sm::FsInitFault::none) {
    std::vector<be::Device*> devs{&be::test_device()};
    sm::BlockGroupConfig bc;
    bc.model = fs_config(c.dims);
    bc.partition.global = c.dims;
    bc.partition.cuts = {cuts.x, cuts.y, cuts.z};
    bc.partition.periodic = {false, false, false};
    bc.partition.halo = 1;
    bc.partition.devices = 1;
    bc.fs_init_fault = fault;
    return std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(devs.data(), devs.size()), turbolbm_m13b::modules(), bc);
}

inline State run_group(const Case& c, const Cuts& cuts, sm::FsInitFault fault = sm::FsInitFault::none) {
    const auto g = make_group(c, cuts, fault);
    const md::ModelRegistry& reg = g->model(0).registry;
    g->write_field("celltype", kind_words(reg, c.kind));
    g->write_field("rho", bytes_of_f32(c.rho));
    g->write_field("u", bytes_of_f32(c.u));
    g->write_field("fill_level", bytes_of_f32(c.phi_in));
    g->setup();
    State s;
    s.words = g->read_field("celltype");
    s.phi = g->read_field("fill_level");
    s.mass = g->read_field("mass");
    s.mex = g->read_field("excess_mass");
    s.rho = g->read_field("rho");
    s.u = g->read_field("u");
    return s;
}

struct Single {
    sm::BuiltModel built;
    sm::Driver drv;
    explicit Single(const md::ModelConfig& cfg)
        : built(sm::build_model(be::test_device(), turbolbm_m13b::modules(), cfg)),
          drv(be::test_device(), built, turbolbm_m12b::computed_schedule(turbolbm_m13b::modules(), built)) {}

    void load(const Case& c) {
        drv.write_field("celltype", kind_words(built.registry, c.kind));
        drv.write_field("rho", bytes_of_f32(c.rho));
        drv.write_field("u", bytes_of_f32(c.u));
        drv.write_field("fill_level", bytes_of_f32(c.phi_in));
    }
    State state() {
        State s;
        s.words = drv.read_field("celltype");
        s.phi = drv.read_field("fill_level");
        s.mass = drv.read_field("mass");
        s.mex = drv.read_field("excess_mass");
        s.rho = drv.read_field("rho");
        s.u = drv.read_field("u");
        return s;
    }
};

inline double feq_shifted(const turbolbm::Lattice& lat, int k, double rho, const std::array<double, 3>& u) {
    const auto& c = lat.c[static_cast<std::size_t>(k)];
    const double w = lat.w[static_cast<std::size_t>(k)];
    const double cu = c[0] * u[0] + c[1] * u[1] + c[2] * u[2];
    const double uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    return w * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * uu) - w;
}

}
