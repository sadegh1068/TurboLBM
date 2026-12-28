#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "../l1_device.hpp"
#include "../modules_core/modules_root.hpp"
#include "m61b_iface.hpp"
#include "model/modules/registry.hpp"
#include "sim/api/engine.hpp"

namespace turbolbm_m61b {

namespace be = turbolbm::backend;
namespace sa = turbolbm::sim::api;
using U3 = std::array<std::uint32_t, 3>;

inline const md::ModuleRegistry& modules() {
    struct Holder {
        md::ModuleRegistry reg;
        Holder() {
            reg.load_tree(turbolbm_m08::modules_root());
            reg.load_tree(std::filesystem::path(TURBOLBM_SOURCE_DIR) / "tests" / "l1" / "render_read_only" / "modules");
        }
    };
    static Holder h;
    return h.reg;
}

inline md::ModelConfig plain_config(const U3& shape) {
    md::ModelConfig cfg;
    cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "output.fields", "test.render_probe"};
    cfg.storage["f"] = md::Elem::f32;
    cfg.wall = md::WallMode::one_step;
    cfg.f16s = md::F16sVariant::software;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only};
    cfg.block = md::BlockGeometry{shape, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    cfg.params["omega"] = md::ParamValue{{1.6}, false};
    cfg.params["body_force"] = md::ParamValue{{2.0e-5, 0.0, 0.0}, false};
    return cfg;
}

inline bool is_wall(const U3& n, std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    if (z == 0 || z + 1 == n[2]) return true;
    return x >= 22 && x < 26 && y >= 18 && y < 22 && z >= 14 && z < 18;
}

struct Initial {
    std::vector<std::byte> celltype, rho, u, iso;
};

template <class T>
std::vector<std::byte> bytes_of(const std::vector<T>& v) {
    std::vector<std::byte> b(v.size() * sizeof(T));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

inline Initial initial_state(const U3& n, const md::CelltypeLayout& layout) {
    const md::BitGroup* kind = layout.find("kind");
    REQUIRE(kind != nullptr);
    const std::size_t width = md::elem_bytes(layout.elem());
    const std::size_t cells = static_cast<std::size_t>(n[0]) * n[1] * n[2];
    Initial s;
    s.celltype.assign(cells * width, std::byte{0});
    std::vector<float> rho(cells), u(3 * cells), iso(cells);
    for (std::uint32_t z = 0; z < n[2]; ++z)
        for (std::uint32_t y = 0; y < n[1]; ++y)
            for (std::uint32_t x = 0; x < n[0]; ++x) {
                const std::size_t i = x + static_cast<std::size_t>(n[0]) * (y + static_cast<std::size_t>(n[1]) * z);
                const double fx = 6.283185307179586 * x / n[0], fy = 6.283185307179586 * y / n[1], fz = 6.283185307179586 * z / n[2];
                const bool wall = is_wall(n, x, y, z);
                if (wall) {
                    const std::uint32_t word = kind->code("wall");
                    std::memcpy(&s.celltype[i * width], &word, width);
                }
                rho[i] = static_cast<float>(1.0 + 0.01 * std::sin(fx) * std::cos(fy));
                u[0 * cells + i] = wall ? 0.0f : static_cast<float>(0.02 * std::sin(fy + 0.5 * fz));
                u[1 * cells + i] = wall ? 0.0f : static_cast<float>(0.015 * std::cos(fx - fz));
                u[2 * cells + i] = wall ? 0.0f : static_cast<float>(0.01 * std::sin(fx + fy));
                iso[i] = static_cast<float>(0.5 + 0.4 * std::sin(1.3 * fx + 0.7 * fy) * std::cos(0.9 * fz + 0.3));
            }
    s.rho = bytes_of(rho);
    s.u = bytes_of(u);
    s.iso = bytes_of(iso);
    return s;
}

inline std::unique_ptr<sa::Engine> make_plain_engine(const U3& shape, const U3& blocks, const md::ModelConfig& cfg, std::array<bool, 3> periodic = {true, true, true}) {
    be::Device* dev = &be::test_device();
    std::unique_ptr<sa::Engine> eng = sa::make_engine(blocks, periodic, std::span<be::Device* const>(&dev, 1), modules(), cfg, turbolbm::sim::DriverOptions{});
    const Initial s = initial_state(shape, eng->celltypes());
    eng->upload_initial("celltype", s.celltype);
    eng->upload_initial("rho", s.rho);
    eng->upload_initial("u", s.u);
    eng->upload_initial("iso", s.iso);
    eng->setup();
    return eng;
}

using FieldBytes = std::vector<std::pair<std::string, std::vector<std::byte>>>;
inline std::vector<std::byte> owned_raw_slots(sa::Engine& eng, const md::FieldSpec& f, const U3& global) {
    const std::vector<turbolbm::sim::RawState> states = eng.raw_states();
    const auto places = eng.partition();
    REQUIRE(states.size() == places.size());
    const std::size_t eb = md::elem_bytes(f.elem), comps = static_cast<std::size_t>(f.components) * f.copies;
    const std::size_t gcells = static_cast<std::size_t>(global[0]) * global[1] * global[2];
    std::vector<std::byte> out(comps * gcells * eb);
    for (std::size_t b = 0; b < states.size(); ++b) {
        const auto& p = places[b];
        const md::BlockGeometry g{p.owned, p.split, p.halo};
        const std::vector<std::byte>* buf = nullptr;
        for (const auto& [name, bytes] : states[b].fields)
            if (name == f.name) buf = &bytes;
        REQUIRE(buf != nullptr);
        const std::size_t np = static_cast<std::size_t>(g.cells_padded());
        REQUIRE_MESSAGE(buf->size() == comps * np * eb, "raw buffer of " << f.name << " has " << buf->size() << " bytes, expected " << comps * np * eb);
        for (std::uint32_t z = 0; z < p.owned[2]; ++z)
            for (std::uint32_t y = 0; y < p.owned[1]; ++y)
                for (std::uint32_t x = 0; x < p.owned[0]; ++x) {
                    const std::size_t n = static_cast<std::size_t>(g.owned_index(x, y, z));
                    const std::size_t gi = (p.offset[0] + x) + static_cast<std::size_t>(global[0]) * ((p.offset[1] + y) + static_cast<std::size_t>(global[1]) * (p.offset[2] + z));
                    for (std::size_t k = 0; k < comps; ++k) std::memcpy(&out[(k * gcells + gi) * eb], &(*buf)[(k * np + n) * eb], eb);
                }
    }
    return out;
}

inline FieldBytes owned_fields(sa::Engine& eng, const U3& global) {
    FieldBytes out;
    for (const md::FieldSpec& f : eng.registry().fields()) {
        if (f.persistence == md::Persistence::scratch) continue;
        if (f.kind == md::FieldKind::sparse || f.kind == md::FieldKind::lagrangian) continue;
        if (f.kind == md::FieldKind::ddf)
            out.emplace_back(f.name, owned_raw_slots(eng, f, global));
        else
            out.emplace_back(f.name, eng.host(f.name).bytes);
    }
    return out;
}

struct Diff {
    std::vector<std::string> fields;
    std::vector<std::string> first;
    std::size_t bytes = 0;
};
inline Diff compare(const FieldBytes& a, const FieldBytes& b, std::size_t limit = 20) {
    Diff d;
    if (a.size() != b.size()) {
        d.fields.push_back("<field lists differ in length>");
        d.bytes = 1;
        return d;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].first != b[i].first || a[i].second.size() != b[i].second.size()) {
            d.fields.push_back(a[i].first + " (size)");
            d.bytes += 1;
            continue;
        }
        std::size_t n = 0;
        for (std::size_t k = 0; k < a[i].second.size(); ++k)
            if (a[i].second[k] != b[i].second[k]) {
                if (d.first.size() < limit) d.first.push_back(a[i].first + "," + std::to_string(k));
                ++n;
            }
        if (n != 0) d.fields.push_back(a[i].first);
        d.bytes += n;
    }
    return d;
}

inline void write_differences(const std::string& test, const std::string& label, const Diff& d) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::current_path() / "test-output" / test;
    std::error_code ec;
    fs::create_directories(dir, ec);
    std::ofstream out(dir / "first_differences.csv", std::ios::app);
    for (const std::string& l : d.first) out << label << "," << l << "\n";
}

#if M61B_HAVE_IMAGES

template <class Out, class Access = turbolbm::sim::api::ImageOutputsTestAccess>
bool allow_unrequested_halo(Out& o) {
    if constexpr (requires { Access::allow_unrequested_halo(o); }) {
        Access::allow_unrequested_halo(o);
        return true;
    } else {
        return false;
    }
}
#define M61B_NEED_BYPASS(out)     do { if (!::turbolbm_m61b::allow_unrequested_halo(out)) FAIL("interface missing: turbolbm::sim::api::ImageOutputsTestAccess::allow_unrequested_halo (images_test.hpp, GFX-26 bypass)"); } while (0)

inline std::vector<std::uint32_t> merged_colour(const std::vector<turbolbm::render::Frame>& frames) {
    REQUIRE(!frames.empty());
    std::vector<std::uint32_t> m(frames[0].colour.size(), 0u);
    for (const turbolbm::render::Frame& f : frames) {
        REQUIRE(f.colour.size() == m.size());
        REQUIRE(f.depth.size() == m.size());
        for (std::size_t i = 0; i < m.size(); ++i) m[i] ^= f.colour[i] ^ 0xFFFFFFFFu;
    }
    return m;
}

inline bool depth_untouched(const std::vector<turbolbm::render::Frame>& frames) {
    for (const turbolbm::render::Frame& f : frames)
        for (std::uint32_t d : f.depth)
            if (d != 0xFFFFFFFFu) return false;
    return true;
}

#endif

}
