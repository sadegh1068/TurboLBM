#pragma once

#include <doctest/doctest.h>

#include <algorithm>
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
#include "backend/probe.hpp"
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

#include "../../common/m53_curv_rig.hpp"
#include "../../common/m54_fs_init_rig.hpp"

namespace turbolbm::test::m53 {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;

inline const char* test_kernels() {
    return R"CL(
KERNEL void tst_kappa(GLOBAL float* phi, GLOBAL uint* cand, GLOBAL float* out, uint n) {
  size_t i = get_global_id(0);
  if (i < n) {
    float p[27];
    for (int k = 0; k < 27; ++k) p[k] = phi[27 * i + k];
    out[i] = fs_kappa(p, cand[i]);
  }
}
)CL";
}

class DeviceKappa {
public:
    explicit DeviceKappa(const std::string& cache_name) : dev_(be::test_device()) {
        be::fresh_cache_dir(cache_name);
        const std::string src = std::string(be::portability_prologue()) + "\n" + turbolbm::test::m52::read_text(plic_clh_path()) + "\n" + turbolbm::test::m52::read_text(clh_path()) + "\n" + test_kernels();
        const std::vector<be::KernelSignature> sigs{{"tst_kappa", {{"phi", turbolbm::ArgType::buffer}, {"cand", turbolbm::ArgType::buffer}, {"out", turbolbm::ArgType::buffer}, {"n", turbolbm::ArgType::u32}}}};
        prog_ = dev_.build(src, sigs, be::BuildOptions{});
        queue_ = dev_.queue();
    }

    std::vector<float> run(const std::vector<float>& phi, const std::vector<std::uint32_t>& cand) {
        REQUIRE(phi.size() == 27 * cand.size());
        const std::size_t total = cand.size();
        std::vector<float> out(total);
        constexpr std::size_t chunk = std::size_t{1} << 17;
        be::Kernel& k = prog_->kernel("tst_kappa");
        for (std::size_t first = 0; first < total; first += chunk) {
            const std::size_t n = std::min(chunk, total - first);
            auto bp = dev_.allocate(be::BufferDesc{n * 27u * 4u, false});
            auto bc = dev_.allocate(be::BufferDesc{n * 4u, false});
            auto bo = dev_.allocate(be::BufferDesc{n * 4u, false});
            queue_->write(*bp, 0, n * 27u * 4u, phi.data() + 27 * first);
            queue_->write(*bc, 0, n * 4u, cand.data() + first);
            k.set("phi", *bp);
            k.set("cand", *bc);
            k.set("out", *bo);
            k.set("n", static_cast<std::uint32_t>(n));
            be::Launch l;
            l.dims = 1;
            l.global = {(n + 63) / 64 * 64, 1, 1};
            l.local = {64, 1, 1};
            queue_->launch(k, l).wait();
            queue_->read(*bo, 0, n * 4u, out.data() + first).wait();
            queue_->finish();
        }
        return out;
    }

private:
    be::Device& dev_;
    std::unique_ptr<be::Program> prog_;
    std::unique_ptr<be::Queue> queue_;
};

inline DeviceKappa& shared_device_kappa() {
    static DeviceKappa d("m53_library");
    return d;
}

struct Packed {
    std::vector<float> phi;
    std::vector<std::uint32_t> cand;
    std::vector<double> host;
    std::vector<std::size_t> cells;
};
inline Packed pack_field(const std::vector<double>& f, const Dims3& d, const std::vector<std::uint8_t>* wall = nullptr, std::size_t stride = 1, bool with_host = true) {
    Packed p;
    const auto cells = interface_cells(f, d, wall);
    for (std::size_t c = 0; c < cells.size(); c += stride) {
        const Dims3 q = unlin(d, cells[c]);
        double st[27];
        const std::uint32_t cand = gather27(f, d, q[0], q[1], q[2], st, wall);
        for (int i = 0; i < 27; ++i) p.phi.push_back(static_cast<float>(st[i]));
        p.cand.push_back(cand);
        p.cells.push_back(cells[c]);
    }
    if (!with_host) return p;
    p.host.reserve(p.cand.size());
    for (std::size_t k = 0; k < p.cand.size(); ++k) p.host.push_back(kappa_host(&p.phi[27 * k], p.cand[k]).kappa);
    return p;
}

using turbolbm::test::m54::FsKind;
using turbolbm::test::m54::PI;

inline md::ModelConfig curv_config(const turbolbm::test::m54::Dims& dims, bool field = true) {
    const turbolbm_m13b::Row row{turbolbm_m13b::LatSpec{"d3q19", dims}, turbolbm_m13b::Coll::srt, md::Elem::f32, md::WallMode::one_step};
    md::ModelConfig cfg = turbolbm_m13b::config_of(row, "streaming.inplace");
    cfg.modules.push_back("free_surface");
    if (field) cfg.modules.push_back("free_surface.curvature");
    return cfg;
}
inline md::ModelRegistry curv_registry(const turbolbm::test::m54::Dims& dims) {
    const md::ModelConfig cfg = curv_config(dims);
    return md::build_registry(md::resolve(turbolbm_m13b::modules(), cfg), cfg);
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
inline std::vector<std::uint8_t> group_codes(const md::ModelRegistry& reg, const std::vector<std::byte>& words, const char* group) {
    const md::BitGroup* g = reg.celltypes.find(group);
    REQUIRE(g != nullptr);
    const std::size_t w = md::elem_bytes(reg.celltypes.elem());
    std::vector<std::uint8_t> out(words.size() / w);
    for (std::size_t n = 0; n < out.size(); ++n) {
        std::uint32_t v = 0;
        std::memcpy(&v, &words[n * w], w);
        out[n] = static_cast<std::uint8_t>((v & g->mask()) >> g->offset);
    }
    return out;
}

struct CurvCase {
    Dims3 dims{};
    std::vector<double> phi;
    std::vector<std::uint8_t> wall;
    turbolbm::test::m54::Dims udims() const { return {static_cast<std::uint32_t>(dims[0]), static_cast<std::uint32_t>(dims[1]), static_cast<std::uint32_t>(dims[2])}; }
    std::size_t N() const { return phi.size(); }
};
inline CurvCase make_curv_case(const Dims3& dims, std::vector<double> phi) {
    CurvCase c;
    c.dims = dims;
    c.phi = std::move(phi);
    c.wall.assign(c.phi.size(), 0);
    for (int z = 0; z < dims[2]; ++z)
        for (int y = 0; y < dims[1]; ++y)
            for (int x = 0; x < dims[0]; ++x)
                if (x == 0 || y == 0 || z == 0 || x == dims[0] - 1 || y == dims[1] - 1 || z == dims[2] - 1) c.wall[lin(dims, x, y, z)] = 1;
    return c;
}

struct CurvResult {
    std::vector<float> phi;
    std::vector<std::uint8_t> phase;
    std::vector<float> kappa;
    sm::FsCurvatureSums sums;
    std::size_t n_interface = 0;
};

inline void load_case(const CurvCase& c, const md::ModelRegistry& reg, auto&& write) {
    std::vector<FsKind> kind(c.N());
    for (std::size_t n = 0; n < c.N(); ++n) kind[n] = c.wall[n] != 0 ? FsKind::wall : FsKind::managed;
    std::vector<float> phi(c.N()), rho(c.N(), 1.0f), u(3 * c.N(), 0.0f);
    for (std::size_t n = 0; n < c.N(); ++n) phi[n] = c.wall[n] != 0 ? 0.0f : static_cast<float>(c.phi[n]);
    write("celltype", kind_words(reg, kind));
    write("rho", bytes_of_f32(rho));
    write("u", bytes_of_f32(u));
    write("fill_level", bytes_of_f32(phi));
}
inline void read_result(CurvResult& r, const md::ModelRegistry& reg, auto&& read, bool field = true) {
    r.phi = f32_of_bytes(read("fill_level"));
    r.phase = group_codes(reg, read("celltype"), "phase");
    if (field) r.kappa = f32_of_bytes(read("curvature"));
    r.n_interface = static_cast<std::size_t>(std::count(r.phase.begin(), r.phase.end(), PI));
}

struct Single {
    sm::BuiltModel built;
    sm::Driver drv;
    bool field;
    explicit Single(const CurvCase& c, bool with_field = true)
        : built(sm::build_model(be::test_device(), turbolbm_m13b::modules(), curv_config(c.udims(), with_field))),
          drv(be::test_device(), built, turbolbm_m12b::computed_schedule(turbolbm_m13b::modules(), built)),
          field(with_field) {
        load_case(c, built.registry, [&](const char* f, const std::vector<std::byte>& b) { drv.write_field(f, b); });
        drv.setup();
    }
    CurvResult read(const sm::FsCurvatureSums& sums) {
        CurvResult r;
        r.sums = sums;
        read_result(r, built.registry, [&](const char* f) { return drv.read_field(f); }, field);
        return r;
    }
};

inline CurvResult run_single(const CurvCase& c, float kappa_t, bool with_field = true) {
    Single s(c, with_field);
    return s.read(s.drv.fs_curvature(kappa_t));
}

struct Cuts {
    std::vector<std::uint32_t> x, y, z;
};
inline CurvResult run_group(const CurvCase& c, const Cuts& cuts, float kappa_t, bool stale_halo = false) {
    std::vector<be::Device*> devs{&be::test_device()};
    sm::BlockGroupConfig bc;
    bc.model = curv_config(c.udims());
    bc.partition.global = c.udims();
    bc.partition.cuts = {cuts.x, cuts.y, cuts.z};
    bc.partition.periodic = {false, false, false};
    bc.partition.halo = 1;
    bc.partition.devices = 1;
    sm::BlockGroup g(std::span<be::Device* const>(devs.data(), devs.size()), turbolbm_m13b::modules(), bc);
    const md::ModelRegistry& reg = g.model(0).registry;
    load_case(c, reg, [&](const char* f, const std::vector<std::byte>& b) { g.write_field(f, b); });
    g.setup();
    if (stale_halo) {
        for (std::size_t b = 0; b < g.size(); ++b) {
            std::vector<float> loc = f32_of_bytes(g.driver(b).read_field("fill_level"));
            const std::uint64_t n_loc = loc.size();
            REQUIRE(n_loc == g.partition().blocks()[b].cells_padded());
            for (std::uint64_t n = 0; n < n_loc; ++n)
                if (!g.partition().is_owned(static_cast<std::uint32_t>(b), n)) loc[n] = 0.0f;
            g.driver(b).write_field("fill_level", bytes_of_f32(loc));
        }
    }
    CurvResult r;
    r.sums = g.fs_curvature(kappa_t);
    read_result(r, reg, [&](const char* f) { return g.read_field(f); });
    return r;
}

struct HostField {
    std::vector<double> kappa;
    std::vector<std::size_t> cells;
    std::vector<HostKappa> detail;
};
inline HostField host_reference(const CurvCase& c, const CurvResult& r) {
    HostField h;
    h.kappa.assign(c.N(), 0.0);
    std::vector<double> f(c.N());
    for (std::size_t n = 0; n < c.N(); ++n) f[n] = static_cast<double>(r.phi[n]);
    for (std::size_t n = 0; n < c.N(); ++n) {
        if (r.phase[n] != PI) continue;
        const Dims3 q = unlin(c.dims, n);
        REQUIRE((q[0] >= 1 && q[1] >= 1 && q[2] >= 1 && q[0] + 1 < c.dims[0] && q[1] + 1 < c.dims[1] && q[2] + 1 < c.dims[2]));
        double st[27];
        const std::uint32_t cand = gather27(f, c.dims, q[0], q[1], q[2], st, &c.wall);
        const HostKappa k = kappa_host(st, cand);
        h.kappa[n] = k.kappa;
        h.cells.push_back(n);
        h.detail.push_back(k);
    }
    return h;
}

}
