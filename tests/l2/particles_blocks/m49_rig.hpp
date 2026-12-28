#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "../../l1/particles_two_way/m48_rig.hpp"
#include "sim/core/blocks.hpp"
#include "sim/io/checkpoint/checkpoint.hpp"
#include "sim/io/checkpoint/partition.hpp"
#include "sim/lagrangian/particle_set.hpp"

namespace turbolbm::test::m49 {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
namespace dm = turbolbm::domain;
namespace ck = turbolbm::sim::ckpt;
namespace lag = turbolbm::sim::lagrangian;
using namespace turbolbm::test::m48;
using lag::Bins;
using lag::GhostRecord;
using lag::ParticleImage;
using lag::ParticleRecord;
using lag::ParticleState;
using Cuts = std::array<std::vector<std::uint32_t>, 3>;

inline constexpr const char* kStepClass = "writing";
inline constexpr std::uint64_t kChunk = 10;

inline void init_cache(const char* name = "m49_l2") { (void)device_for(name); }

inline const md::ModuleRegistry& registry() {
    static const md::ModuleRegistry r = TwoWay::make_registry();
    return r;
}

struct Case {
    std::array<std::uint32_t, 3> box{32, 32, 34};
    std::array<bool, 3> periodic{true, true, false};
    int kernel = 0, integrator = 0;
    std::uint32_t capacity = 2048;
    double tau = 0.8;
    std::array<double, 3> body_force{1e-5, 0.0, 0.0};
    float u_amp = 0.0f;
    std::uint64_t u_seed = 0;
    std::array<float, 3> u_mean{0.0f, 0.0f, 0.0f};
    std::function<void(std::vector<float>& u, const Case&)> u_edit;
    bool health = false;
    sm::ExchangeFault fault = sm::ExchangeFault::none;
    std::size_t cells() const { return static_cast<std::size_t>(box[0]) * box[1] * box[2]; }
    std::size_t at(std::uint32_t x, std::uint32_t y, std::uint32_t z) const { return x + static_cast<std::size_t>(box[0]) * (y + static_cast<std::size_t>(box[1]) * z); }
};

inline md::ModelConfig model_of(const Case& c) {
    TwoWayOptions o;
    o.kernel = c.kernel;
    o.integrator = c.integrator;
    o.capacity = c.capacity;
    o.tau = c.tau;
    o.box = c.box;
    o.health = c.health;
    md::ModelConfig cfg = two_way_config(o);
    cfg.params["body_force"] = md::ParamValue{{c.body_force[0], c.body_force[1], c.body_force[2]}, false};
    return cfg;
}

inline std::unique_ptr<sm::BlockGroup> make_group(const Case& c, const Cuts& cuts = {}) {
    sm::BlockGroupConfig bc;
    bc.model = model_of(c);
    bc.partition.global = c.box;
    bc.partition.cuts = cuts;
    bc.partition.periodic = c.periodic;
    bc.partition.halo = 1;
    bc.driver.allow_lagrangian = true;
    if (c.health) bc.driver.health_interval = 1;
    bc.fault = c.fault;
    std::vector<be::Device*> devs{&be::test_device()};
    return std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(devs.data(), devs.size()), registry(), bc);
}

inline std::vector<float> initial_u(const Case& c) {
    const std::size_t N = c.cells();
    std::vector<float> u(3 * N, 0.0f);
    if (c.u_amp > 0.0f) {
        std::mt19937_64 g(c.u_seed);
        std::uniform_real_distribution<float> uf(-c.u_amp, c.u_amp);
        for (float& v : u) v = uf(g);
    }
    for (std::size_t a = 0; a < 3; ++a)
        for (std::size_t n = 0; n < N; ++n) u[a * N + n] += c.u_mean[a];
    if (c.u_edit) c.u_edit(u, c);
    for (std::uint32_t z = 0; z < c.box[2]; ++z)
        for (std::uint32_t y = 0; y < c.box[1]; ++y)
            for (std::uint32_t x = 0; x < c.box[0]; ++x) {
                const bool wall = (!c.periodic[0] && (x == 0 || x + 1 == c.box[0])) || (!c.periodic[1] && (y == 0 || y + 1 == c.box[1])) || (!c.periodic[2] && (z == 0 || z + 1 == c.box[2]));
                if (wall)
                    for (std::size_t a = 0; a < 3; ++a) u[a * N + c.at(x, y, z)] = 0.0f;
            }
    return u;
}

inline void write_state(sm::BlockGroup& g, const Case& c) {
    const std::size_t N = c.cells();
    const auto& reg = g.model(0).registry;
    const std::size_t w = md::elem_bytes(reg.celltypes.elem());
    const std::uint32_t wall = reg.celltypes.find("kind")->code("wall");
    std::vector<std::byte> ct(N * w, std::byte{0});
    for (std::uint32_t z = 0; z < c.box[2]; ++z)
        for (std::uint32_t y = 0; y < c.box[1]; ++y)
            for (std::uint32_t x = 0; x < c.box[0]; ++x) {
                const bool is_wall = (!c.periodic[0] && (x == 0 || x + 1 == c.box[0])) || (!c.periodic[1] && (y == 0 || y + 1 == c.box[1])) || (!c.periodic[2] && (z == 0 || z + 1 == c.box[2]));
                if (is_wall) std::memcpy(&ct[c.at(x, y, z) * w], &wall, w);
            }
    g.write_field("celltype", ct);
    g.write_field("rho", turbolbm_m09b::bytes_of(std::vector<float>(N, 1.0f)));
    g.write_field("u", turbolbm_m09b::bytes_of(initial_u(c)));
}

inline std::array<std::uint32_t, 3> key_of(const Case& c, const std::array<std::int32_t, 3>& idx) {
    std::array<std::uint32_t, 3> k{};
    for (int a = 0; a < 3; ++a) {
        const std::int64_t L = c.box[a], i = idx[a];
        k[a] = static_cast<std::uint32_t>(c.periodic[a] ? ((i % L) + L) % L : std::min<std::int64_t>(std::max<std::int64_t>(i, 0), L - 1));
    }
    return k;
}

inline void seed_particles(sm::BlockGroup& g, const Case& c, const std::vector<HP>& ps) {
    std::vector<std::vector<ParticleRecord>> per(g.size());
    std::uint64_t next = 0;
    for (const HP& p : ps) {
        const ParticleRecord r = make_record(p);
        per[g.partition().owner(key_of(c, r.index))].push_back(r);
        next = std::max(next, p.id + 1);
    }
    for (std::size_t b = 0; b < g.size(); ++b) {
        lag::ParticleSet& set = g.driver(b).particle_set();
        if (!per[b].empty()) set.add(per[b]);
        ParticleState st = set.state();
        st.next_id = next;
        set.set_state(st);
    }
}

inline std::vector<HP> p1_particles() {
    static const Npz z(std::string(TURBOLBM_SOURCE_DIR) + "/tests/oracles/m49_samples.npz");
    std::vector<HP> v = sample_particles(sample_array<std::int32_t>(z, "p1_i", 3072), sample_array<float>(z, "p1_s", 3072));
    for (std::size_t q = 0; q < v.size(); ++q) {
        v[q].force_carrying = q < 512;
        v[q].F = v[q].force_carrying ? std::array<float, 3>{0.0f, 0.0f, -1e-5f} : std::array<float, 3>{0.0f, 0.0f, 0.0f};
    }
    return v;
}

inline std::vector<HP> random_particles(std::uint64_t seed, std::size_t n, const std::array<double, 3>& lo, const std::array<double, 3>& hi, double sigma, std::size_t tracer_every = 0) {
    std::mt19937_64 g(seed);
    std::uniform_real_distribution<double> ur(0.0, 1.0);
    std::normal_distribution<double> nd(0.0, sigma);
    std::vector<HP> v;
    for (std::size_t q = 0; q < n; ++q) {
        HP p;
        p.id = q;
        for (int a = 0; a < 3; ++a) {
            const double x = lo[a] + (hi[a] - lo[a]) * ur(g);
            p.i[a] = static_cast<int>(std::floor(x));
            p.s[a] = static_cast<float>(x - p.i[a]);
            if (p.s[a] >= 1.0f) p.s[a] = 0.0f, p.i[a] += 1;
            p.F[a] = static_cast<float>(nd(g));
        }
        p.force_carrying = tracer_every == 0 || (q + 1) % tracer_every != 0;
        v.push_back(p);
    }
    return v;
}

inline ParticleImage image_of(sm::BlockGroup& g) {
    std::vector<ParticleImage> v;
    for (std::size_t b = 0; b < g.size(); ++b) v.push_back(g.driver(b).particle_set().checkpoint_image());
    return lag::merge_images(v);
}

inline std::vector<std::vector<ParticleRecord>> slots_of(sm::BlockGroup& g) {
    std::vector<std::vector<ParticleRecord>> v;
    for (std::size_t b = 0; b < g.size(); ++b) v.push_back(g.driver(b).particle_set().read_slots());
    return v;
}

inline std::vector<std::vector<GhostRecord>> ghosts_of(sm::BlockGroup& g) {
    std::vector<std::vector<GhostRecord>> v;
    for (std::size_t b = 0; b < g.size(); ++b) v.push_back(g.driver(b).particle_set().read_ghosts());
    return v;
}

inline bool ghosts_ascending(const std::vector<GhostRecord>& v) {
    for (std::size_t i = 1; i < v.size(); ++i)
        if (!(v[i - 1].id < v[i].id)) return false;
    return true;
}

struct Snapshot {
    ParticleImage image;
    std::vector<float> u, force_spread;
    std::vector<std::byte> f;
    std::size_t ghosts = 0;
};

inline Snapshot snapshot(sm::BlockGroup& g, bool fields = true) {
    Snapshot s;
    s.image = image_of(g);
    for (std::size_t b = 0; b < g.size(); ++b) s.ghosts += g.driver(b).particle_set().ghost_count();
    if (fields) {
        s.u = turbolbm_m09b::floats_of(g.read_field("u"));
        s.force_spread = turbolbm_m09b::floats_of(g.read_field("force_spread"));
        s.f = g.raw_owned("f");
    }
    return s;
}

inline std::size_t float_bits_differing(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    std::size_t n = 0;
    for (std::size_t i = 0; i < a.size(); ++i) n += std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i]) ? 1u : 0u;
    return n;
}

inline std::size_t differing_bytes(const std::vector<std::byte>& a, const std::vector<std::byte>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    std::size_t n = 0;
    for (std::size_t i = 0; i < a.size(); ++i) n += a[i] != b[i] ? 1u : 0u;
    return n;
}

inline std::size_t differing_records(const std::vector<ParticleRecord>& a, const std::vector<ParticleRecord>& b) {
    std::size_t n = 0, i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i].id == b[j].id) {
            n += turbolbm::test::m46::same(a[i], b[j]) ? 0u : 1u;
            ++i;
            ++j;
        } else {
            ++n;
            (a[i].id < b[j].id ? i : j)++;
        }
    }
    return n + (a.size() - i) + (b.size() - j);
}

inline double max_position_error(const std::vector<ParticleRecord>& a, const std::vector<ParticleRecord>& b, const std::array<double, 3>& period = {0.0, 0.0, 0.0}) {
    double m = -1.0;
    std::size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i].id == b[j].id) {
            for (int k = 0; k < 3; ++k) {
                double d = std::fabs((a[i].index[k] + static_cast<double>(a[i].offset[k])) - (b[j].index[k] + static_cast<double>(b[j].offset[k])));
                if (period[k] > 0.0) d = std::min(d, period[k] - d);
                m = std::max(m, d);
            }
            ++i;
            ++j;
        } else {
            (a[i].id < b[j].id ? i : j)++;
        }
    }
    return m;
}

inline bool same_state(const ParticleState& a, const ParticleState& b) { return a.next_id == b.next_id && a.lost_count == b.lost_count && a.lost_force == b.lost_force; }

struct Diff {
    std::size_t records = 0, state = 0, u = 0, force_spread = 0, f = 0;
    std::size_t total() const { return records + state + u + force_spread + f; }
};
inline Diff diff(const Snapshot& a, const Snapshot& b) {
    Diff d;
    d.records = differing_records(a.image.owned, b.image.owned);
    d.state = same_state(a.image.state, b.image.state) ? 0u : 1u;
    d.u = float_bits_differing(a.u, b.u);
    d.force_spread = float_bits_differing(a.force_spread, b.force_spread);
    d.f = differing_bytes(a.f, b.f);
    return d;
}
inline std::string describe(const Diff& d) {
    return "records " + std::to_string(d.records) + ", state " + std::to_string(d.state) + ", u " + std::to_string(d.u) + ", force_spread " + std::to_string(d.force_spread) + ", populations " + std::to_string(d.f);
}

inline std::size_t differing_slot_blocks(const std::vector<std::vector<ParticleRecord>>& a, const std::vector<std::vector<ParticleRecord>>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    std::size_t n = 0;
    for (std::size_t k = 0; k < a.size(); ++k) {
        bool eq = a[k].size() == b[k].size();
        for (std::size_t i = 0; eq && i < a[k].size(); ++i) eq = turbolbm::test::m46::same(a[k][i], b[k][i]);
        n += eq ? 0u : 1u;
    }
    return n;
}

struct CrossTracker {
    std::vector<int> owner;
    std::vector<std::uint32_t> per_id;
    std::uint64_t crossings = 0;
    bool primed = false;
    void update(sm::BlockGroup& g) {
        for (std::size_t b = 0; b < g.size(); ++b)
            for (const ParticleRecord& r : g.driver(b).particle_set().read_owned()) {
                if (r.id >= owner.size()) owner.resize(r.id + 1, -1), per_id.resize(r.id + 1, 0u);
                if (primed && owner[r.id] >= 0 && owner[r.id] != static_cast<int>(b)) ++crossings, ++per_id[r.id];
                owner[r.id] = static_cast<int>(b);
            }
        primed = true;
    }
    std::uint32_t max_per_particle() const { return per_id.empty() ? 0u : *std::max_element(per_id.begin(), per_id.end()); }
};

inline std::filesystem::path fresh_dir(const std::string& name) {
    const std::filesystem::path d = turbolbm::test::m47::out_dir("m4_9") / "ckpt" / name;
    std::error_code ec;
    std::filesystem::remove_all(d, ec);
    std::filesystem::create_directories(d);
    return d;
}

inline ck::Loaded checkpoint_files(sm::BlockGroup& g, const Case& c, const std::string& tag) {
    const std::vector<sm::RawState> states = g.raw_states();
    REQUIRE(states.size() == g.size());
    for (const sm::RawState& st : states) REQUIRE(st.particles.has_value());
    ck::Meta meta;
    meta.code_version = "turbolbm-test 0.0.1";
    meta.step = g.step();
    meta.config = model_of(c);
    meta.shape = c.box;
    for (const dm::Block& b : g.partition().blocks()) {
        ck::BlockPlace p;
        p.index = b.index;
        p.owned = b.owned;
        p.offset = b.origin;
        p.split = b.split;
        p.halo = (b.split[0] || b.split[1] || b.split[2]) ? b.halo : 0;
        meta.partition.push_back(p);
    }
    meta.celltype_table = ck::celltype_to_toml(g.model(0).registry.celltypes);
    const std::filesystem::path dir = ck::write(fresh_dir(tag), meta, states, g.model(0).registry.fields, 1);
    return ck::read(dir);
}

template <class Image>
inline bool allow_unsorted_owned(Image& img) {
    if constexpr (requires { img.allow_unsorted_owned = true; }) {
        img.allow_unsorted_owned = true;
        return true;
    } else {
        return false;
    }
}

inline void restore_from(sm::BlockGroup& dst, const ck::Loaded& loaded, bool stored_order = false) {
    std::vector<const md::FieldRegistry*> regs;
    for (std::size_t b = 0; b < dst.size(); ++b) regs.push_back(&dst.model(b).registry.fields);
    const std::span<const md::FieldRegistry* const> sp(regs.data(), regs.size());
    std::vector<sm::RawState> states = stored_order ? ck::repartition(loaded, dst.partition(), sp, &registry(), ck::RepartitionFault::particles_stored_order) : ck::repartition(loaded, dst.partition(), sp, &registry());
    REQUIRE(states.size() == dst.size());
    if (stored_order)
        for (sm::RawState& st : states)
            if (st.particles) (void)allow_unsorted_owned(*st.particles);
    dst.restore(states);
    REQUIRE(dst.step() == loaded.meta.step);
}

struct Stop {
    bool thrown = false;
    turbolbm::ErrorKind kind = turbolbm::ErrorKind::Internal;
    std::string text;
};
template <class F>
Stop catch_stop(F&& f) {
    Stop s;
    try {
        f();
    } catch (const turbolbm::Error& e) {
        s.thrown = true;
        s.kind = e.kind();
        s.text = e.what();
    }
    return s;
}

inline Cuts cuts_one() { return {}; }
inline Cuts cuts_two_x() { return Cuts{std::vector<std::uint32_t>{16}, {}, {}}; }
inline Cuts cuts_eight() { return Cuts{std::vector<std::uint32_t>{16}, std::vector<std::uint32_t>{16}, std::vector<std::uint32_t>{17}}; }

}
