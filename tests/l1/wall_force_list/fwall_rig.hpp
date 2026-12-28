#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "observe/series_rig.hpp"

namespace turbolbm_fwall {

namespace m13 = turbolbm_m13b;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
namespace be = turbolbm::backend;
using turbolbm_m19b::ForceResults;
using turbolbm_m19b::ForceSide;
using turbolbm_m19b::Geometry;

inline sm::DriverOptions pass_options(sm::ForcePass p) {
    sm::DriverOptions o;
    o.force_pass = p;
    return o;
}

inline md::ModelConfig with_fwall(md::ModelConfig cfg) {
    cfg.modules.push_back("observe.force_wall");
    return cfg;
}

inline std::filesystem::path out_dir() {
    const std::filesystem::path p = std::filesystem::path("test-output") / "perf_fwall";
    std::filesystem::create_directories(p);
    return p;
}

class Csv {
public:
    explicit Csv(const std::string& name) : path_(out_dir() / (name + ".csv")), os_(path_) {
        os_ << "sample,body,step,links_new,links_old,component,new,old,rel_diff,bit_identical\n";
        os_ << std::setprecision(17);
    }
    void row(std::size_t sample, std::size_t body, const sm::ForceResult& a, const sm::ForceResult& b) {
        const std::array<const std::array<double, 3>*, 4> va = {&a.force_rel, &a.torque_rel, &a.force, &a.torque};
        const std::array<const std::array<double, 3>*, 4> vb = {&b.force_rel, &b.torque_rel, &b.force, &b.torque};
        const char* names[4] = {"F_rel", "T_rel", "F_w", "T_w"};
        for (std::size_t v = 0; v < 4; ++v) {
            double mx = 0.0;
            for (std::size_t c = 0; c < 3; ++c) mx = std::max(mx, std::fabs((*vb[v])[c]));
            const double eps = std::max(1e-3 * mx, 1e-12);
            for (std::size_t c = 0; c < 3; ++c) {
                const double x = (*va[v])[c], y = (*vb[v])[c];
                const double rel = std::fabs(x - y) / std::max(std::fabs(y), eps);
                max_rel_ = std::max(max_rel_, rel);
                const bool bits = std::memcmp(&x, &y, sizeof(double)) == 0;
                os_ << sample << ',' << body << ',' << a.step << ',' << a.links << ',' << b.links << ',' << names[v] << "_" << "xyz"[c] << ',' << x << ',' << y << ',' << rel << ',' << (bits ? 1 : 0) << '\n';
            }
        }
    }
    double max_rel() const { return max_rel_; }
    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
    std::ofstream os_;
    double max_rel_ = 0.0;
};

inline double max_load(const ForceResults& r) {
    double m = 0.0;
    for (const sm::ForceResult& x : r)
        for (std::size_t c = 0; c < 3; ++c) m = std::max({m, std::fabs(x.force[c]), std::fabs(x.force_rel[c])});
    return m;
}
inline std::uint64_t links_of(const ForceResults& r) {
    std::uint64_t n = 0;
    for (const sm::ForceResult& x : r) n += x.links;
    return n;
}

inline bool same_state(const sm::RawState& a, const sm::RawState& b, std::string* first = nullptr) {
    if (a.step != b.step || a.parity != b.parity || a.valid != b.valid || a.fields.size() != b.fields.size()) {
        if (first) *first = "step, parity, valid or field count";
        return false;
    }
    for (std::size_t i = 0; i < a.fields.size(); ++i)
        if (a.fields[i].first != b.fields[i].first || a.fields[i].second != b.fields[i].second) {
            if (first) *first = a.fields[i].first;
            return false;
        }
    if (a.user_lists.size() != b.user_lists.size()) {
        if (first) *first = "user lists";
        return false;
    }
    return true;
}

struct AB {
    ForceSide fw, full;
    explicit AB(const md::ModelConfig& cfg) : fw(cfg, pass_options(sm::ForcePass::automatic)), full(cfg, pass_options(sm::ForcePass::full)) {}
    void load(const Geometry& g, bool ids) {
        fw.load(g, ids);
        full.load(g, ids);
    }
    void setup() {
        fw.drv->setup();
        full.drv->setup();
    }
    void run(std::uint64_t n) {
        fw.drv->run(n, "lean");
        full.drv->run(n, "lean");
        REQUIRE(fw.drv->step() == full.drv->step());
    }
    void require_kinds() {
        REQUIRE(fw.drv->force_pass_kind("f") == "fwall");
        REQUIRE(full.drv->force_pass_kind("f") == "full");
    }
    std::pair<ForceResults, ForceResults> forces(const std::vector<sm::ForceBody>& bodies) { return {fw.drv->forces("f", bodies), full.drv->forces("f", bodies)}; }
    bool same_states() {
        const sm::RawState a = fw.drv->raw_state(), b = full.drv->raw_state();
        std::string first;
        const bool ok = same_state(a, b, &first);
        if (!ok) MESSAGE("raw_state differs first at: " << first);
        return ok;
    }
};

inline bool compare(const ForceResults& a, const ForceResults& b, std::size_t K, Csv& csv, std::size_t sample0 = 0) {
    REQUIRE(a.size() == b.size());
    bool all = true;
    for (std::size_t i = 0; i < a.size(); ++i) {
        csv.row(sample0 + (K ? i / K : 0), K ? i % K : i, a[i], b[i]);
        const bool same = turbolbm_m19b::ser_same(a[i], b[i]) && a[i].point == b[i].point;
        if (!same) {
            all = false;
            MESSAGE("result " << i << " differs: links " << a[i].links << " vs " << b[i].links << ", step " << a[i].step << " vs " << b[i].step);
        }
    }
    return all;
}

inline sm::ForceBody by_id(std::uint32_t id, std::optional<std::array<double, 3>> R = std::nullopt) { return turbolbm_m19b::ser_id(id, R); }
inline sm::ForceBody by_user(std::uint32_t user, std::array<double, 3> R) { return turbolbm_m19b::ser_user(user, R); }

inline void add_ids_34(Geometry& g) {
    const std::uint32_t half = g.hs.lat.box[0] / 2;
    for (std::size_t n = 0; n < g.cells(); ++n)
        if (g.user[n] == 1u && g.body[n] == 0u && g.hs.kind[n] == m13::Kind::wall) g.body[n] = g.coord(n)[0] < half ? 3u : 4u;
}

inline void plant(ForceSide& side, const Geometry& g, md::WallMode mode, float bad) {
    REQUIRE(side.drv->step() == 1);
    const std::vector<std::byte> raw = side.drv->read_field("f");
    std::size_t cell = 0;
    int dir = 0;
    for (std::size_t n = 0; n < g.cells() && dir == 0; ++n) {
        if (g.hs.kind[n] != m13::Kind::fluid) continue;
        for (int i = 1; i < g.hs.L->q; ++i) {
            const std::uint64_t nb = md::neighbour_index(g.hs.block, *g.hs.L, n, i);
            if (g.body[nb] == 1u && g.hs.wall_link(n, i)) {
                cell = n;
                dir = i;
                break;
            }
        }
    }
    REQUIRE(dir != 0);
    const std::uint64_t at = md::outgoing_address(g.hs.block, *g.hs.L, mode, cell, dir, 1u, true);
    REQUIRE(raw.size() == static_cast<std::size_t>(g.hs.L->q) * g.cells() * sizeof(float));
    std::vector<std::byte> corrupt = raw;
    std::memcpy(&corrupt[static_cast<std::size_t>(at) * sizeof(float)], &bad, sizeof(float));
    side.drv->write_field("f", corrupt);
}

}
