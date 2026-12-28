#pragma once

#include <array>
#include <filesystem>
#include <memory>
#include <vector>

#include "thermal_blocks_rig.hpp"
#include "thermal_body_rig.hpp"

namespace turbolbm_m45 {

namespace dm = turbolbm::domain;
using turbolbm_m44::Cuts;
using turbolbm_m44::Diffs;
using turbolbm_m44::Ref;

struct MovingWorld {
    std::string name;
    Setup s;
    BodyDecl body;
    Slab slab;
    World w;
    bool eq = false;
};

inline MovingWorld moving_world(bool d3, const char* thermal_kind, std::uint32_t seed = 451, bool eq = false) {
    Setup s;
    s.d3 = d3;
    s.box = d3 ? U3{40, 20, 20} : U3{96, 48, 1};
    s.omega = 1.0 / 0.8;
    s.tau_T = 0.8;
    s.T0 = s.T_ref = 1.0;
    BodyDecl body;
    body.thermal_kind = thermal_kind;
    body.T_w = 1.5;
    body.U = {0.05, 0.0, 0.0};
    const Slab slab = d3 ? Slab{{40, 20, 20}, 8, {6, 14}, {6, 14}, 5.5, 0.05} : Slab{{96, 48, 1}, 16, {16, 32}, {0, 0}, 10.5, 0.05};
    World w = random_world(s, seed, 1.3f, 0.1f);
    std::mt19937 g(seed + 1);
    for (std::uint32_t z = 0; z < s.box[2]; ++z)
        for (std::uint32_t y = 0; y < s.box[1]; ++y)
            for (std::uint32_t x = 0; x < s.box[0]; ++x) {
                const double r = m24::unif(g);
                const bool away = d3 ? (y < 3 || y >= 17) : (y < 12 || y >= 36);
                if (!away || r >= 0.06) continue;
                const std::size_t n = turbolbm_m41::index_of(s, x, y, z);
                w.kind[n] = "wall";
                w.tkind[n] = "adiabatic";
                w.T[n] = 1.3f;
            }
    if (eq && !d3)
        for (std::uint32_t x = 8; x < 60; ++x) {
            const std::size_t n = turbolbm_m41::index_of(s, x, 15, 0);
            w.kind[n] = "equilibrium";
            w.tkind[n] = "fixed";
            w.T[n] = 1.9f;
            w.rho[n] = 1.0f;
            w.set_u(n, {0.02, 0.0, 0.0});
        }
    const std::string name = std::string(d3 ? "D3Q19 + D3Q7 40 x 20 x 20, " : "D2Q9 + D2Q5 96 x 48, ") + thermal_kind + " body" + (eq ? ", prescribed row y = 15" : "");
    return MovingWorld{name, s, body, slab, w, eq && !d3};
}

class Pair {
public:
    MovingWorld mw;
    Cuts cuts;
    md::ModelConfig cfg;
    std::unique_ptr<Ref> ref;
    std::unique_ptr<sm::BlockGroup> group;
    std::unique_ptr<Mover> mv;
    std::uint64_t t = 0;
    std::size_t moves = 0, covered = 0, uncovered = 0, cross_block_members = 0, cross_qt_members = 0, cross_eq_members = 0, thermal_changes = 0, covered_foreign = 0, covered_foreign_x = 0;

    Pair(const MovingWorld& m, const Cuts& c, sm::GeometryFault fault = sm::GeometryFault::none) : mw(m), cuts(c), cfg(config_of(m.s, m.body, m.eq)) {
        ref = std::make_unique<Ref>(be::test_device(), cfg, Hand::opts());
        sm::BlockGroupConfig bc;
        bc.model = cfg;
        bc.partition = turbolbm_m44::partition_of(mw.w, cuts);
        bc.driver.geometry_fault = fault;
        be::Device* dev = &be::test_device();
        group = std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(&dev, 1), turbolbm_m41::modules(), bc);
        mv = std::make_unique<Mover>(mw.w, ref->built.registry.celltypes, mw.body);
        World w0 = mw.w;
        mv->stamp(w0, mw.slab.mask(0.0));
        mv->load(ref->drv, w0);
        mv->load(*group, w0);
        ref->drv.setup();
        group->setup();
    }

    void count(const Conv& r) {
        ++moves;
        covered += r.cv.covered;
        uncovered += r.cv.unc.size();
        thermal_changes += r.cv.cells.size();
        const dm::Partition& part = group->partition();
        const auto owner_of = [&](std::uint64_t n) {
            const std::uint32_t nx = mw.s.box[0], ny = mw.s.box[1];
            return part.owner({static_cast<std::uint32_t>(n % nx), static_cast<std::uint32_t>((n / nx) % ny), static_cast<std::uint32_t>(n / (static_cast<std::uint64_t>(nx) * ny))});
        };
        std::vector<std::uint8_t> is_unc(r.cv.cells.size(), 0);
        for (const std::size_t j : r.cv.unc) is_unc[j] = 1;
        for (std::size_t j = 0; j < r.cv.cells.size(); ++j) {
            if (is_unc[j] != 0) continue;
            const std::uint32_t me = owner_of(r.cv.cells[j]);
            bool foreign = false, foreign_x = false;
            for (int k = 1; k < mv->tl->q; ++k) {
                const std::uint64_t m = bd::neighbour_of(mv->c, *mv->tl, r.cv.cells[j], k);
                if (owner_of(m) == me) continue;
                foreign = true;
                foreign_x = foreign_x || mv->tl->c[static_cast<std::size_t>(k)][0] != 0;
            }
            covered_foreign += foreign ? 1u : 0u;
            covered_foreign_x += foreign_x ? 1u : 0u;
        }
        for (std::size_t j = 0; j < r.cv.unc.size(); ++j) {
            const std::uint32_t me = owner_of(r.cv.cells[r.cv.unc[j]]);
            bool cross = false;
            for (const std::uint64_t m : r.qt[j]) {
                const bool other = owner_of(m) != me;
                cross = cross || other;
                cross_qt_members += other ? 1u : 0u;
                cross_eq_members += (other && mv->sclass[m] == 2) ? 1u : 0u;
            }
            for (const std::uint64_t m : r.cv.q[j]) cross = cross || owner_of(m) != me;
            cross_block_members += cross ? 1u : 0u;
        }
    }

    void advance(std::uint64_t n) {
        for (std::uint64_t i = 0; i < n; ++i) {
            ref->drv.run(1, "lean");
            group->run(1, "lean");
            ++t;
            const std::vector<std::uint8_t> next = mw.slab.mask(static_cast<double>(t));
            const Conv r = mv->convert(next);
            if (r.cv.cells.empty()) continue;
            count(r);
            group->move_body(kBody, r.cv.cells, r.cv.words);
            mv->move(ref->drv, next);
        }
        REQUIRE(ref->drv.step() == t);
        REQUIRE(group->step() == t);
    }

    Diffs diff() { return turbolbm_m44::views_diff(*ref, *group); }
    std::size_t celltype_diff() { return m24::count_diff(ref->drv.read_field("celltype"), group->read_field("celltype")); }
    std::size_t field_diff() {
        return m24::count_diff(ref->drv.read_field("rho"), group->read_field("rho")) + m24::count_diff(ref->drv.read_field("u"), group->read_field("u")) +
               m24::count_diff(ref->drv.read_field("T"), group->read_field("T"));
    }
    void writing_step() {
        ref->drv.run(1, "writing");
        group->run(1, "writing");
        ++t;
    }
};

}
