#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <limits>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "base/error.hpp"
#include "l1_device.hpp"
#include "modules_core/modules_root.hpp"
#include "model/assembler/cell_rows.hpp"
#include "model/model.hpp"
#include "turbolbm/turbolbm.hpp"
#include "sim/api/engine.hpp"
#include "sim/api/impl.hpp"
#include "sim/core/driver.hpp"
#include "sim/core/fields.hpp"
#include "sim/scheduler/graph.hpp"

namespace turbolbm_order {

namespace ol = turbolbm;
namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
using U3 = std::array<std::uint32_t, 3>;

struct Case {
    std::string name;
    ol::Options opt;
    std::function<void(ol::Simulation&)> setup;
};

inline ol::Options options(const std::string& lattice, const std::string& collision, const std::string& storage = "f32", U3 shape = {0, 0, 0}) {
    be::test_cache_root();
    ol::Options o;
    o.lattice = lattice;
    o.shape = shape[0] != 0 ? shape : lattice == "D2Q9" ? U3{48, 32, 1} : U3{24, 16, 8};
    o.collision.kind = collision;
    o.collision.viscosity = 0.02;
    o.storage = storage;
    o.devices = turbolbm_test::no_cpu() ? "gpu" : "cpu";
    return o;
}

inline void waves(ol::Simulation& sim) {
    sim.init("rho", "1 + 0.01*sin(0.4*x + 0.7*y + 0.9*z)");
    sim.init("u", "0.05*sin(0.3*y + 0.8*z) + 0.02, 0.04*cos(0.5*x + 0.4*z), 0.03*sin(0.6*x + 0.3*y)");
}
inline void waves2(ol::Simulation& sim) {
    sim.init("rho", "1 + 0.01*sin(0.4*x + 0.7*y)");
    sim.init("u", "0.05*sin(0.3*y) + 0.02, 0.04*cos(0.5*x)");
}

// The setup of a finished simulation: its model and what is loaded into the driver before the first step, with the cells in the plain order.
struct Setup {
    md::ModelConfig cfg;
    sm::DriverOptions opt;
    std::vector<sm::HostArray> fields;
    struct List {
        std::string field;
        std::vector<std::uint64_t> cells;
        std::vector<std::byte> payload;
    };
    std::vector<List> lists;
};
inline Setup setup_of(const Case& c) {
    ol::Simulation sim(c.opt);
    c.setup(sim);
    sim.finalize();
    auto& impl = ol::SimulationTestAccess::impl(sim);
    sm::api::Engine& e = *impl.engine;
    Setup s{e.config(), impl.driver_options(), {}, {}};
    for (const md::FieldSpec& f : e.registry().fields()) {
        if (f.name == "celltype" || f.name == "rho" || f.name == "u" || f.name == "T") s.fields.push_back(e.host(f.name));
        if (f.kind == md::FieldKind::sparse && f.entries && f.entries->user) s.lists.push_back({f.name, e.user_list_cells(f.name), e.sparse_payload(f.name)});
    }
    return s;
}

struct Run {
    std::unique_ptr<sm::BuiltModel> built;
    std::unique_ptr<sm::Driver> drv;

    const md::BlockGeometry& block() const { return built->registry.fields.block(); }
    std::uint64_t cells() const { return block().cells_padded(); }
    bool plain = false;   // the block is in the plain order now
    // The place of a cell in the memory: in the order of the block, and now.
    std::uint64_t stored(std::uint64_t cell) const {
        const U3& n = block().owned;
        return block().owned_index(static_cast<std::uint32_t>(cell % n[0]), static_cast<std::uint32_t>(cell / n[0] % n[1]), static_cast<std::uint32_t>(cell / (std::uint64_t{n[0]} * n[1])));
    }
    std::uint64_t place(std::uint64_t cell) const { return plain ? cell : stored(cell); }
};

inline Run start(const Setup& s, U3 brick, std::uint32_t rows) {
    be::Device& dev = be::test_device();
    static const md::ModuleRegistry reg = [] {
        md::ModuleRegistry r;
        r.load_tree(turbolbm_m08::modules_root());
        return r;
    }();
    md::ModelConfig cfg = s.cfg;
    cfg.block.brick = brick;
    cfg.block.rows = rows;
    Run r;
    r.built = std::make_unique<sm::BuiltModel>(sm::build_model(dev, reg, std::move(cfg)));
    sm::Schedule sched = sm::make_schedule(sm::program_graph(reg, r.built->config), sm::ScheduleOptions{});
    sm::bind_kernels(sched, r.built->source);
    r.drv = std::make_unique<sm::Driver>(dev, *r.built, std::move(sched), s.opt);
    const std::uint64_t N = r.cells();
    for (const sm::HostArray& f : s.fields) {
        const std::size_t w = md::elem_bytes(f.elem);
        std::vector<std::byte> v(f.bytes.size());
        REQUIRE(v.size() == f.components * N * w);
        for (std::uint32_t c = 0; c < f.components; ++c)
            for (std::uint64_t n = 0; n < N; ++n) std::memcpy(&v[(c * N + r.place(n)) * w], &f.bytes[(c * N + n) * w], w);
        r.drv->write_field(f.field, v);
    }
    for (const Setup::List& l : s.lists) {
        if (l.cells.empty()) continue;
        std::vector<std::pair<std::uint64_t, std::size_t>> at;
        for (std::size_t e = 0; e < l.cells.size(); ++e) at.emplace_back(r.place(l.cells[e]), e);
        std::sort(at.begin(), at.end());
        std::vector<std::uint64_t> cells;
        std::vector<std::byte> payload(l.payload.size());
        const md::FieldSpec& f = *r.built->registry.fields.find(l.field);
        const std::size_t w = md::elem_bytes(f.elem);
        REQUIRE(payload.size() == at.size() * f.components * w);
        for (std::size_t e = 0; e < at.size(); ++e) {
            cells.push_back(at[e].first);
            for (std::size_t c = 0; c < f.components; ++c) std::memcpy(&payload[(c * at.size() + e) * w], &l.payload[(c * at.size() + at[e].second) * w], w);
        }
        r.drv->set_sparse_list(l.field, std::move(cells), std::move(payload));
    }
    r.drv->setup();
    return r;
}

struct Difference {
    std::size_t fields = 0, elements = 0, differ = 0;
    std::string first;
};
// Every stored field of two runs, bit by bit and cell by cell; the entries of a list by the cell that they belong to.
inline Difference difference(Run& a, Run& b) {
    Difference d;
    const sm::RawState x = a.drv->raw_state(), y = b.drv->raw_state();
    REQUIRE(x.step == y.step);
    REQUIRE(x.parity == y.parity);
    REQUIRE(x.fields.size() == y.fields.size());
    const std::uint64_t N = a.cells();
    REQUIRE(N == b.cells());
    for (std::size_t i = 0; i < x.fields.size(); ++i) {
        const auto& [name, p] = x.fields[i];
        const auto& q = y.fields[i].second;
        REQUIRE(y.fields[i].first == name);
        REQUIRE(p.size() == q.size());
        const md::FieldSpec& f = *a.built->registry.fields.find(name);
        const std::size_t w = md::elem_bytes(f.elem);
        std::vector<std::pair<std::uint64_t, std::uint64_t>> places;
        std::uint64_t n = N;
        if (f.kind == md::FieldKind::sparse) {
            const auto entries = [&](Run& r) {
                std::map<std::uint64_t, std::uint64_t> m;
                for (const std::uint64_t cell : r.drv->sparse_cells(name)) m.emplace(cell, m.size());
                return m;
            };
            const std::map<std::uint64_t, std::uint64_t> of_a = entries(a), of_b = entries(b);
            n = of_a.size();
            for (std::uint64_t c = 0; c < N; ++c) {
                const auto pa = of_a.find(a.stored(c)), pb = of_b.find(b.stored(c));
                REQUIRE((pa == of_a.end()) == (pb == of_b.end()));
                if (pa != of_a.end()) places.emplace_back(pa->second, pb->second);
            }
            REQUIRE(places.size() == n);
        } else {
            for (std::uint64_t c = 0; c < N; ++c) places.emplace_back(a.place(c), b.place(c));
        }
        if (n == 0) continue;
        ++d.fields;
        const std::size_t parts = p.size() / (n * w);
        REQUIRE(parts * n * w == p.size());
        for (std::size_t c = 0; c < parts; ++c)
            for (std::size_t e = 0; e < places.size(); ++e) {
                ++d.elements;
                if (std::memcmp(&p[(c * n + places[e].first) * w], &q[(c * n + places[e].second) * w], w) == 0) continue;
                if (d.differ++ == 0) d.first = name + ", part " + std::to_string(c) + ", element " + std::to_string(e);
            }
    }
    return d;
}
inline void same(Run& a, Run& b, const std::string& where) {
    const Difference d = difference(a, b);
    CHECK(d.fields > 2u);
    CHECK_MESSAGE(d.differ == 0u, where, ": ", d.differ, " of ", d.elements, " elements differ, the first in ", d.first);
}

inline ol::FaceCondition face(const char* kind, std::array<double, 3> velocity = {0, 0, 0}, double density = 1.0) {
    ol::FaceCondition c;
    c.kind = kind;
    c.velocity = velocity;
    c.density = density;
    return c;
}
inline ol::ShapeSpec sphere(std::vector<double> center, double radius, bool interpolated = false) {
    ol::ShapeSpec s;
    s.type = "sphere";
    s.args = {{"center", std::move(center)}, {"radius", {radius}}};
    s.interpolated = interpolated;
    return s;
}

}
