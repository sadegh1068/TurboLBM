#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "model/assembler/access.hpp"
#include "model/assembler/assembler.hpp"
#include "model/assembler/front_end.hpp"
#include "model/lattice/lattice.hpp"
#include "model/program/program.hpp"
#include "sim/core/schedule.hpp"
#include "sim/scheduler/graph.hpp"

using namespace turbolbm::model;
namespace sm = turbolbm::sim;

namespace {

ModelConfig config(std::array<std::uint32_t, 3> owned, std::array<bool, 3> split, std::uint32_t halo) {
    ModelConfig c;
    c.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "thermal.d3q7", "output.fields"};
    c.storage["f"] = Elem::f32;
    c.storage["g"] = Elem::f32;
    c.wall = WallMode::one_step;
    c.flavours = {Flavour::lean, Flavour::writing};
    c.block = BlockGeometry{owned, split, halo};
    c.derived_outputs = {"rho", "u", "T"};
    c.f16s = F16sVariant::software;
    c.params["omega"] = ParamValue{{1.5}, false};
    c.params["body_force"] = ParamValue{{1e-5, 0.0, 0.0}, false};
    c.params["tau_T"] = ParamValue{{0.8}, false};
    c.params["beta"] = ParamValue{{0.01}, false};
    c.params["gravity"] = ParamValue{{0.0, 0.0, -1.0}, false};
    c.params["T0"] = ParamValue{{1.0}, false};
    c.params["T_ref"] = ParamValue{{1.0}, false};
    return c;
}

using Off = std::array<std::int32_t, 3>;

std::set<Off> non_zero(const Stencil& s) {
    std::set<Off> out;
    for (const Off& o : s.offsets)
        if (o[0] != 0 || o[1] != 0 || o[2] != 0) out.insert(o);
    return out;
}

std::set<Off> lattice_offsets(const char* name) {
    std::set<Off> out;
    const turbolbm::Lattice& L = turbolbm::lattice(name);
    for (int k = 1; k < L.q; ++k) out.insert(Off{L.c[static_cast<std::size_t>(k)][0], L.c[static_cast<std::size_t>(k)][1], L.c[static_cast<std::size_t>(k)][2]});
    return out;
}

const PassAccess* find_pass(const ProgramAccess& a, const std::string& name) {
    for (const PassAccess& p : a.passes)
        if (p.name == name) return &p;
    return nullptr;
}

std::ptrdiff_t index_of(const std::vector<sm::ScheduledPass>& v, const std::string& name) {
    for (std::size_t i = 0; i < v.size(); ++i)
        if (v[i].name == name) return static_cast<std::ptrdiff_t>(i);
    return -1;
}

bool exchanges(const sm::ScheduledPass& p, const std::string& field) {
    return p.role == sm::PassRole::exchange && std::any_of(p.exchange.begin(), p.exchange.end(), [&](const sm::ExchangePart& e) { return e.field == field; });
}

std::ptrdiff_t first_exchange(const std::vector<sm::ScheduledPass>& v, std::ptrdiff_t from, std::ptrdiff_t to, const std::string& field) {
    for (std::ptrdiff_t i = from; i < to; ++i)
        if (exchanges(v[static_cast<std::size_t>(i)], field)) return i;
    return -1;
}

}

TEST_CASE("the initial store of the scalar set is the pass init_g: declared reads of T and u on lattice(g), write of g") {
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const ModelConfig cfg = config({8, 6, 6}, {false, false, false}, 0);
    const std::unique_ptr<KernelFrontEnd> fe = make_front_end(cfg);
    const ProgramAccess access = program_access(reg, cfg, production_hooks(*fe));

    const PassAccess* init_g = find_pass(access, "init_g");
    REQUIRE(init_g != nullptr);
    std::set<std::string> reads, writes;
    for (const FieldUse& u : init_g->uses) {
        if (u.field == "celltype") continue;
        (u.write ? writes : reads).insert(u.field);
        if (!u.write) {
            CHECK(u.where.neighbours);
            CHECK(non_zero(u.where) == lattice_offsets("d3q7"));
        }
    }
    CHECK(reads == std::set<std::string>{"T", "u"});
    CHECK(writes == std::set<std::string>{"g"});

    const PassAccess* prepare = find_pass(access, "prepare");
    REQUIRE(prepare != nullptr);
    for (const FieldUse& u : prepare->uses)
        if (u.field == "T") CHECK_FALSE(u.where.neighbours);
    CHECK(find_pass(access, "init") != nullptr);
}

TEST_CASE("the setup sequence of the program graph: init_g before prepare before init") {
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const ModelConfig cfg = config({8, 6, 6}, {false, false, false}, 0);
    const std::unique_ptr<KernelFrontEnd> fe = make_front_end(cfg);
    const ProgramAccess access = program_access(reg, cfg, production_hooks(*fe));
    const sm::Schedule s = sm::make_schedule(sm::program_graph(reg, cfg, access));
    const std::ptrdiff_t ig = index_of(s.setup, "init_g"), pr = index_of(s.setup, "prepare"), in = index_of(s.setup, "init");
    REQUIRE(ig >= 0);
    REQUIRE(pr >= 0);
    REQUIRE(in >= 0);
    CHECK(ig < pr);
    CHECK(pr < in);
}

TEST_CASE("on a split block the exchange of T and u precedes the thermal store, and u is exchanged between the preparation and the hydrodynamic store") {
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const ModelConfig whole = config({8, 6, 6}, {false, false, false}, 0);
    const std::unique_ptr<KernelFrontEnd> fe = make_front_end(whole);
    const ProgramAccess access = program_access(reg, whole, production_hooks(*fe));
    const ModelConfig split = config({4, 6, 6}, {true, false, false}, 1);
    const sm::Schedule s = sm::make_schedule(sm::program_graph(reg, split, access));
    const std::ptrdiff_t ig = index_of(s.setup, "init_g"), pr = index_of(s.setup, "prepare"), in = index_of(s.setup, "init");
    REQUIRE(ig >= 0);
    REQUIRE(pr >= 0);
    REQUIRE(in >= 0);
    CHECK(ig < pr);
    CHECK(pr < in);
    CHECK(first_exchange(s.setup, 0, ig, "T") >= 0);
    CHECK(first_exchange(s.setup, 0, ig, "u") >= 0);
    CHECK(first_exchange(s.setup, pr, in, "u") >= 0);
}

namespace {

ModelConfig config_2d(std::array<std::uint32_t, 3> owned, std::array<bool, 3> split, std::uint32_t halo) {
    ModelConfig c = config(owned, split, halo);
    c.modules = {"lattice.d2q9", "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "thermal.d2q5", "output.fields"};
    c.params["gravity"] = ParamValue{{0.0, -1.0, 0.0}, false};
    return c;
}

std::string setup_list(const std::vector<sm::ScheduledPass>& v) {
    std::string s;
    for (std::size_t i = 0; i < v.size(); ++i) {
        s += "  " + std::to_string(i) + ": ";
        if (v[i].role == sm::PassRole::exchange) {
            s += "exchange";
            for (const sm::ExchangePart& e : v[i].exchange) s += std::string(" ") + e.field + (e.part.empty() ? "" : ":" + e.part) + "(" + (e.mode == HaloMode::ddf ? "ddf" : (e.mode == HaloMode::sum ? "sum" : "read")) + ")";
        } else {
            s += "pass " + v[i].name;
        }
        s += "\n";
    }
    return s;
}

bool ddf_exchange_of(const sm::ScheduledPass& p, const std::string& field) {
    return p.role == sm::PassRole::exchange && std::any_of(p.exchange.begin(), p.exchange.end(), [&](const sm::ExchangePart& e) { return e.field == field && e.mode == HaloMode::ddf; });
}

}

TEST_CASE("on a split block a ddf exchange of g follows init_g in the setup sequence (thermal.d3q7 and thermal.d2q5)") {
    for (const bool d3 : {true, false}) {
        INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5"));
        ModuleRegistry reg;
        reg.load_tree(turbolbm_m08::modules_root());
        const ModelConfig whole = d3 ? config({8, 6, 6}, {false, false, false}, 0) : config_2d({8, 6, 1}, {false, false, false}, 0);
        const ModelConfig split = d3 ? config({4, 6, 6}, {true, false, false}, 1) : config_2d({4, 6, 1}, {true, false, false}, 1);
        const std::unique_ptr<KernelFrontEnd> fe = make_front_end(whole);
        const ProgramAccess access = program_access(reg, whole, production_hooks(*fe));
        const sm::Schedule s = sm::make_schedule(sm::program_graph(reg, split, access));
        MESSAGE("setup list of the split " << (d3 ? "D3Q7" : "D2Q5") << " model:\n" << setup_list(s.setup));
        const std::ptrdiff_t ig = index_of(s.setup, "init_g");
        REQUIRE(ig >= 0);
        std::ptrdiff_t at = -1;
        for (std::size_t i = static_cast<std::size_t>(ig) + 1; i < s.setup.size() && at < 0; ++i)
            if (ddf_exchange_of(s.setup[i], "g")) at = static_cast<std::ptrdiff_t>(i);
        CHECK(at > ig);
    }
}
