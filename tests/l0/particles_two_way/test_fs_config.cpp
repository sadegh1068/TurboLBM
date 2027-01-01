#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <string>
#include <vector>

#include "../assembler/m17b_support.hpp"
#include "../sim_scheduler/fixture_m12a.hpp"
#include "model/assembler/access.hpp"
#include "model/program/program.hpp"
#include "model/registry/registry.hpp"
#include "sim/core/schedule.hpp"
#include "sim/scheduler/graph.hpp"

using namespace turbolbm_m17b;
namespace sm = turbolbm::sim;

namespace {

md::ModelConfig fast_config(int kernel, std::uint32_t halo = 0, double spreading = 1.0) {
    md::ModelConfig c = config(kD3Q19, "streaming.inplace", md::WallMode::one_step, {"force.static", "particles", "particles.two_way"}, {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only});
    c.params["capacity"] = md::ParamValue{{5000.0}, false};
    c.params["kernel"] = md::ParamValue{{static_cast<double>(kernel)}, false};
    c.params["spreading"] = md::ParamValue{{spreading}, false};
    if (halo > 0) c.block = md::BlockGeometry{{8, 6, 4}, {true, false, false}, halo};
    return c;
}

std::string stage8_of(const md::ProgramSource& ps, const std::string& kernel) {
    const std::string k = kernel_text(ps, kernel);
    const std::size_t a = k.find("/* 8 observe */");
    if (a == std::string::npos) return {};
    const std::size_t b = k.find("/* 9 relaxation */", a);
    return k.substr(a, b == std::string::npos ? std::string::npos : b - a);
}

std::string refusal_of(const md::ModuleRegistry& reg, const md::ModelConfig& cfg, turbolbm::ErrorKind* kind) {
    try {
        (void)md::assemble(reg, cfg);
    } catch (const turbolbm::Error& e) {
        *kind = e.kind();
        return e.what();
    }
    return {};
}

}

TEST_CASE("the fast mode (spreading = 1) assembles for every kernel, on one block and on a split block; the program has spread_scatter and no spread_gather, the deterministic mode the reverse") {
    const md::ModuleRegistry reg = registry_with();
    for (int kernel = 0; kernel < 4; ++kernel) {
        for (const std::uint32_t halo : {0u, 2u}) {
            INFO("kernel " << kernel << " halo " << halo);
            md::ProgramSource fast;
            REQUIRE_NOTHROW(fast = md::assemble(reg, fast_config(kernel, halo)));
            CHECK_FALSE(kernel_text(fast, "spread_scatter").empty());
            CHECK(kernel_text(fast, "spread_gather").empty());
            CHECK(has(kernel_text(fast, "spread_scatter"), "ss_add("));
            CHECK(has(fast.text, "atomic_cmpxchg"));
            const md::ProgramSource det = md::assemble(reg, fast_config(kernel, halo, 0.0));
            CHECK(kernel_text(det, "spread_scatter").empty());
            CHECK_FALSE(kernel_text(det, "spread_gather").empty());
        }
    }
}

TEST_CASE("the zeroing of force_spread is a stage-8 fragment of the flavours lean and writing in fast mode only; moments-only never zeroes; stage 5 still reads force_spread") {
    const md::ModuleRegistry reg = registry_with();
    const md::ProgramSource fast = md::assemble(reg, fast_config(1));
    const md::ProgramSource det = md::assemble(reg, fast_config(1, 0, 0.0));
    const std::string tag = "/* particles.two_way: zero_spread.clh */";
    for (const char* k : {"fused_main_lean", "fused_main_writing"}) {
        INFO(k);
        CHECK(has(stage8_of(fast, k), tag));
        CHECK_FALSE(has(kernel_text(det, k), tag));
        CHECK(has(kernel_text(fast, k), "/* particles.two_way: spread_force.clh */"));
    }
    CHECK_FALSE(has(kernel_text(fast, "fused_main_moments"), tag));
    CHECK(has(kernel_text(fast, "fused_main_moments"), "/* particles.two_way: spread_force.clh */"));
}

TEST_CASE("in fast mode force_spread has the halo mode sum, width 1 (phi2) or 2 (phi3, phi4, phi4'), shape full; in deterministic mode halo none") {
    const md::ModuleRegistry reg = registry_with();
    for (int kernel = 0; kernel < 4; ++kernel) {
        INFO("kernel " << kernel);
        for (const double mode : {0.0, 1.0}) {
            const md::ModelConfig cfg = fast_config(kernel, 2, mode);
            const md::ModelRegistry mr = md::build_registry(md::resolve(reg, cfg), cfg);
            const md::FieldSpec* f = mr.fields.find("force_spread");
            REQUIRE(f != nullptr);
            if (mode == 0.0) {
                CHECK(f->halo == md::HaloMode::none);
            } else {
                CHECK(f->halo == md::HaloMode::sum);
                CHECK(f->halo_width == (kernel == 0 ? 1u : 2u));
                CHECK(f->halo_shape == md::HaloShape::full);
            }
        }
    }
}

TEST_CASE("fast mode on a split block orders fused, E1, particle_step, E2 (migration), spread_scatter, E3 (force_spread sum): three exchange points; deterministic keeps two") {
    const md::ModuleRegistry reg = registry_with();
    for (const int kernel : {0, 1}) {
        INFO("kernel " << kernel);
        for (const double mode : {1.0, 0.0}) {
            const md::ModelConfig cfg = fast_config(kernel, 2, mode);
            const sm::ProgramGraph graph = sm::program_graph(reg, cfg, md::program_access(reg, cfg));
            const sm::Schedule s = sm::make_schedule(graph);
            const sm::StepClass& w = s.step_class("writing");
            std::vector<std::string> seq;
            std::size_t exchanges = 0, sums = 0;
            for (const sm::ScheduledPass& q : w.passes) {
                if (q.role == sm::PassRole::exchange) {
                    ++exchanges;
                    bool sum = false;
                    for (const sm::ExchangePart& p : q.exchange) sum = sum || (p.field == "force_spread" && p.mode == md::HaloMode::sum);
                    sums += sum ? 1 : 0;
                    seq.push_back(q.name == sm::kParticleExchange ? "E2" : (sum ? "E3" : "E1"));
                } else {
                    seq.push_back(q.role == sm::PassRole::fused ? "fused" : q.name);
                }
            }
            std::string text;
            for (const std::string& x : seq) text += x + " ";
            INFO(text);
            if (mode == 1.0) {
                CHECK(exchanges == 3);
                CHECK(sums == 1);
                CHECK(text == "fused E1 particle_step E2 particle_lost spread_scatter E3 ");
            } else {
                CHECK(exchanges == 2);
                CHECK(sums == 0);
                CHECK(text == "fused E1 particle_step E2 particle_lost spread_gather ");
            }
        }
    }
}

TEST_CASE("refusals: fast mode with body.moving or free_surface is still refused naming its requirement code; a spreading value outside {0, 1} is refused by the parameter range") {
    const md::ModuleRegistry reg = registry_with();
    {
        md::ModelConfig c = fast_config(0);
        c.modules.push_back("boundary.moving_wall");
        c.modules.push_back("body.moving");
        turbolbm::ErrorKind kind{};
        const std::string text = refusal_of(reg, c, &kind);
        INFO(text);
        CHECK(kind == turbolbm::ErrorKind::Configuration);
        CHECK(has(text, "EXT-46"));
    }
    {
        md::ModelConfig c = fast_config(0);
        c.modules.push_back("free_surface");
        turbolbm::ErrorKind kind{};
        const std::string text = refusal_of(reg, c, &kind);
        INFO(text);
        CHECK_FALSE(text.empty());
        CHECK(has(text, "EXT-46"));
    }
    {
        turbolbm::ErrorKind kind{};
        const std::string text = refusal_of(reg, fast_config(0, 0, 2.0), &kind);
        INFO(text);
        CHECK_FALSE(text.empty());
        CHECK(has(text, "spreading"));
    }
}
