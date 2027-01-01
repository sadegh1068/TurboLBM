#include "m6_1a_iface.hpp"

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

#include "../assembler/m17b_support.hpp"
#include "../sim_scheduler/fixture_m12a.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"
#include "sim/core/schedule.hpp"
#include "sim/scheduler/graph.hpp"

namespace sm = turbolbm::sim;
using namespace turbolbm_m6_1a;
using turbolbm_m17b::config;
using turbolbm_m17b::kD3Q19;
using turbolbm_m17b::kThree;
using Seq = std::vector<std::string>;

namespace {

md::ModuleRegistry registry() {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    return reg;
}

void split_block(md::ModelConfig& cfg, const md::ModuleRegistry& reg) {
    md::ModelConfig probe = cfg;
    probe.block = md::BlockGeometry{{16, 12, 8}, {false, false, false}, 0};
    std::uint32_t h = 1;
    const md::ModelRegistry probed = md::build_registry(md::resolve(reg, probe), probe);
    for (const md::FieldSpec& f : probed.fields.fields())
        if (f.halo != md::HaloMode::none) h = std::max(h, f.halo_width);
    cfg.block = md::BlockGeometry{{8, 6, 4}, {true, true, true}, h};
}

md::ModelConfig six(md::WallMode wall, const md::ModuleRegistry& reg) {
    md::ModelConfig cfg = turbolbm_test_m12a::six_modules(wall);
    cfg.flavours = kThree;
    split_block(cfg, reg);
    return cfg;
}
md::ModelConfig free_surface(const md::ModuleRegistry& reg) {
    md::ModelConfig cfg = config(kD3Q19, "streaming.inplace", md::WallMode::one_step, {"free_surface"}, kThree);
    split_block(cfg, reg);
    return cfg;
}
md::ModelConfig thermal_particles(const md::ModuleRegistry& reg) {
    md::ModelConfig cfg = config(kD3Q19, "streaming.inplace", md::WallMode::one_step, {"thermal.d3q7", "particles"}, kThree);
    cfg.derived_outputs = {"rho", "u", "T"};
    cfg.params["capacity"] = md::ParamValue{{5000.0}, false};
    cfg.params["tau_T"] = md::ParamValue{{0.8}, false};
    cfg.params["beta"] = md::ParamValue{{0.0}, false};
    cfg.params["gravity"] = md::ParamValue{{0.0, 0.0, 0.0}, false};
    cfg.params["T0"] = md::ParamValue{{1.0}, false};
    cfg.params["T_ref"] = md::ParamValue{{1.0}, false};
    split_block(cfg, reg);
    return cfg;
}

sm::Schedule schedule_of(const md::ModuleRegistry& reg, const md::ModelConfig& cfg) {
    return sm::make_schedule(sm::program_graph(reg, cfg), sm::ScheduleOptions{{"rho", "u"}});
}

std::string text(const sm::ScheduledPass& p) {
    if (p.role != sm::PassRole::exchange) return p.kernel.empty() ? p.name : p.kernel;
    std::string s = "X{";
    std::string last;
    for (const sm::ExchangePart& e : p.exchange) {
        if (e.field == last) continue;
        s += (last.empty() ? "" : ",") + e.field;
        last = e.field;
    }
    return s + "}";
}
Seq seq(const std::vector<sm::ScheduledPass>& v) {
    Seq out;
    for (const sm::ScheduledPass& p : v) out.push_back(text(p));
    return out;
}
std::vector<std::pair<std::string, Seq>> sequences(const sm::Schedule& s) {
    std::vector<std::pair<std::string, Seq>> v;
    v.push_back({"setup", seq(s.setup)});
    v.push_back({"moments", seq(s.moments)});
    for (const sm::StepClass& c : s.steps) v.push_back({"step " + c.name, seq(c.passes)});
    return v;
}
bool is_x(const std::string& s) { return s.rfind("X{", 0) == 0; }
std::ptrdiff_t exchanges(const Seq& q) { return std::count_if(q.begin(), q.end(), is_x); }
bool mentions(const std::string& record, const std::string& field) {
    const std::string body = record.substr(2, record.size() - 3);
    std::size_t at = 0;
    while (at <= body.size()) {
        const std::size_t e = body.find(',', at);
        if (body.substr(at, e == std::string::npos ? std::string::npos : e - at) == field) return true;
        if (e == std::string::npos) break;
        at = e + 1;
    }
    return false;
}

void same_with_and_without(const md::ModuleRegistry& reg, const md::ModelConfig& cfg, const std::vector<Req>& reqs) {
    md::ModelConfig with = cfg;
    REQUIRE_MESSAGE(request_halos(with, reqs), kNoHalos);
    const auto a = sequences(schedule_of(reg, cfg));
    const auto b = sequences(schedule_of(reg, with));
    REQUIRE(a.size() == b.size());
    std::ptrdiff_t total = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        INFO("sequence " << a[i].first);
        CHECK(a[i].first == b[i].first);
        CHECK(a[i].second == b[i].second);
        total += exchanges(a[i].second);
    }
    CHECK_MESSAGE(total > 0, "the control is vacuous: the model has no exchange point at all");
}

}

TEST_CASE("component reads of celltype: six modules in both wall modes keep every exchange point and its fields") {
    const md::ModuleRegistry reg = registry();
    for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
        INFO("wall mode " << static_cast<int>(wall));
        same_with_and_without(reg, six(wall, reg), {{"celltype", 2, md::HaloShape::full}});
    }
}

TEST_CASE("component reads of celltype and fill_level: the free surface keeps its three exchange points per step") {
    const md::ModuleRegistry reg = registry();
    const md::ModelConfig cfg = free_surface(reg);
    same_with_and_without(reg, cfg, {{"celltype", 2, md::HaloShape::full}, {"fill_level", 2, md::HaloShape::full}});

    md::ModelConfig with = cfg;
    REQUIRE_MESSAGE(request_halos(with, {{"celltype", 2, md::HaloShape::full}, {"fill_level", 2, md::HaloShape::full}}), kNoHalos);
    const sm::Schedule s = schedule_of(reg, with);
    const sm::StepClass* writing = turbolbm_test_m12a::find_class(s, "writing");
    REQUIRE(writing != nullptr);
    CHECK(exchanges(seq(writing->passes)) == 3);
}

TEST_CASE("component read of celltype: thermal with particles keeps every exchange point and its fields") {
    const md::ModuleRegistry reg = registry();
    same_with_and_without(reg, thermal_particles(reg), {{"celltype", 2, md::HaloShape::full}});
}

TEST_CASE("component read of a scalar that no pass reads: exchanged at the end of finalisation only, and only with the request") {
    namespace fs = std::filesystem;
    const md::Module mock = md::parse_manifest(fs::path(TURBOLBM_SOURCE_DIR) / "tests" / "l1" / "render_halo" / "modules" / "m6_1a_iso" / "module.toml");
    md::ModuleRegistry reg = registry();
    reg.add(mock);
    md::ModelConfig cfg = turbolbm_test_m12a::six_modules(md::WallMode::one_step);
    cfg.flavours = kThree;
    cfg.modules.push_back("m6_1a.iso");
    split_block(cfg, reg);

    const auto none = sequences(schedule_of(reg, cfg));
    for (const auto& entry : none)
        for (const std::string& r : entry.second)
            if (is_x(r)) CHECK_MESSAGE(!mentions(r, "iso"), entry.first << ": " << r);

    md::ModelConfig with = cfg;
    REQUIRE_MESSAGE(request_halos(with, {{"celltype", 2, md::HaloShape::full}, {"iso", 2, md::HaloShape::full}}), kNoHalos);
    const sm::Schedule s = schedule_of(reg, with);
    std::string last_record;
    for (const std::string& r : seq(s.setup))
        if (is_x(r)) last_record = r;
    REQUIRE_MESSAGE(!last_record.empty(), "the setup has no exchange record");
    CHECK_MESSAGE(mentions(last_record, "iso"), "last exchange of the setup: " << last_record);
    long in_setup = 0;
    for (const std::string& r : seq(s.setup))
        if (is_x(r) && mentions(r, "iso")) ++in_setup;
    CHECK(in_setup == 1);
    for (const auto& entry : sequences(s)) {
        if (entry.first.rfind("step ", 0) != 0) continue;
        for (const std::string& r : entry.second)
            if (is_x(r)) CHECK_MESSAGE(!mentions(r, "iso"), entry.first << ": " << r);
    }
}
