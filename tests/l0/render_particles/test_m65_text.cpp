#include "../../l1/render_read_only/m61b_iface.hpp"
#include "m6_5_iface.hpp"

#include <algorithm>
#include <cctype>
#include <regex>
#include <type_traits>
#include <set>

#include "../free_surface_mass_exchange/m55_support.hpp"

namespace {

namespace md = turbolbm::model;
using namespace turbolbm_m61b;

std::string arg_name(const std::string& a) {
    std::size_t e = a.size();
    while (e > 0 && !(std::isalnum(static_cast<unsigned char>(a[e - 1])) || a[e - 1] == '_')) --e;
    std::size_t b = e;
    while (b > 0 && (std::isalnum(static_cast<unsigned char>(a[b - 1])) || a[b - 1] == '_')) --b;
    return a.substr(b, e - b);
}

struct TracerArgs {
    std::size_t kernels = 0, particle_pointers = 0;
    std::vector<std::string> violations;
    std::vector<std::string> particle_names;
};

TracerArgs tracer_args(const std::string& text) {
    TracerArgs r;
    for (const KernelText& k : kernels_of(text)) {
        if (k.name.rfind("rd_tracer", 0) != 0) continue;
        ++r.kernels;
        for (const std::string& a : k.args) {
            const std::size_t star = a.find('*');
            if (star == std::string::npos) continue;
            const std::string name = arg_name(a);
            if (name.rfind("rd_", 0) == 0) continue;
            ++r.particle_pointers;
            r.particle_names.push_back(name);
            const std::string before = a.substr(0, star);
            if (!std::regex_search(before, std::regex(R"(\bconst\b)"))) r.violations.push_back(k.name + "(" + a + ")");
        }
    }
    return r;
}

std::vector<std::string> store_findings(const std::string& text, const std::vector<std::string>& particle_args) {
    std::vector<std::string> v;
    auto scan = [&](const std::regex& re) {
        for (auto it = std::sregex_iterator(text.begin(), text.end(), re); it != std::sregex_iterator(); ++it) v.push_back(squeeze(it->str()));
    };
    {
        const std::regex helper(R"((const\s+)?(?:GLOBAL|__global|global)\s+(const\s+)?\w+\s*\*\s*\w*ps_\w+\s*\()");
        for (auto it = std::sregex_iterator(text.begin(), text.end(), helper); it != std::sregex_iterator(); ++it)
            if (!(*it)[1].matched && !(*it)[2].matched) v.push_back(squeeze(it->str()));
    }
    scan(std::regex(R"(ps_\w+\s*\([^;{}]*\)\s*(?:\[[^\]]*\])?\s*(?:[-+*/|&^]|<<|>>)?=(?!=))"));
    scan(std::regex(R"(\bps_(?:copy|set)\w*\s*\()"));
    for (const std::string& n : particle_args) {
        scan(std::regex("\\b" + n + R"(\s*\[[^\]]*\]\s*(?:[-+*/|&^]|<<|>>)?=(?!=))"));
        scan(std::regex(R"(\batomic_\w+\s*\(\s*(?:&\s*)?)" + n + R"(\b)"));
    }
    return v;
}

struct Subject {
    std::string label;
    md::ModelConfig cfg;
};

md::ModelConfig plain_particles_config() {
    md::ModelConfig cfg;
    cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "output.fields", "particles"};
    cfg.storage["f"] = md::Elem::f32;
    cfg.wall = md::WallMode::one_step;
    cfg.f16s = md::F16sVariant::software;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only};
    cfg.block = md::BlockGeometry{{8, 6, 4}, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    cfg.params["omega"] = md::ParamValue{{1.25}, false};
    cfg.params["body_force"] = md::ParamValue{{0.0, 0.0, 0.0}, false};
    cfg.params["capacity"] = md::ParamValue{{64.0}, false};
    cfg.params["kernel"] = md::ParamValue{{0.0}, false};
    cfg.params["integrator"] = md::ParamValue{{0.0}, false};
    return cfg;
}

md::ModelConfig thermal_particles_config() {
    md::ModelConfig cfg = plain_particles_config();
    cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "output.fields", "observe.sums", "particles", "particles.two_way", "thermal.d3q7"};
    cfg.derived_outputs = {"rho", "u", "T"};
    cfg.params["tau_T"] = md::ParamValue{{0.8}, false};
    cfg.params["beta"] = md::ParamValue{{0.0}, false};
    cfg.params["gravity"] = md::ParamValue{{0.0, 0.0, 0.0}, false};
    cfg.params["T0"] = md::ParamValue{{1.0}, false};
    cfg.params["T_ref"] = md::ParamValue{{1.0}, false};
    return cfg;
}

[[maybe_unused]] std::vector<Subject> subjects() { return {{"plain flow with particles", plain_particles_config()}, {"thermal with particles and two_way", thermal_particles_config()}}; }

#if M61B_HAVE_RENDER
turbolbm::render::BlockInputs inputs_of(const md::ModelRegistry& mreg, const md::ModelConfig& cfg) {
    turbolbm::render::BlockInputs in;
    in.device = nullptr;
    in.queue = nullptr;
    in.registry = &mreg;
    in.config = &cfg;
    in.geometry = cfg.block;
    in.offset = {0, 0, 0};
    in.global = cfg.block.owned;
    in.periodic = {false, false, false};
    return in;
}

turbolbm::render::RenderProgram program_of(const Subject& s, const md::ModelRegistry& mreg, bool tracers, bool count_points) {
    turbolbm::render::RenderSettings st;
    st.width = 64;
    st.height = 48;
    st.colour_field = "u";
    if (!turbolbm_m65::set_tracer_settings(st, tracers, count_points) && (tracers || count_points)) M65_FAIL_MISSING("RenderSettings::tracers and ::count_points, src/render/core/program.hpp");
    return turbolbm::render::make_render_program(inputs_of(mreg, s.cfg), st);
}
#endif

}

TEST_CASE("tracers: every particle buffer argument of the tracer kernels is const, no store of a particle field, no cast, in a model with particles") {
    M61B_NEED_RENDER();
#if M61B_HAVE_RENDER
    namespace rn = turbolbm::render;
    for (const Subject& s : subjects()) {
        INFO("model: " << s.label);
        const md::ModelRegistry mreg = md::build_registry(md::resolve(turbolbm_m55l0::real_registry(), s.cfg), s.cfg);
        {
            const rn::RenderProgram plain = program_of(s, mreg, false, false);
            REQUIRE_MESSAGE(!plain.text.empty(), "the render program of the model with particles has no text");
            CHECK(binding_violations(plain.text).empty());
            CHECK(!has_global_cast(plain.text, true));
            CHECK(tracer_args(plain.text).kernels == 0);
        }
        const rn::RenderProgram p = program_of(s, mreg, true, false);
        REQUIRE_MESSAGE(!p.text.empty(), "the render program has no text");
        const TracerArgs a = tracer_args(p.text);
        REQUIRE_MESSAGE(a.kernels >= 1, "the program has no kernel whose name begins rd_tracer");
        CHECK_MESSAGE(a.particle_pointers >= 1, "no tracer kernel has a particle buffer argument: the const check would pass vacuously");
        for (const std::string& v : a.violations) INFO("not const: " << v);
        CHECK(a.violations.empty());
        const std::vector<std::string> stores = store_findings(p.text, a.particle_names);
        std::string joined;
        for (const std::string& t : stores) joined += "[" + t + "] ";
        CHECK_MESSAGE(stores.empty(), "a store through a particle field or a store helper in the program text: " << joined);
        CHECK_MESSAGE(!has_global_cast(p.text, true), "the generated program text contains a cast to a global pointer type");
        CHECK_MESSAGE(binding_violations(p.text).empty(), "a simulation argument is not const GLOBAL");
        CHECK_MESSAGE(unconst_sim_pointers(p.text).empty(), "a pointer to a simulation type without const");
        std::size_t table = 0;
        for (const turbolbm::model::KernelInfo& k : p.kernels) table += k.name.rfind("rd_tracer", 0) == 0 ? 1 : 0;
        CHECK_MESSAGE(table == a.kernels, "the kernel table lists " << table << " tracer kernels, the text has " << a.kernels);
    }
#endif
}

TEST_CASE("the tracer section is built on request only: no tracer kernel without it, the other kernels unchanged, the counter only with count_points") {
    M61B_NEED_RENDER();
#if M61B_HAVE_RENDER
    namespace rn = turbolbm::render;
    for (const Subject& s : subjects()) {
        INFO("model: " << s.label);
        const md::ModelRegistry mreg = md::build_registry(md::resolve(turbolbm_m55l0::real_registry(), s.cfg), s.cfg);
        const rn::RenderProgram off = program_of(s, mreg, false, false);
        const rn::RenderProgram on = program_of(s, mreg, true, false);
        const rn::RenderProgram counted = program_of(s, mreg, true, true);
        CHECK_MESSAGE(off.text.find("rd_tracer") == std::string::npos, "the text without tracers mentions rd_tracer");
        CHECK_MESSAGE(on.text.find("rd_tracer") != std::string::npos, "the text with tracers has no rd_tracer kernel");
        std::set<std::string> in_on;
        for (const turbolbm::model::KernelInfo& k : on.kernels) in_on.insert(k.name);
        for (const turbolbm::model::KernelInfo& k : off.kernels) CHECK_MESSAGE(in_on.count(k.name) == 1, "kernel " << k.name << " of the program without tracers is missing with tracers");
        CHECK(on.kernels.size() > off.kernels.size());
        CHECK_MESSAGE(on.text.find("rd_pcount") == std::string::npos, "the production text of the tracers has the test counter rd_pcount");
        CHECK_MESSAGE(counted.text.find("rd_pcount") != std::string::npos, "with count_points the text has no rd_pcount: the control of the previous line is blind");
        const TracerArgs c = tracer_args(counted.text);
        CHECK_MESSAGE(c.violations.empty(), "with count_points a particle argument is not const");
    }
#endif
}

TEST_CASE("control: the checkers report a non-const particle argument, a store, a store helper and a vacuous text, and pass a clean one") {
    const std::string clean =
        "static inline uint rd_pid(const GLOBAL uchar* pb, const uint cap, const uint i) { return (uint)pb[i % cap]; }\n"
        "KERNEL void rd_tracer_p1(const GLOBAL uchar* restrict pb, const uint cap, const uint nown, GLOBAL uint* restrict rd_frame) { rd_frame[0] = rd_pid(pb, cap, 0); }\n";
    const TracerArgs c = tracer_args(clean);
    CHECK(c.kernels == 1);
    CHECK(c.particle_pointers == 1);
    CHECK(c.violations.empty());
    CHECK(store_findings(clean, c.particle_names).empty());
    const TracerArgs b1 = tracer_args("KERNEL void rd_tracer_p1(GLOBAL uchar* restrict pb, const uint cap, GLOBAL uint* restrict rd_frame) { }\n");
    CHECK(b1.particle_pointers == 1);
    CHECK(b1.violations.size() == 1);
    const TracerArgs b2 = tracer_args("KERNEL void rd_tracer_p2(GLOBAL const uchar* restrict pb, const GLOBAL int* pidx, GLOBAL int* pidx2, GLOBAL uint* restrict rd_frame) { }\n");
    CHECK(b2.particle_pointers == 3);
    CHECK((b2.violations == std::vector<std::string>{"rd_tracer_p2(GLOBAL int* pidx2)"}));
    const std::vector<std::string> names{"pb", "pid"};
    CHECK(store_findings("void f(const GLOBAL uchar* pb) { pb[3] = 1; }", names).size() == 1);
    CHECK(store_findings("void f(const GLOBAL uint* pid) { pid[3] |= 2u; }", names).size() == 1);
    CHECK(store_findings("void f(const GLOBAL uchar* pb) { if (pb[3] == 1) { } uint x = pb[2]; }", names).empty());
    CHECK(store_findings("void f(GLOBAL uchar* pb, uint cap) { ps_active(pb, cap)[2] = 0; }", names).size() >= 1);
    CHECK(store_findings("void f(GLOBAL uchar* pb, uint cap) { ps_copy(pb, cap, 1, pb, cap, 0); }", names).size() >= 1);
    CHECK(store_findings("void f(GLOBAL uint* pb) { atomic_min(&pb[0], 1u); }", names).size() >= 1);
    CHECK(store_findings("static inline GLOBAL uchar* ps_active(GLOBAL uchar* b, const uint cap) { return b + 56UL * cap; }", {}).size() == 1);
    CHECK(store_findings("static inline const GLOBAL uchar* rd_ps_active(const GLOBAL uchar* b, const uint cap) { return b + 56UL * cap; }", {}).empty());
    const TracerArgs v = tracer_args("KERNEL void rd_tracer_p1(const uint cap, GLOBAL uint* restrict rd_frame) { }\nKERNEL void other(GLOBAL uchar* p) { }\n");
    CHECK(v.kernels == 1);
    CHECK(v.particle_pointers == 0);
    CHECK(has_global_cast("uint x = *(const GLOBAL uint*)(pb + 8UL * cap);", true));
}

TEST_CASE("rig: the render program of every subject model builds without tracers, has no tracer kernel, and passes the checks") {
    M61B_NEED_RENDER();
#if M61B_HAVE_RENDER
    for (const Subject& s : subjects()) {
        INFO("model: " << s.label);
        const md::ModelRegistry mreg = md::build_registry(md::resolve(turbolbm_m55l0::real_registry(), s.cfg), s.cfg);
        const turbolbm::render::RenderProgram p = program_of(s, mreg, false, false);
        REQUIRE_MESSAGE(!p.text.empty(), "the render program has no text");
        CHECK(binding_violations(p.text).empty());
        CHECK(unconst_sim_pointers(p.text).empty());
        CHECK(!has_global_cast(p.text, true));
        CHECK(tracer_args(p.text).kernels == 0);
        CHECK(p.text.find("rd_pcount") == std::string::npos);
    }
#endif
}

#if M61B_HAVE_RENDER
namespace turbolbm::render {
void particle_arg(...);
}
template <class Field>
void check_particle_arg(const Field& set) {
    namespace rn = turbolbm::render;
    if constexpr (!std::is_void_v<decltype(rn::particle_arg(set, true))>) {
        const turbolbm::model::KernelArg ok = rn::particle_arg(set, true);
        CHECK((ok.type == turbolbm::ArgType::buffer_const));
        bool threw = false;
        std::string msg;
        try {
            (void)rn::particle_arg(set, false);
        } catch (const turbolbm::Error& e) {
            threw = true;
            msg = e.what();
        }
        CHECK_MESSAGE(threw, "a non-const request for the particle buffer did not throw");
        CHECK_MESSAGE(msg.find("GFX-25") != std::string::npos, "the refusal does not name GFX-25: " << msg);
    } else {
        M65_FAIL_MISSING("render::particle_arg(const model::FieldSpec& lagrangian_field, bool read_only), src/render/core/binding.hpp");
    }
}
#endif

TEST_CASE("F3 the particle views of the tracer section are declared through one hook: a non-const request throws naming its requirement code") {
    M61B_NEED_RENDER();
#if M61B_HAVE_RENDER
    const Subject s = subjects()[0];
    const md::ModelRegistry mreg = md::build_registry(md::resolve(turbolbm_m55l0::real_registry(), s.cfg), s.cfg);
    const md::FieldSpec* set = nullptr;
    for (const md::FieldSpec& f : mreg.fields.fields())
        if (f.kind == md::FieldKind::lagrangian) set = &f;
    REQUIRE_MESSAGE(set != nullptr, "the model with particles has no Lagrangian field");
    check_particle_arg(*set);
#endif
}
