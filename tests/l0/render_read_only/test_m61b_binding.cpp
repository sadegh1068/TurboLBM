#include "../../l1/render_read_only/m61b_iface.hpp"

#include <algorithm>
#include <set>

#include "../free_surface_mass_exchange/m55_support.hpp"
#include "../sim_scheduler/fixture_m12a.hpp"
#if __has_include("render/version.hpp")
#include "render/version.hpp"
#define M61B_HAVE_VERSION 1
#else
#define M61B_HAVE_VERSION 0
#endif

namespace {

namespace md = turbolbm::model;
using namespace turbolbm_m61b;

struct Subject {
    std::string label;
    md::ModelConfig cfg;
    std::string iso;
};

md::ModelConfig thermal_particles_config() {
    md::ModelConfig cfg;
    cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "output.fields", "observe.sums", "particles", "particles.two_way", "thermal.d3q7"};
    cfg.storage["f"] = md::Elem::f32;
    cfg.wall = md::WallMode::one_step;
    cfg.f16s = md::F16sVariant::software;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only};
    cfg.block = md::BlockGeometry{{8, 6, 4}, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u", "T"};
    cfg.params["omega"] = md::ParamValue{{1.25}, false};
    cfg.params["tau_T"] = md::ParamValue{{0.8}, false};
    cfg.params["beta"] = md::ParamValue{{0.0}, false};
    cfg.params["gravity"] = md::ParamValue{{0.0, 0.0, 0.0}, false};
    cfg.params["T0"] = md::ParamValue{{1.0}, false};
    cfg.params["T_ref"] = md::ParamValue{{1.0}, false};
    cfg.params["body_force"] = md::ParamValue{{0.0, 0.0, 0.0}, false};
    cfg.params["capacity"] = md::ParamValue{{64.0}, false};
    cfg.params["kernel"] = md::ParamValue{{0.0}, false};
    cfg.params["integrator"] = md::ParamValue{{0.0}, false};
    return cfg;
}

[[maybe_unused]] std::vector<Subject> subjects() {
    std::vector<Subject> v;
    v.push_back({"six_modules one_step", turbolbm_test_m12a::six_modules(md::WallMode::one_step), ""});
    v.push_back({"six_modules implicit", turbolbm_test_m12a::six_modules(md::WallMode::implicit), ""});
    v.push_back({"free surface", turbolbm_m55l0::fs_config(), "fill_level"});
    v.push_back({"thermal with particles", thermal_particles_config(), ""});
    return v;
}

[[maybe_unused]] const md::ModuleRegistry& registry() { return turbolbm_m55l0::real_registry(); }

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

turbolbm::render::RenderProgram program_of(const Subject& s, const md::ModelRegistry& mreg) {
    turbolbm::render::RenderSettings st;
    st.width = 64;
    st.height = 48;
    st.iso_field = s.iso;
    st.colour_field = "u";
    return turbolbm::render::make_render_program(inputs_of(mreg, s.cfg), st);
}
#endif

}

TEST_CASE("const binding: every simulation argument of the render program is const GLOBAL, no cast to a global pointer type") {
    M61B_NEED_RENDER();
#if M61B_HAVE_RENDER
    namespace rn = turbolbm::render;
    {
        const md::ModelConfig cfg = turbolbm_test_m12a::six_modules(md::WallMode::one_step);
        const md::ModelRegistry mreg = md::build_registry(md::resolve(registry(), cfg), cfg);
        int seen = 0;
        for (const md::FieldSpec& f : mreg.fields.fields()) {
            if (f.kind == md::FieldKind::sparse || f.kind == md::FieldKind::lagrangian) continue;
            const turbolbm::model::KernelArg a = rn::sim_arg(f);
            ++seen;
            CHECK_MESSAGE((a.type == turbolbm::ArgType::buffer_const), "sim_arg(" << f.name << ") is not buffer_const");
            CHECK_MESSAGE((a.src.kind == (f.kind == md::FieldKind::ddf ? md::ArgSource::Kind::population : md::ArgSource::Kind::field)), "sim_arg(" << f.name << ") has the wrong source kind");
        }
        CHECK(seen >= 4);
        const turbolbm::model::KernelArg own = rn::own_arg("rd_colour", md::Elem::u32);
        CHECK((own.type == turbolbm::ArgType::buffer));
        CHECK((own.src.kind == md::ArgSource::Kind::output));
    }
    for (const Subject& s : subjects()) {
        INFO("model: " << s.label);
        const md::ModelRegistry mreg = md::build_registry(md::resolve(registry(), s.cfg), s.cfg);
        const rn::RenderProgram p = program_of(s, mreg);
        REQUIRE_MESSAGE(!p.text.empty(), "the render program has no text");
        REQUIRE_MESSAGE(!p.kernels.empty(), "the render program has no kernel");
        const std::vector<KernelText> ks = kernels_of(p.text);
        CHECK(ks.size() == p.kernels.size());
        int sim_args = 0;
        for (const KernelText& k : ks)
            for (const std::string& a : k.args) sim_args += is_sim_arg(a) ? 1 : 0;
        CHECK_MESSAGE(sim_args > 0, "no kernel of the program reads a simulation buffer: the check would pass vacuously");
        const std::vector<std::string> bad = binding_violations(p.text);
        for (const std::string& b : bad) INFO("not const GLOBAL: " << b);
        CHECK(bad.empty());
        for (const turbolbm::model::KernelInfo& k : p.kernels)
            for (const turbolbm::model::KernelArg& a : k.args) {
                if (a.src.kind == md::ArgSource::Kind::field || a.src.kind == md::ArgSource::Kind::population)
                    CHECK_MESSAGE((a.type == turbolbm::ArgType::buffer_const), "kernel " << k.name << " argument " << a.name << " (source " << a.src.name << ") is not buffer_const");
            }
        CHECK_MESSAGE(!has_global_cast(p.text, true), "the generated program text contains a cast to a global pointer type");
        const std::vector<std::string> loose = unconst_sim_pointers(p.text);
        std::string joined;
        for (const std::string& l : loose) joined += "[" + l + "] ";
        CHECK_MESSAGE(loose.empty(), "pointers to a simulation type without const: " << joined);
    }
    {
        const auto files = files_below(std::filesystem::path(TURBOLBM_SOURCE_DIR) / "src" / "render");
        REQUIRE_MESSAGE(files.size() >= 4, "src/render/ has " << files.size() << " files");
        for (const auto& [name, text] : files) CHECK_MESSAGE(!has_global_cast(text, true), "cast to a global pointer type (any of __global, global, GLOBAL) in " << name);
    }
#endif
}

TEST_CASE("const binding with the Q-criterion: the Q kernels read every simulation buffer as const GLOBAL") {
    M61B_NEED_RENDER();
#if M61B_HAVE_RENDER
    namespace rn = turbolbm::render;
    for (const Subject& s : subjects())
        for (const bool slices : {false, true}) {
            INFO("model: " << s.label << ", slices " << slices);
            const md::ModelRegistry mreg = md::build_registry(md::resolve(registry(), s.cfg), s.cfg);
            rn::RenderSettings st;
            st.width = 64;
            st.height = 48;
            st.qcriterion = true;
            if (slices) st.slice_fields = {"u", "rho"};
            const rn::RenderProgram p = rn::make_render_program(inputs_of(mreg, s.cfg), st);
            const rn::RenderProgram plain = program_of(s, mreg);
            int q_kernels = 0, sim_args = 0;
            for (const KernelText& k : kernels_of(p.text)) {
                if (k.name.rfind("rd_q_", 0) != 0) continue;
                ++q_kernels;
                for (const std::string& a : k.args) sim_args += is_sim_arg(a) ? 1 : 0;
            }
            CHECK(q_kernels == 6);
            CHECK_MESSAGE(sim_args >= 4, "the Q kernels read " << sim_args << " simulation buffers: the check would pass vacuously");
            for (const KernelText& k : kernels_of(plain.text)) CHECK_MESSAGE(k.name.rfind("rd_q_", 0) != 0, "control: " << k.name << " in a program without Q");
            const std::vector<std::string> bad = binding_violations(p.text);
            for (const std::string& b : bad) INFO("not const GLOBAL: " << b);
            CHECK(bad.empty());
            for (const turbolbm::model::KernelInfo& k : p.kernels)
                for (const turbolbm::model::KernelArg& a : k.args)
                    if (a.src.kind == md::ArgSource::Kind::field || a.src.kind == md::ArgSource::Kind::population)
                        CHECK_MESSAGE((a.type == turbolbm::ArgType::buffer_const), "kernel " << k.name << " argument " << a.name << " (source " << a.src.name << ") is not buffer_const");
            CHECK_MESSAGE(!has_global_cast(p.text, true), "the program text with Q contains a cast to a global pointer type");
            const std::vector<std::string> loose = unconst_sim_pointers(p.text);
            std::string joined;
            for (const std::string& l : loose) joined += "[" + l + "] ";
            CHECK_MESSAGE(loose.empty(), "pointers to a simulation type without const: " << joined);
            CHECK_MESSAGE(p.text.find("SLM_FN void slice_colour(") != std::string::npos, "the colour maps are not in the program");
            CHECK_MESSAGE(p.text.find("SLM_FN void slice_colour(") == p.text.rfind("SLM_FN void slice_colour("), "the colour maps are in the program more than once");
        }
#endif
}

TEST_CASE("const binding with slices: the slice kernels read every simulation buffer as const GLOBAL") {
    M61B_NEED_RENDER();
#if M61B_HAVE_RENDER
    namespace rn = turbolbm::render;
    for (const Subject& s : subjects()) {
        INFO("model: " << s.label);
        const md::ModelRegistry mreg = md::build_registry(md::resolve(registry(), s.cfg), s.cfg);
        rn::RenderSettings st;
        st.width = 64;
        st.height = 48;
        st.iso_field = s.iso;
        st.colour_field = "u";
        st.slice_fields = {"u", "rho"};
        if (!s.iso.empty()) st.slice_fields.push_back(s.iso);
        if (mreg.fields.find("T") != nullptr) st.slice_fields.push_back("T");
        const rn::RenderProgram p = rn::make_render_program(inputs_of(mreg, s.cfg), st);
        const rn::RenderProgram plain = program_of(s, mreg);
        int slice_kernels = 0, sim_args = 0;
        for (const KernelText& k : kernels_of(p.text)) {
            if (k.name.rfind("rd_px_slice_", 0) != 0) continue;
            ++slice_kernels;
            for (const std::string& a : k.args) sim_args += is_sim_arg(a) ? 1 : 0;
        }
        CHECK(slice_kernels == 2);
        CHECK_MESSAGE(sim_args >= 2 * static_cast<int>(st.slice_fields.size()), "the slice kernels read " << sim_args << " simulation buffers: the check would pass vacuously");
        for (const KernelText& k : kernels_of(plain.text)) CHECK_MESSAGE(k.name.rfind("rd_px_slice_", 0) != 0, "control: " << k.name << " in a program without slices");
        const std::vector<std::string> bad = binding_violations(p.text);
        for (const std::string& b : bad) INFO("not const GLOBAL: " << b);
        CHECK(bad.empty());
        for (const turbolbm::model::KernelInfo& k : p.kernels)
            for (const turbolbm::model::KernelArg& a : k.args)
                if (a.src.kind == md::ArgSource::Kind::field || a.src.kind == md::ArgSource::Kind::population)
                    CHECK_MESSAGE((a.type == turbolbm::ArgType::buffer_const), "kernel " << k.name << " argument " << a.name << " (source " << a.src.name << ") is not buffer_const");
        CHECK_MESSAGE(!has_global_cast(p.text, true), "the program text with slices contains a cast to a global pointer type");
        const std::vector<std::string> loose = unconst_sim_pointers(p.text);
        std::string joined;
        for (const std::string& l : loose) joined += "[" + l + "] ";
        CHECK_MESSAGE(loose.empty(), "pointers to a simulation type without const: " << joined);
    }
#endif
}

TEST_CASE("control: the checkers report an injected cast, a non-const simulation argument and a tile of another size") {
    CHECK(has_global_cast("float4 v = *(__global float4*)p;", false));
    CHECK(has_global_cast("uint x = *(const GLOBAL uint*) q;", false));
    CHECK(has_global_cast("uint x = *( const volatile  __global uint * ) q;", false));
    CHECK(has_global_cast("float x = *(global float *) q;", true));
    CHECK_FALSE(has_global_cast("float x = (float)(a * b); const GLOBAL fld_u_t* restrict u;", true));
    CHECK_FALSE(has_global_cast("KERNEL void k(const GLOBAL fld_u_t* restrict u, GLOBAL uint* restrict own) { own[0] = (uint)u[0]; }", true));
    CHECK(unconst_sim_pointers("static inline float f(const GLOBAL fld_x_t* restrict a) { GLOBAL fld_x_t* p = (GLOBAL fld_x_t*)a; return p[0]; }").size() == 2);
    CHECK(unconst_sim_pointers("void g(const GLOBAL fld_x_t* a) { GLOBAL fld_x_t* p = a; }").size() == 1);
    CHECK(unconst_sim_pointers("void g() { __global pop_f_t * q; global fld_u_t* r; }").size() == 2);
    CHECK(unconst_sim_pointers("void g(const GLOBAL fld_x_t* a, GLOBAL const pop_f_t* b, const __global fld_u_t* restrict c) { const GLOBAL fld_x_t* p = a; }").empty());
    CHECK(unconst_sim_pointers("KERNEL void k(const GLOBAL fld_x_t* restrict a, GLOBAL uint* restrict own, GLOBAL float* o2) { }").empty());
    const std::string good = "KERNEL void k(const GLOBAL fld_rho_t* restrict a, const __global pop_f_t* restrict b, GLOBAL uint* restrict own, const uint n) { }\n";
    CHECK(binding_violations(good).empty());
    const std::string bad1 = "KERNEL void k(GLOBAL fld_rho_t* restrict a, const GLOBAL fld_u_t* restrict b) { }\n";
    CHECK(binding_violations(bad1) == std::vector<std::string>{"k(GLOBAL fld_rho_t* restrict a)"});
    const std::string bad2 = "KERNEL void j(const GLOBAL fld_u_t* restrict b) { }\nKERNEL void k(GLOBAL pop_f_t* restrict p) { }\n";
    CHECK(binding_violations(bad2) == std::vector<std::string>{"k(GLOBAL pop_f_t* restrict p)"});
    const std::string bad3 = "KERNEL void k(const GLOBAL fld_rho_t* restrict a, GLOBAL fld_u_t * restrict b) { }\n";
    CHECK(binding_violations(bad3) == std::vector<std::string>{"k(GLOBAL fld_u_t * restrict b)"});
    const std::string tile = "KERNEL __attribute__((reqd_work_group_size(8, 8, 1))) void rd_px_a(const GLOBAL fld_u_t* restrict u) { }\nKERNEL __attribute__((reqd_work_group_size(8, 4, 1))) void rd_px_b(uint n) { }\nKERNEL void rd_px_c(uint n) { }\n";
    const std::vector<KernelText> ks = kernels_of(tile);
    REQUIRE(ks.size() == 3);
    CHECK(has_tile_8x8(ks[0]));
    CHECK_FALSE(has_tile_8x8(ks[1]));
    CHECK_FALSE(has_tile_8x8(ks[2]));
}

TEST_CASE("tiles: every pixel kernel of the render program has the 8 x 8 work-group in its signature") {
    M61B_NEED_RENDER();
#if M61B_HAVE_RENDER
    for (const Subject& s : subjects()) {
        INFO("model: " << s.label);
        const md::ModelRegistry mreg = md::build_registry(md::resolve(registry(), s.cfg), s.cfg);
        const turbolbm::render::RenderProgram p = program_of(s, mreg);
        const std::vector<KernelText> ks = kernels_of(p.text);
        int pixel = 0;
        bool clear = false;
        for (const KernelText& k : ks) {
            if (k.name.rfind("rd_px_", 0) != 0) continue;
            ++pixel;
            clear = clear || k.name == "rd_px_clear";
            CHECK_MESSAGE(has_tile_8x8(k), "pixel kernel " << k.name << " has no reqd_work_group_size(8, 8, 1)");
        }
        CHECK_MESSAGE(clear, "the program has no pixel kernel rd_px_clear (step (1) runs on the device)");
        CHECK(pixel >= 1);
    }
#endif
}

TEST_CASE("built in, unused: the layer render is linked and the pin test runs in this executable") {
#if M61B_HAVE_VERSION
    CHECK(std::string(turbolbm::render::layer_name()) == "render");
#else
    FAIL("interface missing: src/render/version.hpp with turbolbm::render::layer_name()");
#endif
    const std::filesystem::path pins = std::filesystem::path(TURBOLBM_SOURCE_DIR) / "tests" / "data" / "m6_1a" / "pins.txt";
    CHECK_MESSAGE(std::filesystem::exists(pins), "tests/data/m6_1a/pins.txt does not exist");
}

TEST_CASE("F10 the render program is built with deterministic options whatever ModelConfig::deterministic says") {
    M61B_NEED_RENDER();
#if M61B_HAVE_RENDER
    Subject on{"six_modules deterministic", turbolbm_test_m12a::six_modules(md::WallMode::one_step), ""};
    Subject off{"six_modules permissive", turbolbm_test_m12a::six_modules(md::WallMode::one_step), ""};
    on.cfg.deterministic = true;
    off.cfg.deterministic = false;
    const md::ModelRegistry mon = md::build_registry(md::resolve(registry(), on.cfg), on.cfg);
    const md::ModelRegistry moff = md::build_registry(md::resolve(registry(), off.cfg), off.cfg);
    const std::string a = program_of(on, mon).text, b = program_of(off, moff).text;
    REQUIRE(!a.empty());
    CHECK_MESSAGE(a.find("FP_CONTRACT OFF") != std::string::npos, "the render program of a deterministic model has no FP_CONTRACT OFF");
    CHECK_MESSAGE(b.find("FP_CONTRACT OFF") != std::string::npos, "the render program of a model with deterministic = false has no FP_CONTRACT OFF (ARCH-31 options are always used)");
    CHECK_MESSAGE(b.find("FP_CONTRACT ON") == std::string::npos, "the render program of a model with deterministic = false has FP_CONTRACT ON");
    CHECK_MESSAGE(a == b, "the render program text depends on ModelConfig::deterministic");
#endif
}

TEST_CASE("F11 the frame width and height are compile-time constants of the render program, not read from the settings buffer") {
    M61B_NEED_RENDER();
#if M61B_HAVE_RENDER
    static const std::regex w_re(R"(#define\s+RD_(FRAME_)?(WIDTH|W)\s+\(?64u?\)?)");
    static const std::regex h_re(R"(#define\s+RD_(FRAME_)?(HEIGHT|H)\s+\(?48u?\)?)");
    static const std::regex settings_re(R"(rd_settings\s*\[\s*[01]u?\s*\])");
    for (const Subject& s : subjects()) {
        INFO("model: " << s.label);
        const md::ModelRegistry mreg = md::build_registry(md::resolve(registry(), s.cfg), s.cfg);
        const turbolbm::render::RenderProgram p = program_of(s, mreg);
        CHECK_MESSAGE(std::regex_search(p.text, w_re), "no #define RD_WIDTH 64 (or RD_FRAME_WIDTH, RD_W) in the render program");
        CHECK_MESSAGE(std::regex_search(p.text, h_re), "no #define RD_HEIGHT 48 (or RD_FRAME_HEIGHT, RD_H) in the render program");
        CHECK_MESSAGE(!std::regex_search(p.text, settings_re), "a kernel reads element 0 or 1 of the settings buffer: the frame size is not a compile-time constant");
    }
#endif
}
