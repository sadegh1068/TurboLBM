#include "m40_rig.hpp"

#include <algorithm>
#include <map>

using namespace turbolbm::model;
using namespace turbolbm_m40;

namespace {

std::string mover_toml(const std::string& name, bool with_pass) {
    std::string t = "[module]\nname = \"" + name + "\"\nrequires = [\"boundary.moving_wall\"]\n\n";
    t += "[[field]]\nname = \"body_cells\"\nelement = \"u32\"\nkind = \"sparse\"\nhalo = \"none\"\npersistence = \"checkpointed\"\n"
         "entries = { class = \"kind:moving_wall\", user = true }\n\n";
    if (with_pass)
        t += "[[pass]]\nname = \"body_velocity\"\ngenerator = \"body.velocity\"\ndomain = \"entries(body_cells)\"\nreads = [\"body_cells\"]\nwrites = [\"u\"]\n"
             "phase = [\"step\", \"geometry\"]\nbefore = [\"fused\"]\n";
    return t;
}

std::string second_toml(bool ordered) {
    std::string t = "[module]\nname = \"m40.second\"\nrequires = [\"boundary.moving_wall\"]\n\n";
    t += "[[pass]]\nname = \"second_velocity\"\ngenerator = \"body.velocity\"\ndomain = \"cells(kind:moving_wall)\"\nwrites = [\"u\"]\nphase = [\"step\", \"geometry\"]\nbefore = [\"fused\"]\n";
    if (ordered) t += "after = [\"body_velocity\"]\n";
    return t;
}

std::string badgen_toml() {
    return "[module]\nname = \"m40.badgen\"\nrequires = [\"boundary.moving_wall\"]\n\n"
           "[[pass]]\nname = \"badgen_pass\"\ngenerator = \"no.such.generator\"\ndomain = \"cells(kind:moving_wall)\"\nwrites = [\"u\"]\nphase = [\"step\"]\n";
}

ModelConfig cfg_with(const std::vector<std::string>& modules) {
    std::vector<std::string> extra = {"boundary.moving_wall"};
    extra.insert(extra.end(), modules.begin(), modules.end());
    return turbolbm_m17b::config(turbolbm_m17b::kD2Q9, "streaming.inplace", WallMode::one_step, extra);
}

std::size_t u_writers(const ProgramAccess& a) {
    std::size_t n = 0;
    for (const PassAccess& p : a.passes)
        for (const FieldUse& u : p.uses)
            if (u.write && u.field == "u") ++n;
    return n;
}

const PassAccess* find_pass(const ProgramAccess& a, const std::string& name) {
    for (const PassAccess& p : a.passes)
        if (p.name == name) return &p;
    return nullptr;
}

template <class F>
AssemblyError must_throw(F&& f) {
    try {
        f();
    } catch (const AssemblyError& e) {
        return e;
    }
    FAIL("expected an AssemblyError, none thrown");
    return AssemblyError(ErrorCode::E_MANIFEST, "", "", {}, "");
}

}

TEST_CASE("pass generator: the hook knows body.velocity; an unknown generator is E_UNKNOWN_GENERATOR naming module and pass") {
    SUBCASE("production_hooks: body.velocity is known, another name is not; a hook that knows nothing refuses body.velocity") {
        const ModelConfig cfg = cfg_with({});
        const auto fe = make_front_end(cfg);
        AssemblerHooks h = production_hooks(*fe);
        REQUIRE(static_cast<bool>(h.passes));
        CHECK(h.passes("body.velocity") != nullptr);
        CHECK(h.passes("no.such.generator") == nullptr);

        const ParsedModule mover(mover_toml("m40.mover", true), {});
        const ModuleRegistry reg = turbolbm_m17b::registry_with({&mover.module});
        const ModelConfig cfg2 = cfg_with({"m40.mover"});
        const auto fe2 = make_front_end(cfg2);
        AssemblerHooks known = production_hooks(*fe2);
        CHECK_NOTHROW((void)program_access(reg, cfg2, known));
        AssemblerHooks blind = production_hooks(*fe2);
        blind.passes = [](std::string_view) -> const PassGenerator* { return nullptr; };
        const AssemblyError e = must_throw([&] { (void)program_access(reg, cfg2, blind); });
        CHECK((e.code() == ErrorCode::E_UNKNOWN_GENERATOR));
        CHECK(e.module() == "m40.mover");
        CHECK(has(e.what(), "body_velocity"));
        CHECK(has(e.what(), "body.velocity"));
    }
    SUBCASE("a manifest that names a generator the hooks do not know") {
        const ParsedModule bad(badgen_toml(), {});
        const ModuleRegistry reg = turbolbm_m17b::registry_with({&bad.module});
        const AssemblyError e = must_throw([&] { (void)assemble(reg, cfg_with({"m40.badgen"})); });
        CHECK((e.code() == ErrorCode::E_UNKNOWN_GENERATOR));
        CHECK(e.module() == "m40.badgen");
        CHECK(has(e.what(), "badgen_pass"));
        CHECK(has(e.what(), "no.such.generator"));
        CHECK(has(e.pos().file, "module.toml"));
        const AssemblyError e2 = must_throw([&] { (void)program_access(reg, cfg_with({"m40.badgen"})); });
        CHECK((e2.code() == ErrorCode::E_UNKNOWN_GENERATOR));
    }
    SUBCASE("negative control: the known name in the same place assembles to the end") {
        const ParsedModule ok(mover_toml("m40.mover", true), {});
        const ModuleRegistry reg = turbolbm_m17b::registry_with({&ok.module});
        CHECK_NOTHROW((void)program_access(reg, cfg_with({"m40.mover"})));
    }
}

TEST_CASE("framework writer: a generated pass is the one writer of u in the input class kind:moving_wall; a second writer is refused") {
    const ParsedModule with(mover_toml("m40.mover", true), {});
    const ParsedModule without(mover_toml("m40.mover_nopass", false), {});
    const ParsedModule second(second_toml(false), {});
    const ParsedModule second_ordered(second_toml(true), {});

    SUBCASE("the pass is recorded as a writer of u over the moving-wall cells; without the pass there is none (negative control)") {
        const ModuleRegistry reg = turbolbm_m17b::registry_with({&with.module, &without.module});
        const ProgramAccess a = program_access(reg, cfg_with({"m40.mover"}));
        const ProgramAccess b = program_access(reg, cfg_with({"m40.mover_nopass"}));

        const PassAccess* p = find_pass(a, "body_velocity");
        REQUIRE(p != nullptr);
        CHECK(p->module != nullptr);
        CHECK(!p->fused);
        CHECK(p->phases == std::vector<PassPhase>{PassPhase::step, PassPhase::geometry});
        std::size_t writes_of_u = 0;
        for (const FieldUse& u : p->uses)
            if (u.write && u.field == "u") {
                ++writes_of_u;
                CHECK(has(to_text(u.classes), "moving_wall"));
            }
        CHECK(writes_of_u == 1);

        CHECK(find_pass(b, "body_velocity") == nullptr);
        CHECK(u_writers(a) == u_writers(b) + 1);
    }
    SUBCASE("a second generated writer of u over moving_wall cells, unordered, is E_TWO_WRITERS naming the later module") {
        const ModuleRegistry reg = turbolbm_m17b::registry_with({&with.module, &second.module});
        const AssemblyError e = must_throw([&] { (void)program_access(reg, cfg_with({"m40.mover", "m40.second"})); });
        CHECK((e.code() == ErrorCode::E_TWO_WRITERS));
        CHECK(e.module() == "m40.second");
        CHECK(e.requirement() == "ARCH-35");
        CHECK(has(e.what(), "body_velocity"));
        CHECK(has(e.what(), "second_velocity"));
        CHECK(has(e.what(), "u"));
    }
    SUBCASE("negative controls: the same second pass is accepted when ordered, and when the first module has no pass") {
        {
            const ModuleRegistry reg = turbolbm_m17b::registry_with({&with.module, &second_ordered.module});
            CHECK_NOTHROW((void)program_access(reg, cfg_with({"m40.mover", "m40.second"})));
        }
        {
            const ModuleRegistry reg = turbolbm_m17b::registry_with({&without.module, &second.module});
            const ProgramAccess a = program_access(reg, cfg_with({"m40.mover_nopass", "m40.second"}));
            CHECK(find_pass(a, "second_velocity") != nullptr);
        }
    }
    SUBCASE("the real body.moving is the same pass") {
        ModuleRegistry reg;
        reg.load_tree(turbolbm_m08::modules_root());
        const ProgramAccess a = program_access(reg, cfg_with({"body.moving"}));
        const PassAccess* p = find_pass(a, "body_velocity");
        REQUIRE(p != nullptr);
        CHECK(p->module->name == "body.moving");
        const ProgramAccess plain = program_access(reg, cfg_with({}));
        CHECK(find_pass(plain, "body_velocity") == nullptr);
        CHECK(u_writers(a) == u_writers(plain) + 1);
    }
}

TEST_CASE("the tree unchanged: same modules and pass lists as before the change except the one new pass of body.moving") {
    ModuleRegistry reg;
    REQUIRE_NOTHROW(reg.load_tree(turbolbm_m08::modules_root()));

    std::vector<std::string> modules = {"body.moving", "boundary.equilibrium", "boundary.interpolated", "boundary.moving_wall", "boundary.open", "boundary.pressure", "boundary.sponge", "boundary.stg", "boundary.wall", "boundary.wall_density_local", "boundary.wall_function", "boundary.wet_face",
                                        "collision.cumulant", "collision.cumulant_d3q19", "collision.hrr", "collision.mrt.d2q9", "collision.mrt.d3q15", "collision.mrt.d3q19", "collision.rr", "collision.srt", "collision.trt", "force.static", "force.stg", "force.uniform",
                                        "lattice.d2q9", "lattice.d3q15", "lattice.d3q19", "lattice.d3q27", "observe.body_ids", "observe.force", "observe.health",
                                        "observe.probes", "observe.reduce", "observe.sums", "output.fields", "streaming.inplace", "streaming.two_array", "subgrid.nu_t",
                                        "subgrid.smagorinsky", "subgrid.wale", "particles", "particles.two_way", "free_surface", "free_surface.curvature", "thermal.d3q7", "thermal.d2q5", "thermal.outlet",
                                        "collision.srt_projected", "collision.trt_projected", "phasefield.d2q9", "phasefield.d3q19",
                                        "boundary.pf_equilibrium", "boundary.pf_outflow", "observe.force_wall"};
    std::sort(modules.begin(), modules.end());
    CHECK(reg.names() == modules);
    {
        std::vector<std::string> without = modules;
        without.erase(std::find(without.begin(), without.end(), "boundary.open"));
        CHECK(reg.names() != without);
    }

    std::map<std::string, std::vector<std::string>> passes;
    passes["streaming.inplace"] = {"wall_adjacent_tag", "prepare", "init"};
    passes["streaming.two_array"] = {"prepare", "init"};
    passes["body.moving"] = {"body_velocity"};
    passes["subgrid.wale"] = {"wale_nu"};
    passes["collision.hrr"] = {"reg_strain", "reg_strain"};
    passes["boundary.interpolated"] = {"reg_strain_ibb"};
    passes["boundary.wall_function"] = {"wm_stress", "wm_stress", "wm_layer"};
    passes["boundary.open"] = {"open_target", "open_target", "open_rebuild", "open_rebuild", "open_rebuild"};
    passes["particles"] = {"particle_step", "particle_lost"};
    passes["particles.two_way"] = {"spread_gather", "spread_scatter"};
    passes["phasefield.d2q9"] = {"pf_phi"};
    passes["phasefield.d3q19"] = {"pf_phi"};
    passes["boundary.pf_outflow"] = {"pf_outflow_copy", "pf_outflow"};
    passes["free_surface"] = {"kappa", "p0", "p0", "p2", "p3", "p4"};

    for (const std::string& name : modules) {
        INFO("module " << name);
        const Module* m = reg.find(name);
        REQUIRE(m != nullptr);
        std::vector<std::string> got;
        for (const PassDecl& p : m->passes) got.push_back(p.name);
        const auto it = passes.find(name);
        CHECK(got == (it == passes.end() ? std::vector<std::string>{} : it->second));
        for (const PassDecl& p : m->passes) CHECK(p.generator.has_value() == (name == "body.moving" || name == "boundary.open" || name == "boundary.interpolated" || name == "boundary.wall_function" || name == "subgrid.wale" || name == "collision.hrr" || name == "particles" || name == "particles.two_way" || (name == "boundary.pf_outflow" && p.name == "pf_outflow_copy") || (name == "free_surface" && p.name == "kappa") || name.rfind("streaming.", 0) == 0 && p.name.rfind("init_", 0) == 0));
        CHECK(m->lagrangian.empty() == (name != "particles"));
        for (const UseDecl& u : m->uses) {
            if (name == "particles") {
                CHECK(u.where == "box");
                CHECK(u.box == std::array<std::int32_t, 2>{-2, 2});
                CHECK((u.field == "u" || u.field == "celltype" || (u.by == std::vector<std::string>{"particle_lost"} && u.field.rfind("particles:", 0) == 0)));
            } else if (name == "particles.two_way" && u.by == std::vector<std::string>{"spread_scatter"}) {
                CHECK(u.where == "box");
                CHECK(u.box == std::array<std::int32_t, 2>{-2, 2});
                CHECK((u.field == "force_spread" || u.field == "celltype"));
            } else if (name == "particles.two_way") {
                CHECK(u.where == "box");
                CHECK(u.box == std::array<std::int32_t, 2>{-2, 1});
                CHECK((u.field == "particles:index" || u.field == "particles:offset" || u.field == "particles:id" || u.field == "particles:force" || u.field == "particles:active" || u.field == "particles:kind"));
            } else {
                CHECK(u.where != "box");
            }
        }
        if (name == "particles") {
            REQUIRE(m->passes.size() == 2);
            CHECK(*m->passes[0].generator == "particles");
            CHECK(*m->passes[1].generator == "particles");
            CHECK(m->uses.size() == 8);
        }
        if (name == "particles.two_way") {
            REQUIRE(m->passes.size() == 2);
            CHECK(*m->passes[0].generator == "particles");
            CHECK(*m->passes[1].generator == "particles");
            CHECK(m->uses.size() == 8);
        }
        for (const SetDecl& s : m->sets) CHECK(std::holds_alternative<double>(s.reference) == (name.rfind("thermal.", 0) != 0));
        for (const FieldDecl& f : m->fields) CHECK((f.kind != FieldKind::lagrangian));
    }

    const Module* b = reg.find("body.moving");
    REQUIRE(b != nullptr);
    CHECK(b->fields.size() == 1);
    CHECK(b->params.size() == 9);
    CHECK(b->uses.empty());
    CHECK(b->sets.empty());
    CHECK(b->fragments.empty());
    REQUIRE(b->passes.size() == 1);
    const PassDecl& p = b->passes[0];
    REQUIRE(p.generator.has_value());
    CHECK(*p.generator == "body.velocity");
    CHECK_FALSE(p.file.has_value());
    CHECK(p.domain == "entries(body_cells)");
    REQUIRE(p.reads.size() == 1);
    CHECK(p.reads[0].name == "body_cells");
    REQUIRE(p.writes.size() == 1);
    CHECK(p.writes[0].name == "u");
    CHECK(p.phases == std::vector<PassPhase>{PassPhase::step, PassPhase::geometry});
    CHECK(p.before == std::vector<std::string>{"fused"});
    CHECK(p.after.empty());

    const ProgramAccess plain = program_access(reg, cfg_with({}));
    for (const PassAccess& pa : plain.passes) CHECK(pa.name != "body_velocity");
}
