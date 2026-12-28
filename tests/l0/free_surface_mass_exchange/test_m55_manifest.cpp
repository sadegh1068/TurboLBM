#include <algorithm>

#include "m55_support.hpp"

using namespace turbolbm_m55l0;

TEST_CASE("P0 manifest: the pass p0 runs before the fused pass on managed F and I cells, in the step phase") {
    const md::Module& m = fs_module();
    const md::PassDecl* p = find_pass(m, "p0");
    REQUIRE(p != nullptr);
    REQUIRE(p->file.has_value());
    CHECK(*p->file == "fs_p0.clh");
    const std::string dom = squeeze(p->domain);
    CHECK_MESSAGE((dom == "cells(phase:F|phase:I)" || dom == "cells(phase:I|phase:F)"), "domain " << p->domain);
    CHECK((std::find(p->before.begin(), p->before.end(), "fused") != p->before.end()));
    CHECK(p->after.empty());
    REQUIRE(p->phases.size() == 1);
    CHECK((p->phases[0] == md::PassPhase::step));
    CHECK_FALSE(p->order_independent);
    CHECK_FALSE(p->generator.has_value());
    [&](const auto& pd) {
        if constexpr (requires { pd.write_in_from; }) {
            REQUIRE(pd.write_in_from.has_value());
            CHECK_MESSAGE(squeeze(*pd.write_in_from) == "phase:G", "write_in_from " << *pd.write_in_from);
        } else {
            FAIL("PassDecl has no member write_in_from (key `write_in_from`)");
        }
    }(*p);
}

TEST_CASE("the key pins_writing does not exist: no pass of the module has it and the parser refuses it as an unknown key") {
    const std::string head = "[module]\nname = \"m55.pins\"\n\n[[pass]]\nname   = \"x\"\ndomain = \"cells\"\nfile   = \"x.clh\"\nphase  = [\"step\"]\n";
    const turbolbm_m51c::Files files = {{"x.clh", "// x\n"}};
    SUBCASE("twin: the pass without the key parses") {
        CHECK_NOTHROW(ParsedModule(head, files));
    }
    SUBCASE("the key is refused with E_MANIFEST and the message names it") {
        bool refused = false;
        try {
            ParsedModule p(head + "pins_writing = true\n", files);
        } catch (const md::AssemblyError& e) {
            refused = true;
            CHECK((e.code() == md::ErrorCode::E_MANIFEST));
            CHECK(has(e.what(), "pins_writing"));
        }
        CHECK_MESSAGE(refused, "a manifest with `pins_writing = true` was accepted");
    }
    SUBCASE("the module.toml of free_surface does not contain the key") {
        const std::string text = read_all(modules_dir() / "free_surface" / "module.toml");
        CHECK_FALSE(has(text, "pins_writing"));
    }
}

TEST_CASE("table, row P0: reads (own cell and neighbours by group) and writes (m and the own load slots) as declared") {
    const md::Module& m = fs_module();
    const md::PassDecl* p = find_pass(m, "p0");
    REQUIRE(p != nullptr);
    const std::set<std::string> reads = texts(p->reads), writes = texts(p->writes);
    CHECK_MESSAGE(contains_all(reads, {"celltype:phase", "celltype:kind", "fill_level", "mass", "excess_mass", "f:incoming", "f:outgoing", "P.sigma", "P.velocity_clamp"}), "reads: " << join(reads));
    for (const char* never : {"rho", "u", "celltype:mark", "P.mark_epsilon", "celltype"}) CHECK_MESSAGE(reads.count(never) == 0, "P0 must not declare a read of " << never);
    CHECK_MESSAGE(writes == (std::set<std::string>{"mass", "f:incoming"}), "writes: " << join(writes));
    const std::vector<const md::UseDecl*> u = uses_by(m, "p0");
    const md::UseDecl* ph = use_of(u, "celltype", "phase");
    const md::UseDecl* kd = use_of(u, "celltype", "kind");
    const md::UseDecl* fl = use_of(u, "fill_level", "");
    const md::UseDecl* ex = use_of(u, "excess_mass", "");
    REQUIRE(ph != nullptr);
    REQUIRE(kd != nullptr);
    REQUIRE(fl != nullptr);
    REQUIRE(ex != nullptr);
    for (const md::UseDecl* x : {ph, ex}) CHECK(x->where == "full");
    for (const md::UseDecl* x : {kd, fl}) CHECK(x->where == "lattice(f)");
    const std::vector<const md::UseDecl*> uk = uses_by(m, "kappa");
    for (const char* f : {"celltype", "fill_level"}) {
        const md::UseDecl* x = use_of(uk, f, std::string(f) == "celltype" ? "kind" : "");
        REQUIRE(x != nullptr);
        CHECK(x->where == "full");
    }
    CHECK(use_of(u, "mass", "") == nullptr);
    CHECK(use_of(u, "celltype", "mark") == nullptr);
    CHECK(use_of(u, "rho", "") == nullptr);
    CHECK(use_of(u, "f", "") == nullptr);
}

TEST_CASE("table, row P1: the fragment fs_mark (stage outgoing, writing flavour only) reads phase and kind at N_q, writes the group mark through celltype_out") {
    const md::Module& m = fs_module();
    const md::FragmentDecl* f = find_fragment(m, "fs_mark.clh");
    REQUIRE(f != nullptr);
    CHECK((f->stage == md::Stage::outgoing));
    CHECK(f->flavours[static_cast<std::size_t>(md::Flavour::writing)]);
    CHECK_FALSE(f->flavours[static_cast<std::size_t>(md::Flavour::lean)]);
    CHECK_FALSE(f->flavours[static_cast<std::size_t>(md::Flavour::moments_only)]);
    const std::set<std::string> reads = texts(f->reads), writes = texts(f->writes);
    CHECK_MESSAGE(contains_all(reads, {"celltype:phase", "celltype:kind", "mass", "f.rho", "P.mark_epsilon"}), "reads: " << join(reads));
    CHECK_MESSAGE(writes == (std::set<std::string>{"celltype_out:mark"}), "writes: " << join(writes));
    CHECK(reads.count("rho") == 0);
    const std::vector<const md::UseDecl*> u = uses_by(m, "free_surface/fs_mark");
    const md::UseDecl* ph = use_of(u, "celltype", "phase");
    const md::UseDecl* kd = use_of(u, "celltype", "kind");
    REQUIRE(ph != nullptr);
    REQUIRE(kd != nullptr);
    CHECK(ph->where == "full");
    CHECK(kd->where == "full");
    CHECK(use_of(u, "celltype", "mark") == nullptr);
}

TEST_CASE("the limiter fragment fs_clamp acts in stage velocity of set f in every flavour (moments-only included), reads and writes f.u, reads P.velocity_clamp") {
    const md::Module& m = fs_module();
    const md::FragmentDecl* f = find_fragment(m, "fs_clamp.clh");
    REQUIRE(f != nullptr);
    CHECK((f->stage == md::Stage::velocity));
    CHECK(f->set == "f");
    for (const md::Flavour fl : {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only}) CHECK(f->flavours[static_cast<std::size_t>(fl)]);
    const std::set<std::string> reads = texts(f->reads), writes = texts(f->writes);
    CHECK_MESSAGE(contains_all(reads, {"f.u", "P.velocity_clamp"}), "reads: " << join(reads));
    CHECK_MESSAGE(writes == (std::set<std::string>{"f.u"}), "writes: " << join(writes));
}

TEST_CASE("[[library]]: the plic, curvature and reconstruction libraries are declared in dependency order and exist as files") {
    const md::Module& m = fs_module();
    std::vector<std::string> files;
    for (const md::LibraryDecl& l : m.libraries) files.push_back(l.file);
    REQUIRE(files.size() == 3);
    CHECK(files == (std::vector<std::string>{"fs_plic.clh", "fs_curv.clh", "fs_recon.clh"}));
    for (const std::string& f : files) CHECK_MESSAGE(m.fragment_text.count(f) == 1, f << " is not loaded");
    const std::string recon = m.fragment_text.count("fs_recon.clh") != 0 ? m.fragment_text.at("fs_recon.clh") : std::string();
    CHECK(has(recon, "fs_gas_pressure"));
    CHECK(count_of(recon, "__kernel") + count_of(recon, "KERNEL void") == 0);
    CHECK(m.fragment_text.count("fs_p0.clh") == 1);
    CHECK(m.fragment_text.count("fs_mark.clh") == 1);
    CHECK(m.fragment_text.count("fs_clamp.clh") == 1);
}

TEST_CASE("the model with p0, fs_mark and fs_clamp assembles: declared access equals the text and the race check accepts") {
    const Outcome o = assemble_reg(real_registry(), fs_config());
    CHECK_MESSAGE(o.accepted, what_of(o));
    if (!o.accepted) return;
    CHECK(turbolbm_m51c::find_kernel(o.ps, "mp_free_surface_p0") != nullptr);
}

TEST_CASE("the module free_surface requires force.uniform: P0 reads P.body_force, so a model without it is refused") {
    const md::Module& m = fs_module();
    CHECK_MESSAGE((std::find(m.requires_.begin(), m.requires_.end(), "force.uniform") != m.requires_.end()), "requires: " << join(std::set<std::string>(m.requires_.begin(), m.requires_.end())));
    md::ModelConfig cfg = fs_config();
    const auto at = std::find(cfg.modules.begin(), cfg.modules.end(), "force.uniform");
    REQUIRE(at != cfg.modules.end());
    cfg.modules.erase(at);
    const Outcome o = assemble_reg(real_registry(), cfg);
    CHECK_FALSE(o.accepted);
    REQUIRE_MESSAGE(o.error.has_value(), "not an AssemblyError: " << o.other);
    CHECK((o.error->code() == md::ErrorCode::E_REQUIRES));
    CHECK(o.error->requirement() == "ARCH-28");
    CHECK(o.error->module() == "free_surface");
    CHECK(turbolbm_m51c::has(o.error->what(), "force.uniform"));
    CHECK(turbolbm_m51c::has(o.error->what(), "free_surface"));
}
