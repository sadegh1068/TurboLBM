#include "../modules/support.hpp"

#include <string>
#include <vector>

#include "../modules_core/modules_root.hpp"

using namespace turbolbm::model;
using turbolbm_test::contains;
using turbolbm_test::expect_error;
using turbolbm_test::manifests_dir;

TEST_CASE("manifest phase") {
    SUBCASE("phase parses, an absent key gives finalise") {
        const Module m = parse_manifest(manifests_dir() / "m12a" / "phase_ok" / "module.toml");
        REQUIRE(m.passes.size() == 4);
        CHECK(m.passes[0].name == "p_step");
        CHECK(m.passes[0].phases == std::vector<PassPhase>{PassPhase::step});
        CHECK(m.passes[1].name == "p_absent");
        CHECK(m.passes[1].phases == std::vector<PassPhase>{PassPhase::finalise});
        CHECK(m.passes[2].name == "p_all");
        CHECK(m.passes[2].phases == std::vector<PassPhase>{PassPhase::finalise, PassPhase::step, PassPhase::geometry});
        CHECK(m.passes[3].phases == std::vector<PassPhase>{PassPhase::geometry});
    }
    SUBCASE("a pass built in code defaults to finalise") {
        const PassDecl p;
        CHECK(p.phases == std::vector<PassPhase>{PassPhase::finalise});
    }
    SUBCASE("an empty list, an unknown value, a repeated value and a string are E_MANIFEST at the key") {
        for (const char* dir : {"phase_empty", "phase_often", "phase_repeat", "phase_string"}) {
            CAPTURE(dir);
            const auto err = expect_error([&] { parse_manifest(manifests_dir() / "m12a" / dir / "module.toml"); });
            CHECK((err.code() == ErrorCode::E_MANIFEST));
            CHECK(err.module() == std::string("bad.") + dir);
            CHECK(err.pos().line == 8);
            CHECK(contains(err.pos().file, "module.toml"));
            CHECK(contains(err.what(), "phase"));
        }
    }
    SUBCASE("the streaming manifest: the tag pass runs again after a geometry change, init only at finalisation") {
        const Module m = parse_manifest(turbolbm_m08::modules_root() / "streaming" / "inplace" / "module.toml");
        REQUIRE(m.passes.size() == 3);
        CHECK(m.passes[0].name == "wall_adjacent_tag");
        CHECK(m.passes[0].phases == std::vector<PassPhase>{PassPhase::finalise, PassPhase::geometry});
        CHECK(m.passes[1].name == "prepare");
        REQUIRE(m.passes[1].when.has_value());
        CHECK(*m.passes[1].when == "force:f");
        CHECK(m.passes[1].phases == std::vector<PassPhase>{PassPhase::finalise});
        CHECK(m.passes[2].name == "init");
        CHECK(m.passes[2].phases == std::vector<PassPhase>{PassPhase::finalise});
    }
    SUBCASE("no other module of the tree declares a phase") {
        ModuleRegistry reg;
        reg.load_tree(turbolbm_m08::modules_root());
        for (const std::string& n : reg.names()) {
            const Module* m = reg.find(n);
            REQUIRE(m != nullptr);
            if (n == "particles.two_way") {
                REQUIRE(m->passes.size() == 2);
                for (const PassDecl& p : m->passes) CHECK_MESSAGE((p.phases == std::vector<PassPhase>{PassPhase::step}), "pass " << p.name);
                continue;
            }
            if (n == "boundary.open") {
                REQUIRE(m->passes.size() == 5);
                for (const PassDecl& p : m->passes) CHECK_MESSAGE((p.phases == std::vector<PassPhase>{PassPhase::step}), "pass " << p.name);
                continue;
            }
            if (n == "subgrid.wale") {
                REQUIRE(m->passes.size() == 1);
                CHECK(m->passes[0].name == "wale_nu");
                CHECK(m->passes[0].phases == std::vector<PassPhase>{PassPhase::step});
                continue;
            }
            if (n == "collision.hrr") {
                REQUIRE(m->passes.size() == 2);
                for (const PassDecl& p : m->passes) {
                    CHECK(p.name == "reg_strain");
                    CHECK_MESSAGE((p.phases == std::vector<PassPhase>{PassPhase::step}), "pass " << p.name);
                }
                continue;
            }
            if (n == "streaming.inplace" || n == "body.moving" || n == "particles") continue;
            if (n == "free_surface") continue;
            if (n == "boundary.interpolated") {
                REQUIRE(m->passes.size() == 1);
                CHECK(m->passes[0].name == "reg_strain_ibb");
                CHECK(m->passes[0].phases == std::vector<PassPhase>{PassPhase::step});
                continue;
            }
            if (n == "boundary.wall_function") {
                REQUIRE(m->passes.size() == 3);
                for (const PassDecl& p : m->passes) CHECK_MESSAGE((p.phases == std::vector<PassPhase>{PassPhase::step}), "pass " << p.name);
                continue;
            }
            if (n == "boundary.pf_outflow") {
                REQUIRE(m->passes.size() == 2);
                for (const PassDecl& p : m->passes) CHECK_MESSAGE((p.phases == std::vector<PassPhase>{PassPhase::step}), "pass " << p.name);
                continue;
            }
            if (n == "phasefield.d2q9" || n == "phasefield.d3q19") {
                REQUIRE(m->passes.size() == 1);
                CHECK(m->passes[0].name == "pf_phi");
                CHECK(m->passes[0].phases == std::vector<PassPhase>{PassPhase::step});
                continue;
            }
            for (const PassDecl& p : m->passes) CHECK(p.phases == std::vector<PassPhase>{PassPhase::finalise});
        }
    }
    SUBCASE("free_surface: the pre-pass p0 runs in the step only") {
        ModuleRegistry reg;
        reg.load_tree(turbolbm_m08::modules_root());
        const Module* m = reg.find("free_surface");
        REQUIRE(m != nullptr);
        std::size_t rows = 0;
        for (const PassDecl& p : m->passes)
            if (p.name == "p0") {
                ++rows;
                CHECK_MESSAGE((p.phases == std::vector<PassPhase>{PassPhase::step}), "row " << rows << " of p0 (when = " << (p.when ? *p.when : std::string("none")) << ")");
            }
        CHECK(rows == 2);
    }
}
