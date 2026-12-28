#include <ostream>

#include <doctest/doctest.h>

#include <fstream>

#include "model/program/reg_checks.hpp"
#include "rgl_1_rig.hpp"
#include "sim/case/case.hpp"

using namespace turbolbm_rgl1;

namespace {

ol::Options with_storage(const char* collision, const char* storage) {
    ol::Options o = options({16, 12, 4}, "D3Q19", collision);
    o.storage = storage;
    return o;
}

}

TEST_CASE("storage (C++): RR and HRR with f16s and f16c are refused naming their requirement codes; f32 is accepted; SRT, TRT and MRT with f16s are accepted") {
    for (const char* kind : {"RR", "HRR"}) {
        for (const char* storage : {"f16s", "f16c"}) {
            const Outcome r = build(with_storage(kind, storage));
            check_refused(r, "REG-13", std::string(kind) + " with " + storage);
            CHECK_MESSAGE(contains(r.message, storage), r.message);
            CHECK_MESSAGE(contains(r.message, "stochastic rounding"), r.message);
            CHECK_MESSAGE(contains(r.message, "use f32"), r.message);
        }
        check_accepted(build(with_storage(kind, "f32")), std::string(kind) + " with f32");
        for (const char* storage : {"f16s_sr", "f16c_sr"}) check_accepted(build(with_storage(kind, storage)), std::string(kind) + " with " + storage + "");
    }
    for (const char* kind : {"SRT", "TRT", "MRT"}) check_accepted(build(with_storage(kind, "f16s")), std::string(kind) + " with f16s (control)");
    check_accepted(build(with_storage("SRT", "f16c")), "SRT with f16c (control)");
}

TEST_CASE("storage (model level): check_reg_model refuses a configuration whose population storage is f16s or f16c with RR or HRR, naming its requirement code; SRT is accepted") {
    for (const char* kind : {"RR", "HRR"}) {
        ol::Simulation sim(with_storage(kind, "f32"));
        turbolbm::model::ModelConfig cfg = config_of(sim);
        CHECK_NOTHROW(turbolbm::model::check_reg_model(cfg));
        for (const turbolbm::model::Elem e : {turbolbm::model::Elem::f16s, turbolbm::model::Elem::f16c}) {
            cfg.storage["f"] = e;
            try {
                turbolbm::model::check_reg_model(cfg);
                FAIL("check_reg_model accepted 16-bit population storage with a regularised collision");
            } catch (const std::exception& ex) {
                CHECK_MESSAGE(contains(ex.what(), "REG-13"), ex.what());
            }
            cfg.stochastic_rounding = true;
            CHECK_NOTHROW(turbolbm::model::check_reg_model(cfg));
            cfg.stochastic_rounding = false;
        }
    }
    ol::Simulation srt(with_storage("SRT", "f16s"));
    CHECK_NOTHROW(turbolbm::model::check_reg_model(config_of(srt)));
}

TEST_CASE("storage (case file): kind = RR or HRR with storage = f16s or f16c is refused naming its requirement code; f32 and SRT with f16s are accepted") {
    namespace cs = turbolbm::sim::cases;
    const fs::path dir = out_dir("reg_storage_case_file");
    const auto outcome = [&](const std::string& name, const char* kind, const char* storage) {
        const fs::path p = dir / name;
        {
            std::ofstream out(p, std::ios::binary);
            REQUIRE(out.good());
            out << "[simulation]\nshape = [16, 12, 4]\nlattice = \"D3Q19\"\nstorage = \"" << storage << "\"\ndevices = \"auto\"\nsteps = 2\n\n[simulation.collision]\nviscosity = 0.05\nkind = \"" << kind << "\"\n";
        }
        Outcome r;
        try {
            auto loaded = cs::load_case(p, turbolbm_test::test_devices());
            loaded.first.finalize();
        } catch (const std::exception& e) {
            r.thrown = true;
            r.message = e.what();
        }
        return r;
    };
    for (const char* kind : {"RR", "HRR"}) {
        check_refused(outcome(std::string(kind) + "_f16s.toml", kind, "f16s"), "REG-13", std::string("case file ") + kind + " f16s");
        check_refused(outcome(std::string(kind) + "_f16c.toml", kind, "f16c"), "REG-13", std::string("case file ") + kind + " f16c");
        check_accepted(outcome(std::string(kind) + "_f32.toml", kind, "f32"), std::string("case file ") + kind + " f32");
        check_accepted(outcome(std::string(kind) + "_f16s_sr.toml", kind, "f16s_sr"), std::string("case file ") + kind + " f16s_sr");
    }
    check_accepted(outcome("SRT_f16s.toml", "SRT", "f16s"), "case file SRT f16s (control)");
}
