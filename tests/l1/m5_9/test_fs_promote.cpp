#include <fstream>
#include <iterator>

#include "case_rig.hpp"
#include "m59_rig.hpp"

using namespace turbolbm_m59;
namespace oc = turbolbm_case;
namespace cs = turbolbm::sim::cases;

namespace {

World box8() {
    World w;
    w.shape = {8, 8, 8};
    w.all_periodic = true;
    w.gravity = false;
    w.sigma = 0.0;
    w.declare_fill = false;
    return w;
}

ol::Simulation make_with(const World& w, const char* repair) {
    ol::Options o = options_of(w);
    if (repair != nullptr) o.free_surface->init_repair = repair;
    ol::Simulation s(o);
    declare(s, w);
    return s;
}

std::string joined(const std::vector<std::string>& v) {
    std::string t;
    for (const auto& x : v) t += x + "\n";
    return t;
}

}

TEST_CASE("thin structures through the front end (promote)") {
    struct Row {
        const char* name;
        const char* expr;
        bool walls;
        double input, added, sum0, sum2, tol;
        int warning_count;
    };
    const Row rows[] = {
        {"film h = 1", "(z==3)", false, 64.0, 64.0, 128.0, 128.0, 1e-4, 0},
        {"film h = 2", "(z>=3)*(z<=4)", false, 128.0, 64.0, 192.0, 192.0, 1e-4, 0},
        {"film h = 3", "(z>=3)*(z<=5)", false, 192.0, 64.0, 256.0, 256.0, 1e-4, 0},
        {"interface cell phi = 0.5", "0.5*(x==3)*(y==3)*(z==3)", false, 0.5, 0.0, 0.5, 0.0, 1e-4, 1},
        {"fluid cell", "(x==3)*(y==3)*(z==3)", false, 1.0, 9.0, 10.0, 10.0, 1e-4, 0},
        {"drop on wall", "min(max(0.5 - (sqrt((x-3.5)**2 + (y-3.5)**2 + (z-1.5)**2) - 2.6), 0), 1)", true, 59.32, 0.0, 59.32, 59.32, 5e-3, 0},
    };
    const fs::path dir = out_dir("fs_promote_11_8");
    std::ofstream csv(dir / "table.csv");
    csv << "case,added_expected,added,sum0_expected,sum0,sum2_expected,sum2,mtot0,mtot2,warning_count\n";
    for (const Row& r : rows) {
        CAPTURE(r.name);
        World w = box8();
        w.all_periodic = !r.walls;
        ol::Simulation s = make_with(w, "promote");
        s.init("fill_level", r.expr);
        const Mass m0 = mass_of(s);
        const std::string warn = joined(s.warnings());
        if (r.warning_count > 0) {
            CHECK_MESSAGE(has(warn, std::to_string(r.warning_count) + " interface cell"), warn);
            CHECK_MESSAGE(has(warn, "(3, 3, 3) to (3, 3, 3)"), warn);
        } else {
            CHECK_MESSAGE(!has(warn, "no fluid neighbour"), warn);
        }
        if (r.added > 0.0) {
            CHECK_MESSAGE(has(warn, "init_repair = promote: " + std::to_string(static_cast<int>(2 * r.added)) + " gas cell(s)"), warn);
            CHECK_MESSAGE(has(warn, "added mass " + std::to_string(r.added)), warn);
        } else {
            CHECK_MESSAGE(!has(warn, "init_repair = promote"), warn);
        }
        const double added = m0.fluid_mass - r.input;
        CHECK_MESSAGE(std::fabs(added - r.added) <= r.tol, "added mass " << added);
        CHECK_MESSAGE(std::fabs(m0.fluid_mass - r.sum0) <= r.tol, "time 0: " << m0.fluid_mass);
        s.run(2);
        const Mass m2 = mass_of(s);
        CHECK_MESSAGE(std::fabs(m2.fluid_mass - r.sum2) <= r.tol, "time 2: " << m2.fluid_mass);
        CHECK_MESSAGE(std::fabs(m2.mass - m0.mass) <= 1e-4, "M_tot unchanged: " << m0.mass << " -> " << m2.mass);
        csv << '"' << r.name << '"' << ',' << r.added << ',' << added << ',' << r.sum0 << ',' << m0.fluid_mass << ',' << r.sum2 << ',' << m2.fluid_mass << ',' << m0.mass << ',' << m2.mass << ',' << r.warning_count
            << '\n';
    }
}

TEST_CASE("the default init_repair is demote, byte for byte") {
    CHECK(ol::FreeSurface{}.init_repair == "demote");
    for (const char* expr : {"(z>=3)*(z<=4)", "(x==3)*(y==3)*(z==3)"}) {
        CAPTURE(expr);
        ol::Simulation a = make_with(box8(), nullptr), b = make_with(box8(), "demote"), c = make_with(box8(), "promote");
        for (ol::Simulation* s : {&a, &b, &c}) s->init("fill_level", expr);
        const Snap sa = snap(a), sb = snap(b), sc = snap(c);
        CHECK(same(sa, sb));
        CHECK(turbolbm_api::same_bytes(sa.phase, sb.phase));
        CHECK(turbolbm_api::same_bytes(a.field_host("rho").bytes, b.field_host("rho").bytes));
        CHECK_FALSE(same(sa, sc));
        CHECK(joined(a.warnings()) == joined(b.warnings()));
        CHECK_FALSE(has(joined(b.warnings()), "init_repair"));
        CHECK(has(joined(c.warnings()), "init_repair = promote"));
    }
}

TEST_CASE("promote on 2 blocks equals 1 block") {
    for (const char* expr : {"(x==3)*(y==3)*(z==3)", "(z==3)"}) {
        CAPTURE(expr);
        World w1 = box8(), w2 = box8();
        w2.blocks = {2, 1, 1};
        ol::Simulation a = make_with(w1, "promote"), b = make_with(w2, "promote");
        a.init("fill_level", expr);
        b.init("fill_level", expr);
        const Snap sa = snap(a), sb = snap(b);
        CHECK(same(sa, sb));
        CHECK(turbolbm_api::same_bytes(sa.phase, sb.phase));
        CHECK(turbolbm_api::same_bytes(a.field_host("rho").bytes, b.field_host("rho").bytes));
        CHECK(turbolbm_api::same_bytes(a.field_host("u").bytes, b.field_host("u").bytes));
        CHECK(std::fabs(mass_of(a).mass - mass_of(b).mass) <= 1e-6);
        CHECK_MESSAGE(has(joined(b.warnings()), "init_repair = promote"), joined(b.warnings()));
    }
}

TEST_CASE("init_repair accepts demote and promote and refuses anything else") {
    for (const char* bad : {"promotx", "", "Promote", "none"}) {
        CAPTURE(bad);
        ol::Simulation s = make_with(box8(), bad);
        s.init("fill_level", "(z==3)");
        const auto t = catch_error([&] { (void)mass_of(s); });
        REQUIRE(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::Configuration);
        CHECK_MESSAGE(has(t.message, "init_repair"), t.message);
        CHECK_MESSAGE(has(t.message, "FS-4"), t.message);
    }
    for (const char* good : {"demote", "promote"}) {
        CAPTURE(good);
        ol::Simulation s = make_with(box8(), good);
        s.init("fill_level", "(z>=3)*(z<=5)");
        const auto t = catch_error([&] { (void)mass_of(s); });
        CHECK_MESSAGE(!t.thrown, t.message);
    }
}

TEST_CASE("the case-file key init_repair selects the repair" * doctest::skip(turbolbm_test::no_cpu())) {
    std::string text = oc::replace_all(oc::replace_all(oc::read_text(oc::data_dir() / "m5_9_drop_on_wall.toml"), "\r", ""), "@MODULES@", (fs::path(TURBOLBM_SOURCE_DIR) / "modules").generic_string());
    const std::string drop = "min(max(0.5 - (sqrt((x-3.5)**2 + (y-3.5)**2 + (z-1.5)**2) - 2.6), 0), 1)";
    REQUIRE(has(text, drop));
    text = oc::replace_all(text, drop, "(z==3)");
    struct Variant {
        const char* name;
        const char* line;
        double fluid0;
    };
    for (const Variant& v : {Variant{"no key", "", 64.0}, Variant{"demote", "init_repair = \"demote\"\n", 64.0}, Variant{"promote", "init_repair = \"promote\"\n", 128.0}}) {
        CAPTURE(v.name);
        const fs::path d = out_dir(std::string("fs_promote_case_") + (v.line[0] == 0 ? "none" : v.name));
        oc::write_text(d / "case.toml", oc::replace_all(text, "sigma = 0.0\n", std::string("sigma = 0.0\n") + v.line));
        auto loaded = cs::load_case(d / "case.toml");
        const Mass m0 = mass_of(loaded.first);
        CHECK_MESSAGE(std::fabs(m0.fluid_mass - v.fluid0) <= 1e-4, "time 0: " << m0.fluid_mass);
    }
}

TEST_CASE("checkpoint and restart with init_repair = promote") {
    const auto bytes_hold = [](const fs::path& root, const std::string& text) {
        for (const auto& e : fs::recursive_directory_iterator(root)) {
            if (!e.is_regular_file()) continue;
            std::ifstream f(e.path(), std::ios::binary);
            const std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            if (all.find(text) != std::string::npos) return true;
        }
        return false;
    };
    for (const char* repair : {"promote", "demote"}) {
        CAPTURE(repair);
        const fs::path root = out_dir(std::string("fs_promote_ckpt_") + repair);
        ol::Simulation a = make_with(box8(), repair);
        a.init("fill_level", "(x==3)*(y==3)*(z==3)");
        a.checkpoint(root.string(), 1000000);
        a.run(2);
        a.write_checkpoint();
        const Snap sa = snap(a);
        CHECK(bytes_hold(root, "init_repair") == (std::string(repair) == "promote"));
        ol::Simulation r = ol::Simulation::restart(root);
        CHECK(same(snap(r), sa));
        a.run(2);
        r.run(2);
        CHECK(same(snap(r), snap(a)));
        CHECK(std::fabs(mass_of(r).fluid_mass - (std::string(repair) == "promote" ? 10.0 : 0.0)) <= 1e-4);
    }
}
