#include <regex>

#include "case_rig.hpp"
#include "m59_rig.hpp"

using namespace turbolbm_m59;
namespace oc = turbolbm_case;
namespace cs = turbolbm::sim::cases;

namespace {

fs::path scratch(const std::string& name) { return out_dir(name); }

std::string keys_text() {
    std::string t = oc::read_text(oc::data_dir() / "m5_9_free_surface_keys.toml");
    t = oc::replace_all(t, "\r", "");
    return oc::replace_all(t, "@MODULES@", (fs::path(TURBOLBM_SOURCE_DIR) / "modules").generic_string());
}

oc::Child run_case(const fs::path& dir, const std::string& file_text, const std::vector<std::wstring>& extra = {}) {
    oc::write_text(dir / "case.toml", file_text);
    std::vector<std::wstring> args{(dir / "case.toml").wstring()};
    for (const auto& e : extra) args.push_back(e);
    return oc::run_runner(args, dir, dir / "log");
}

struct KeyLine {
    std::size_t line = 0;
    std::string ctx, key, value;
};

std::vector<KeyLine> walk(const std::vector<std::string>& lines) {
    static const std::regex head(R"(^\s*\[\[?([A-Za-z0-9_.]+)\]\]?\s*$)");
    static const std::regex keyl(R"(^\s*([A-Za-z0-9_]+)\s*=\s*(.*?)\s*$)");
    std::vector<KeyLine> v;
    std::string ctx;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        std::smatch m;
        if (std::regex_match(lines[i], m, head)) {
            ctx = m[1].str();
            continue;
        }
        if (std::regex_match(lines[i], m, keyl)) v.push_back({i, ctx, m[1].str(), m[2].str()});
    }
    return v;
}

bool is_fs_key(const KeyLine& k) {
    if (k.ctx == "fill" || k.ctx == "fill.with") return true;
    return k.ctx == "simulation.modules" && (k.key == "sigma" || k.key == "mark_epsilon" || k.key == "velocity_clamp" || k.key == "curvature" || k.key == "init_repair");
}

void check_refusal(const turbolbm_api::Thrown& t, const std::string& what, const std::string& path, std::size_t line) {
    INFO(what);
    REQUIRE_MESSAGE(t.thrown, "accepted: " << what);
    CHECK(t.kind == turbolbm::ErrorKind::Configuration);
    CHECK_MESSAGE(has(t.message, "mut.toml"), "message without the file name: " << t.message);
    CHECK_MESSAGE(has(t.message, path), "message without the key path '" << path << "': " << t.message);
    CHECK_MESSAGE(has(t.message, "line " + std::to_string(line)), "message without 'line " << line << "': " << t.message);
}

turbolbm_api::Thrown load_text(const fs::path& dir, const std::string& text) {
    oc::write_text(dir / "mut.toml", text);
    return catch_error([&] { (void)cs::load_case(dir / "mut.toml"); });
}

}

TEST_CASE("H8 the schema lists the free-surface keys") {
    const auto& keys = cs::schema_keys();
    const std::set<std::string> have(keys.begin(), keys.end());
    for (const char* k : {"simulation.modules.sigma", "simulation.modules.mark_epsilon", "simulation.modules.velocity_clamp", "simulation.modules.curvature", "simulation.modules.init_repair", "fill.shape", "fill.center", "fill.radius", "fill.lo", "fill.hi",
                          "fill.op", "fill.si", "fill.with", "fill.with.shape", "fill.with.center", "fill.with.radius", "fill.with.lo", "fill.with.hi", "fill.with.op"})
        CHECK_MESSAGE(have.count(k) == 1, "schema key " << k);
}

TEST_CASE("H8 every free-surface key: accepted, misspelt and mistyped keys refused") {
    const fs::path d = scratch("m59_case_keys");
    const std::vector<std::string> lines = oc::split_lines(keys_text());
    oc::write_text(d / "ok.toml", oc::join_lines(lines));
    const auto ok = catch_error([&] { (void)cs::load_case(d / "ok.toml"); });
    CHECK_MESSAGE(!ok.thrown, "control: " << ok.message);
    const std::vector<KeyLine> keys = walk(lines);
    std::size_t n = 0;
    for (const KeyLine& k : keys) {
        if (!is_fs_key(k)) continue;
        ++n;
        {
            std::vector<std::string> m = lines;
            m[k.line].insert(m[k.line].rfind(k.key) + k.key.size(), "x");
            check_refusal(load_text(d, oc::join_lines(m)), "misspelt " + k.ctx + "." + k.key, k.ctx + "." + k.key + "x", k.line + 1);
        }
        {
            std::vector<std::string> m = lines;
            m[k.line] = k.key + " = " + (k.value.front() == '"' ? std::string("{ zzz = 1 }") : std::string("\"zzz\""));
            check_refusal(load_text(d, oc::join_lines(m)), "mistyped " + k.ctx + "." + k.key, k.ctx + "." + k.key, k.line + 1);
        }
    }
    CHECK_MESSAGE(n >= 12, "free-surface key lines found in the data file: " << n);
    for (const KeyLine& k : keys)
        if (k.ctx == "simulation.modules" && k.key == "kind" && k.value == "\"FreeSurface\"") {
            std::vector<std::string> m = lines;
            m[k.line] = "kind = \"FreeSurfacex\"";
            const auto t = load_text(d, oc::join_lines(m));
            check_refusal(t, "unknown module kind", "simulation.modules.kind", k.line + 1);
            CHECK_MESSAGE(has(t.message, "FreeSurfacex"), t.message);
        }
    for (const KeyLine& k : keys)
        if (k.ctx == "simulation.modules" && k.key == "init_repair") {
            std::vector<std::string> m = lines;
            m[k.line] = "init_repair = \"promotx\"";
            const auto t = load_text(d, oc::join_lines(m));
            check_refusal(t, "init_repair value", "simulation.modules.init_repair", k.line + 1);
            CHECK_MESSAGE(has(t.message, "promotx"), t.message);
            m[k.line] = "init_repair = \"promote\"";
            const auto ok2 = load_text(d, oc::join_lines(m));
            CHECK_MESSAGE(!ok2.thrown, "init_repair = promote: " << ok2.message);
        }
}

TEST_CASE("H8 value refusals name the key path" * doctest::skip(turbolbm_test::no_cpu())) {
    const fs::path d = scratch("m59_case_values");
    const std::string base = oc::join_lines(oc::split_lines(keys_text()));
    const auto edit = [&](const std::string& from, const std::string& to) {
        const std::size_t at = base.find(from);
        REQUIRE_MESSAGE(at != std::string::npos, "the data file has no text '" << from << "'");
        std::string t = base;
        t.replace(at, from.size(), to);
        return t;
    };
    {
        const auto t = load_text(d, edit("shape = \"Sphere\"\n", "shape = \"Spherex\"\n"));
        REQUIRE(t.thrown);
        CHECK_MESSAGE(has(t.message, "fill.shape"), t.message);
        CHECK(has(t.message, "Spherex"));
    }
    {
        const auto t = load_text(d, edit("radius = 3.5\n", ""));
        REQUIRE(t.thrown);
        CHECK_MESSAGE((has(t.message, "fill.radius") || has(t.message, "radius")), t.message);
    }
    for (const char* bad : {"sigma = 0.2\n", "sigma = -0.01\n", "mark_epsilon = 0.5\n", "velocity_clamp = 0.0\n"}) {
        const std::string key = std::string(bad).substr(0, std::string(bad).find(' '));
        const std::string from = key == "sigma" ? "sigma = 0.01\n" : key == "mark_epsilon" ? "mark_epsilon = 0.01\n" : "velocity_clamp = 0.57735027\n";
        oc::write_text(d / "mut.toml", edit(from, bad));
        const auto t = catch_error([&] {
            auto l = cs::load_case(d / "mut.toml");
            l.first.finalize();
        });
        REQUIRE_MESSAGE(t.thrown, bad);
        CHECK_MESSAGE(has(t.message, key), bad << ": " << t.message);
    }
}

TEST_CASE("H8 case file equals the C++ API" * doctest::skip(turbolbm_test::no_cpu())) {
    const fs::path d = scratch("m59_case_vs_api");
    oc::write_text(d / "case.toml", keys_text());
    auto l = cs::load_case(d / "case.toml");
    ol::Simulation& c = l.first;
    REQUIRE(l.second.steps == 4);
    c.run(4);
    World w;
    w.curvature = true;
    ol::Options o = options_of(w);
    o.devices = turbolbm_test::test_devices(true);
    ol::Simulation a(o);
    declare(a, w);
    a.run(4);
    CHECK(same(snap(c), snap(a)));
    CHECK(turbolbm_api::same_bytes(c.field_host("curvature").bytes, a.field_host("curvature").bytes));
    const Mass mc = mass_of(c), ma = mass_of(a);
    CHECK(bits(mc.mass) == bits(ma.mass));
    CHECK(mc.n_i == ma.n_i);
}

TEST_CASE("H8 turbolbm-run on the drop-on-wall case writes readable output" * doctest::skip(turbolbm_test::no_cpu())) {
    const fs::path d = scratch("m59_case_run");
    std::string text = oc::read_text(oc::data_dir() / "m5_9_drop_on_wall.toml");
    text = oc::replace_all(text, "\r", "");
    text = oc::replace_all(text, "@MODULES@", (fs::path(TURBOLBM_SOURCE_DIR) / "modules").generic_string());
    const oc::Child r = run_case(d, text);
    REQUIRE_MESSAGE(r.code == 0, "turbolbm-run exit " << r.code << ": " << r.err);
    const auto files = turbolbm_api::vtkhdf_files(d / "out");
    REQUIRE(files.size() == 2);
    CHECK(files.count(0) == 0);
    for (std::uint64_t step : {1, 2}) {
        REQUIRE_MESSAGE(files.count(step) == 1, "output of step " << step);
        turbolbm_api::H5 h(files.at(step));
        CHECK(h.dims("/VTKHDF/PointData/fill_level") == std::vector<hsize_t>{8, 8, 8});
        CHECK(h.dims("/VTKHDF/PointData/rho") == std::vector<hsize_t>{8, 8, 8});
        CHECK(h.dims("/VTKHDF/PointData/u") == std::vector<hsize_t>{8, 8, 8, 3});
        const auto phi = h.floats("/VTKHDF/PointData/fill_level"), rho = h.floats("/VTKHDF/PointData/rho"), u = h.floats("/VTKHDF/PointData/u");
        double sum = 0.0, urms = 0.0, rdev = 0.0;
        for (std::size_t k = 1; k + 1 < 8; ++k)
            for (std::size_t n = 0; n < 64; ++n) {
                const std::size_t c = k * 64 + n;
                sum += phi[c];
                if (phi[c] > 0.0f) {
                    for (int a = 0; a < 3; ++a) urms = std::fmax(urms, std::fabs(u[3 * c + a]));
                    rdev = std::fmax(rdev, std::fabs(rho[c] - 1.0f));
                }
            }
        CHECK_MESSAGE(std::fabs(sum - 59.32) <= 0.01, "step " << step << ": sum of phi = " << sum);
        CHECK_MESSAGE(urms <= 1e-6, "step " << step << ": max |u| in the liquid " << urms);
        CHECK_MESSAGE(rdev <= 1e-6, "step " << step << ": max |rho - 1| in the liquid " << rdev);
    }
    const fs::path d2 = scratch("m59_case_run_empty");
    const oc::Child r2 = run_case(d2, oc::replace_all(text, "expression = \"min(max(0.5 - (sqrt((x-3.5)**2 + (y-3.5)**2 + (z-1.5)**2) - 2.6), 0), 1)\"", "expression = \"0\""));
    REQUIRE_MESSAGE(r2.code == 0, r2.err);
    turbolbm_api::H5 h2(turbolbm_api::vtkhdf_files(d2 / "out").at(1));
    double s2 = 0.0;
    for (float f : h2.floats("/VTKHDF/PointData/fill_level")) s2 += f;
    CHECK(s2 == 0.0);
}

TEST_CASE("H8 turbolbm-run refuses an unknown free-surface key naming the key and the line") {
    std::string text = oc::replace_all(oc::replace_all(oc::read_text(oc::data_dir() / "m5_9_drop_on_wall.toml"), "\r", ""), "@MODULES@", (fs::path(TURBOLBM_SOURCE_DIR) / "modules").generic_string());
    {
        const fs::path d = scratch("m59_case_run_bad1");
        const std::string bad = oc::replace_all(text, "sigma = 0.0\n", "sigma = 0.0\ninit_repair = \"promotx\"\n");
        const oc::Child r = run_case(d, bad);
        CHECK(r.code != 0);
        CHECK_MESSAGE(has(r.err, "init_repair"), r.err);
        CHECK_MESSAGE(has(r.err, "line "), r.err);
    }
    {
        const fs::path d = scratch("m59_case_run_bad2");
        const std::string bad = oc::replace_all(text, "sigma = 0.0\n", "sigmaa = 0.0\n");
        const oc::Child r = run_case(d, bad);
        CHECK(r.code != 0);
        CHECK_MESSAGE(has(r.err, "sigmaa"), r.err);
        CHECK_MESSAGE(has(r.err, "line "), r.err);
    }
}
