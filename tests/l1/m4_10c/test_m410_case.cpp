#include <algorithm>
#include <set>
#include <string>
#include <vector>

#include "case_rig.hpp"
#include "sim/io/checkpoint/checkpoint.hpp"

namespace {

using namespace turbolbm_case;
namespace ck = turbolbm::sim::ckpt;

std::string keys_text(const char* file) {
    std::string t = replace_all(read_text(data_dir() / file), "\r", "");
    return replace_all(t, "@MODULES@", (fs::path(TURBOLBM_SOURCE_DIR) / "modules").generic_string());
}

struct KeyLine {
    std::size_t line = 0;
    std::string path;
    std::string key;
};
std::vector<KeyLine> key_lines(const std::vector<std::string>& lines) {
    std::vector<KeyLine> out;
    std::string ctx;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const std::string& l = lines[i];
        if (l.empty() || l[0] == '#') continue;
        if (l[0] == '[') {
            ctx = l.substr(l.find_first_not_of('['), l.find_last_of(']') - l.find_first_not_of('['));
            while (!ctx.empty() && ctx.back() == ']') ctx.pop_back();
            continue;
        }
        const std::size_t eq = l.find(" = ");
        if (eq == std::string::npos) continue;
        out.push_back({i, ctx + "." + l.substr(0, eq), l.substr(0, eq)});
    }
    return out;
}

Thrown load_text(const fs::path& d, const std::string& text) {
    write_text(d / "mut.toml", text);
    return catch_error([&] { (void)cs::load_case(d / "mut.toml"); });
}

void every_key(const char* file, const char* test, const std::vector<std::string>& expected_paths) {
    const fs::path d = turbolbm_api::out_dir(test);
    const std::vector<std::string> lines = split_lines(keys_text(file));
    const std::vector<KeyLine> keys = key_lines(lines);
    std::set<std::string> have;
    for (const KeyLine& k : keys) have.insert(k.path);
    for (const std::string& p : expected_paths) CHECK_MESSAGE(have.count(p) == 1, file << " does not set " << p);
    const std::set<std::string> schema(cs::schema_keys().begin(), cs::schema_keys().end());
    for (const std::string& p : expected_paths) CHECK_MESSAGE(schema.count(p) == 1, "cases::schema_keys() does not list " << p << " (IO-29)");
    write_text(d / "ok.toml", join_lines(lines));
    const Thrown ok = catch_error([&] { (void)cs::load_case(d / "ok.toml"); });
    CHECK_MESSAGE(!ok.thrown, file << " is refused: " << ok.message);
    std::size_t refused = 0;
    for (const KeyLine& k : keys) {
        std::vector<std::string> m = lines;
        m[k.line].insert(m[k.line].find(" = "), "x");
        const Thrown t = load_text(d, join_lines(m));
        INFO("misspelt " << k.path);
        REQUIRE_MESSAGE(t.thrown, "accepted: misspelt " << k.path);
        CHECK(t.kind == turbolbm::ErrorKind::Configuration);
        CHECK_MESSAGE(has(t.message, "mut.toml"), t.message);
        CHECK_MESSAGE(has(t.message, k.path + "x"), "message without the key path '" << k.path << "x': " << t.message);
        CHECK_MESSAGE(has(t.message, "line " + std::to_string(k.line + 1)), "message without 'line " << k.line + 1 << "': " << t.message);
        ++refused;
    }
    CHECK(refused == keys.size());
    CHECK(refused > 8);
}

}

TEST_CASE("every thermal and particle key of the case file (alpha form), also the temperature keys of geometry and boundary and [[particles]]") {
    every_key("m4_10_keys_a.toml", "m410_keys_a",
              {"simulation.modules.alpha", "simulation.modules.beta", "simulation.modules.gravity", "simulation.modules.T0", "simulation.modules.T_ref", "simulation.modules.storage", "simulation.modules.name",
               "simulation.modules.kernel", "simulation.modules.integrator", "simulation.modules.coupling", "simulation.modules.capacity", "geometry.temperature", "boundary.temperature", "particles.set",
               "particles.positions", "particles.kind", "particles.force", "particles.si"});
}

TEST_CASE("the key tau of Thermal and the temperature of an equilibrium boundary") {
    every_key("m4_10_keys_b.toml", "m410_keys_b", {"simulation.modules.tau", "boundary.temperature"});
}

TEST_CASE("a Thermal with alpha and tau, a wrong kernel and an unknown module kind are refused by the reader or the finalisation") {
    const fs::path d = turbolbm_api::out_dir("m410_case_refusals");
    std::string both = keys_text("m4_10_keys_b.toml");
    both = replace_all(both, "tau = 0.8\n", "tau = 0.8\nalpha = 0.075\n");
    const Thrown t = catch_error([&] {
        write_text(d / "both.toml", both);
        auto l = cs::load_case(d / "both.toml");
        l.first.finalize();
    });
    REQUIRE_MESSAGE(t.thrown, "alpha and tau together were accepted");
    CHECK_MESSAGE((has(t.message, "IO-29") || has(t.message, "EXT-18")), t.message);
    std::string kernel = replace_all(keys_text("m4_10_keys_a.toml"), "kernel = \"phi2\"", "kernel = \"phi7\"");
    const Thrown k = catch_error([&] {
        write_text(d / "kernel.toml", kernel);
        auto l = cs::load_case(d / "kernel.toml");
        l.first.finalize();
    });
    REQUIRE_MESSAGE(k.thrown, "kernel phi7 was accepted");
    CHECK_MESSAGE(has(k.message, "IO-29"), k.message);
}

TEST_CASE("turbolbm-run on a thermal case: the output holds T, the hot wall is at its temperature and warms the fluid next to it" * doctest::skip(turbolbm_test::no_cpu())) {
    const fs::path d = turbolbm_api::out_dir("m410_run_thermal");
    write_text(d / "case.toml", read_text(data_dir() / "m4_10_thermal_run.toml"));
    const Child r = run_runner({(d / "case.toml").wstring()}, d, d / "log");
    REQUIRE_MESSAGE(r.code == 0, "turbolbm-run exit code " << r.code << ", stderr: " << r.err);
    const auto files = turbolbm_api::vtkhdf_files(d / "out");
    REQUIRE_MESSAGE(files.count(5) == 1, "no output of step 5");
    REQUIRE_MESSAGE(files.count(10) == 1, "no output of step 10");
    const turbolbm_api::H5 f(files.at(10));
    const std::vector<float> T = f.floats("/VTKHDF/PointData/T");
    REQUIRE(T.size() == 16u * 12u);
    for (std::size_t x = 0; x < 16; ++x) CHECK_MESSAGE(T[x] == 1.5f, "T at the hot wall cell (" << x << ", 0) is " << T[x]);
    for (std::size_t x = 0; x < 16; ++x) CHECK_MESSAGE((T[16 + x] > 1.0f && T[16 + x] < 1.5f), "T of the fluid next to the hot wall at x = " << x << " is " << T[16 + x]);
    CHECK_MESSAGE(T[16 * 6 + 3] == doctest::Approx(1.0f).epsilon(0.02), "T in the middle of the box is " << T[16 * 6 + 3]);
    std::string cold = replace_all(read_text(data_dir() / "m4_10_thermal_run.toml"), "condition = \"Wall\"\ntemperature = 1.5\n", "condition = \"Wall\"\n");
    write_text(d / "cold" / "case.toml", cold);
    const Child rc = run_runner({(d / "cold" / "case.toml").wstring()}, d, d / "log_cold");
    REQUIRE_MESSAGE(rc.code == 0, "control: exit code " << rc.code << ", stderr: " << rc.err);
    const turbolbm_api::H5 fc(turbolbm_api::vtkhdf_files(d / "cold" / "out").at(10));
    const std::vector<float> Tc = fc.floats("/VTKHDF/PointData/T");
    CHECK_MESSAGE(Tc[16 + 3] == doctest::Approx(1.0f).epsilon(1e-3), "control: T next to an adiabatic wall changed to " << Tc[16 + 3]);
    std::string bad = replace_all(read_text(data_dir() / "m4_10_thermal_run.toml"), "beta = 0.2", "betaa = 0.2");
    write_text(d / "bad" / "case.toml", bad);
    const Child rb = run_runner({(d / "bad" / "case.toml").wstring()}, d, d / "log_bad");
    CHECK(rb.code != 0);
    CHECK_MESSAGE(has(rb.err, "betaa"), rb.err);
    CHECK_MESSAGE(has(rb.err, "line "), rb.err);
}

TEST_CASE("turbolbm-run on a particle case: particles of [[particles]] are created in order and advect with the flow (read back from the checkpoint)" * doctest::skip(turbolbm_test::no_cpu())) {
    const fs::path d = turbolbm_api::out_dir("m410_run_particles");
    write_text(d / "case.toml", read_text(data_dir() / "m4_10_particles_run.toml"));
    const Child r = run_runner({(d / "case.toml").wstring()}, d, d / "log");
    REQUIRE_MESSAGE(r.code == 0, "turbolbm-run exit code " << r.code << ", stderr: " << r.err);
    const ck::Loaded loaded = ck::read(d / "ckpt");
    REQUIRE(loaded.states.size() == 1);
    REQUIRE_MESSAGE(loaded.states[0].particles.has_value(), "the checkpoint holds no particles");
    const auto& owned = loaded.states[0].particles->owned;
    REQUIRE(owned.size() == 4);
    const double x0[4] = {2.5, 3.5, 6.25, 9.75}, y0[4] = {3.0, 8.0, 5.5, 2.5};
    for (const auto& p : owned) {
        REQUIRE(p.id < 4);
        const double x = p.index[0] + static_cast<double>(p.offset[0]), y = p.index[1] + static_cast<double>(p.offset[1]);
        CHECK_MESSAGE(std::fabs(x - (x0[p.id] + 10 * 0.03)) < 1e-4, "particle " << p.id << ": x = " << x << ", expected " << x0[p.id] + 0.3);
        CHECK_MESSAGE(std::fabs(y - y0[p.id]) < 1e-4, "particle " << p.id << ": y = " << y << ", expected " << y0[p.id]);
    }
    CHECK(loaded.states[0].particles->state.next_id == 4);
    std::string bad = replace_all(read_text(data_dir() / "m4_10_particles_run.toml"), "kind = \"tracer\"", "kinds = \"tracer\"");
    write_text(d / "bad" / "case.toml", bad);
    const Child rb = run_runner({(d / "bad" / "case.toml").wstring()}, d, d / "log_bad");
    CHECK(rb.code != 0);
    CHECK_MESSAGE(has(rb.err, "kinds"), rb.err);
    CHECK_MESSAGE(has(rb.err, "line "), rb.err);
}

TEST_CASE("every key of the four module kinds (BodyForce, Subgrid, Thermal, Particles)") {
    every_key("m4_10_keys_kinds.toml", "m410_keys_kinds",
              {"simulation.modules.vector", "simulation.modules.model", "simulation.modules.constant", "simulation.modules.tau", "simulation.modules.beta", "simulation.modules.gravity", "simulation.modules.T0",
               "simulation.modules.T_ref", "simulation.modules.storage", "simulation.modules.name", "simulation.modules.kernel", "simulation.modules.integrator", "simulation.modules.coupling",
               "simulation.modules.capacity"});
}

TEST_CASE("every key of the particle output of a case file ([[output]] kind = ParticlesOutput)") {
    every_key("m4_10_particles_out.toml", "m410_keys_pout",
              {"output.kind", "output.path", "output.particles", "output.attributes", "output.every", "output.flush", "particles.set", "particles.positions", "particles.kind"});
}

TEST_CASE("each module kind accepts its own keys only: a key of another kind is refused naming file, key path and line") {
    using KV = std::pair<std::string, std::string>;
    const std::map<std::string, std::vector<KV>> kinds = {
        {"BodyForce", {{"vector", "[1e-5, 0.0, 0.0]"}}},
        {"Subgrid", {{"model", "\"smagorinsky\""}, {"constant", "0.1"}}},
        {"Thermal", {{"alpha", "0.075"}, {"beta", "0.2"}, {"gravity", "[0.0, -0.01, 0.0]"}, {"T0", "1.0"}, {"T_ref", "1.0"}, {"storage", "\"f32\""}}},
        {"Particles", {{"name", "\"particles\""}, {"kernel", "\"phi2\""}, {"integrator", "\"euler\""}, {"coupling", "\"two_way\""}, {"capacity", "256"}}},
        {"FreeSurface", {{"sigma", "0.01"}, {"mark_epsilon", "0.0"}, {"velocity_clamp", "0.57735027"}, {"curvature", "true"}, {"init_repair", "\"promote\""}}},
        {"PhaseField", {{"rho_light", "0.1"}, {"rho_heavy", "1.0"}, {"nu_light", "0.1"}, {"nu_heavy", "0.1"}, {"sigma", "0.001"}, {"xi", "4.0"}, {"mobility", "0.02"}, {"gravity", "[0.0, -1e-6, 0.0]"}}}};
    std::map<std::string, std::vector<KV>> owned = kinds;
    owned["Thermal"].push_back({"tau", "0.8"});
    std::set<std::string> in_schema, in_table = {"kind"};
    for (const std::string& k : cs::schema_keys())
        if (k.rfind("simulation.modules.", 0) == 0) in_schema.insert(k.substr(19));
    for (const auto& [kind, kvs] : owned)
        for (const KV& kv : kvs) in_table.insert(kv.first);
    CHECK_MESSAGE(in_schema == in_table, "the module keys of the schema differ from the kinds table of this test");

    const fs::path d = turbolbm_api::out_dir("m410_kind_keys");
    const std::vector<std::string> lines = split_lines(keys_text("m4_10_keys_kinds.toml"));
    std::size_t refused = 0;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const std::string& l = lines[i];
        if (l.rfind("kind = \"", 0) != 0) continue;
        if (i == 0 || lines[i - 1] != "[[simulation.modules]]") continue;
        const std::string kind = l.substr(8, l.size() - 9);
        REQUIRE_MESSAGE(owned.count(kind) == 1, "the kinds file has a table of the kind " << kind << " that the test does not know");
        for (const auto& [other, kvs] : owned) {
            if (other == kind) continue;
            for (const KV& kv : kvs) {
                if (std::any_of(owned.at(kind).begin(), owned.at(kind).end(), [&](const KV& o) { return o.first == kv.first; })) continue;
                std::vector<std::string> m = lines;
                m.insert(m.begin() + static_cast<std::ptrdiff_t>(i) + 1, kv.first + " = " + kv.second);
                const Thrown t = load_text(d, join_lines(m));
                INFO("the key " << kv.first << " of " << other << " inside a " << kind << " table");
                REQUIRE_MESSAGE(t.thrown, "accepted: key " << kv.first << " of " << other << " in a " << kind << " table");
                CHECK(t.kind == turbolbm::ErrorKind::Configuration);
                CHECK_MESSAGE(has(t.message, "mut.toml"), t.message);
                CHECK_MESSAGE(has(t.message, "simulation.modules." + kv.first), "message without the key path: " << t.message);
                CHECK_MESSAGE(has(t.message, "line " + std::to_string(i + 2)), "message without 'line " << i + 2 << "': " << t.message);
                ++refused;
            }
        }
    }
    CHECK_MESSAGE(refused >= 4 * 5, "only " << refused << " foreign keys were tried");
}

TEST_CASE("turbolbm-run with [[output]] kind = ParticlesOutput writes the files of the API declaration" * doctest::skip(turbolbm_test::no_cpu())) {
    const fs::path d = turbolbm_api::out_dir("m410_run_pout");
    write_text(d / "case.toml", read_text(data_dir() / "m4_10_particles_out.toml"));
    const Child r = run_runner({(d / "case.toml").wstring()}, d, d / "log");
    REQUIRE_MESSAGE(r.code == 0, "turbolbm-run exit code " << r.code << ", stderr: " << r.err);
    ol::Options o = turbolbm_api::opts({16, 12, 1}, "D2Q9", 0.1);
    o.collision.kind = "SRT";
    o.health = false;
    if constexpr (requires { o.particles; }) {
        using P = typename decltype(o.particles)::value_type;
        P p;
        p.name = "particles";
        p.coupling = "one_way";
        p.capacity = 64;
        o.particles.push_back(p);
    } else {
        FAIL("Options::particles is missing");
    }
    ol::Simulation sim(std::move(o));
    sim.init("u", "0.03, 0.01");
    if constexpr (requires { sim.particles("particles"); sim.output_particles(std::string(), std::string(), std::vector<std::string>{}, std::uint64_t(1), std::uint32_t(100)); }) {
        sim.particles("particles").add({{2.5, 3.0, 0.0}, {3.5, 8.0, 0.0}, {6.25, 5.5, 0.0}}, "tracer");
        sim.output_particles((d / "api").string(), "particles", {"id"}, 5, 100);
    } else {
        FAIL("Simulation::particles / output_particles are missing");
    }
    sim.run(20);
    const auto a = turbolbm_api::vtkhdf_files(d / "outp"), b = turbolbm_api::vtkhdf_files(d / "api");
    REQUIRE_MESSAGE(a.size() == 4, "turbolbm-run wrote " << a.size() << " sample files, expected 4 (steps 5, 10, 15, 20)");
    REQUIRE(b.size() == 4);
    for (const auto& [step, path] : a) {
        REQUIRE_MESSAGE(b.count(step) == 1, "no API sample of step " << step);
        const turbolbm_api::H5 fa(path), fb(b.at(step));
        CHECK_MESSAGE(fa.floats("/VTKHDF/Points") == fb.floats("/VTKHDF/Points"), "the points of step " << step << " differ");
        CHECK_MESSAGE(fa.floats("/VTKHDF/PointData/id") == fb.floats("/VTKHDF/PointData/id"), "the ids of step " << step << " differ");
    }
    CHECK(turbolbm_api::H5(a.begin()->second).floats("/VTKHDF/Points") != turbolbm_api::H5(a.rbegin()->second).floats("/VTKHDF/Points"));
}
