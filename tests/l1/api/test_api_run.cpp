#include <doctest/doctest.h>

#include <algorithm>
#include <numbers>

#include "api_cases.hpp"

using namespace turbolbm_api;

namespace {

bool same_row(const std::array<double, 7>& a, const std::array<double, 7>& b) {
    for (std::size_t i = 0; i < 7; ++i)
        if (bits(a[i]) != bits(b[i])) return false;
    return true;
}
bool same_rows(const std::vector<std::array<double, 7>>& a, const std::vector<std::array<double, 7>>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!same_row(a[i], b[i])) return false;
    return true;
}

ol::Body declare_val5(ol::Simulation& sim, const fs::path& out, const fs::path& ckpt) {
    const ol::Body b = declare_case1(sim, 5, 4, 5, "drag");
    sim.output_fields(out.string(), {"rho", "u"}, 10);
    sim.checkpoint(ckpt, 1000000);
    return b;
}

void shear_wave(ol::Simulation& sim) { sim.init("u", "0.02*sin(2*pi*y/Ny), 0"); }

}

TEST_CASE("restart equality through the API") {
    const fs::path d = out_dir("val5_through_the_api");
    const fs::path outA = d / "out_a", ckA = d / "ck_a", outB = d / "out_b", ckB = d / "ck_b";

    std::map<std::string, ol::FieldArray> fa;
    std::vector<std::array<double, 7>> rows_a;
    ol::Simulation::ForceValue fv{};
    {
        ol::Simulation A(opts(kCase1, "D3Q19", kCase1Nu));
        const ol::Body bA = declare_val5(A, outA, ckA);
        A.run(10);
        A.set_parameter("body_force", {4e-5, 0.0, 0.0});
        A.run(30);
        REQUIRE(A.time() == 40);
        for (const std::string& n : A.field_names()) fa[n] = A.field_host(n);
        rows_a = A.diagnostic_values("drag");
        CHECK(same_rows(rows_a, A.diagnostic_values("drag")));
        fv = A.forces(bA);
    }
    REQUIRE(rows_a.size() == 8);
    for (std::size_t r = 0; r < rows_a.size(); ++r) CHECK(rows_a[r][0] == 5.0 * static_cast<double>(r + 1));
    CHECK(fv.step == 40);
    CHECK(fv.links > 0);
    for (int a = 0; a < 3; ++a) {
        CHECK(bits(fv.force[static_cast<std::size_t>(a)]) == bits(rows_a.back()[static_cast<std::size_t>(1 + a)]));
        CHECK(bits(fv.torque[static_cast<std::size_t>(a)]) == bits(rows_a.back()[static_cast<std::size_t>(4 + a)]));
    }
    double fmax = 0.0;
    for (const auto& r : rows_a) fmax = std::max(fmax, std::fabs(r[1]));
    CHECK(fmax > 1e-9);
    CHECK_FALSE(same_row(rows_a.front(), rows_a.back()));

    std::vector<std::array<double, 7>> rows_b;
    {
        ol::Simulation B(opts(kCase1, "D3Q19", kCase1Nu));
        (void)declare_val5(B, outB, ckB);
        B.run(10);
        B.set_parameter("body_force", {4e-5, 0.0, 0.0});
        B.run(10);
        B.write_checkpoint();
        CHECK(B.time() == 20);
        rows_b = B.diagnostic_values("drag");
    }
    CHECK(ckpt_steps(ckB) == std::vector<std::uint64_t>{20});
    CHECK(fs::exists(ckpt_dir(ckB, 20) / "checkpoint.toml"));
    CHECK(fs::exists(ckpt_dir(ckB, 20) / "block_0.h5"));

    ol::Simulation C = ol::Simulation::restart(ckB);
    CHECK(C.time() == 20);
    C.run(20);
    CHECK(C.time() == 40);
    CHECK_FALSE(C.stopped());

    const std::vector<std::string> names = C.field_names();
    CHECK(names.size() == fa.size());
    for (const std::string& n : names) {
        REQUIRE_MESSAGE(fa.count(n) == 1, "field " << n << " exists only after the restart");
        const ol::FieldArray c = C.field_host(n);
        CHECK_MESSAGE(same_bytes(c.bytes, fa[n].bytes), "field " << n << " differs after the restart: " << count_diff(c.bytes, fa[n].bytes) << " bytes, first " << first_diff(c.bytes, fa[n].bytes));
        CHECK_MESSAGE(c.valid_time == fa[n].valid_time, "valid_time of " << n);
    }
    CHECK(fa.count("rho") == 1);
    CHECK(fa.count("u") == 1);
    CHECK(fa.count("celltype") == 1);

    const std::vector<std::array<double, 7>> rows_c = C.diagnostic_values("drag");
    CHECK(rows_b.size() == 4);
    CHECK(rows_c.size() == 8);
    CHECK_MESSAGE(same_rows(rows_c, rows_a), "the force rows after restart-and-continue differ from the uninterrupted run");

    const std::map<std::uint64_t, fs::path> fa_files = vtkhdf_files(outA), fb_files = vtkhdf_files(outB);
    CHECK(fa_files.size() == 4);
    CHECK(fb_files.size() == 4);
    for (const auto& [step, pa] : fa_files) {
        REQUIRE_MESSAGE(fb_files.count(step) == 1, "no output file of step " << step << " after the restart");
        const H5 ha(pa), hb(fb_files.at(step));
        for (const char* f : {"rho", "u"}) {
            const std::string ds = std::string("/VTKHDF/PointData/") + f;
            const std::vector<float> va = ha.floats(ds), vb = hb.floats(ds);
            CHECK_MESSAGE((va.size() == vb.size() && std::memcmp(va.data(), vb.data(), va.size() * 4) == 0), "output " << f << " of step " << step << " differs");
        }
        CHECK(hb.attr_u("VTKHDF", "turbolbm_step")[0] == step);
    }

    {
        ol::Simulation C2 = ol::Simulation::restart(ckpt_dir(ckB, 20));
        CHECK(C2.time() == 20);
        C2.run(19);
        CHECK(C2.time() == 39);
        CHECK_FALSE(same_bytes(C2.field_host("u").bytes, fa["u"].bytes));
        CHECK_FALSE(same_bytes(C2.field_host("rho").bytes, fa["rho"].bytes));
    }
}

TEST_CASE("stop") {
    const fs::path d = out_dir("io24_stop");
    const auto declare = [&](ol::Simulation& s, const fs::path& dir) {
        shear_wave(s);
        s.output_fields(dir.string(), {"rho"}, 1000);
        s.checkpoint(dir, 100000);
    };
    const fs::path stopdir = d / "stop", refdir = d / "ref";

    std::vector<std::byte> ref_u, ref_rho;
    {
        ol::Simulation r(opts({12, 12, 1}, "D2Q9", 0.1));
        declare(r, refdir);
        r.run(200);
        CHECK(r.time() == 200);
        CHECK_FALSE(r.stopped());
        ref_u = r.field_host("u").bytes;
        ref_rho = r.field_host("rho").bytes;
        const toml::table m = read_toml(refdir / "run_manifest.toml");
        CHECK(str_of(m, "run.status") == "completed");
        CHECK(int_of(m, "run.last_step") == 200);
    }
    {
        ol::Simulation s(opts({12, 12, 1}, "D2Q9", 0.1));
        declare(s, stopdir);
        s.finalize();
        {
            std::ofstream stop(stopdir / "STOP");
            stop << "stop\n";
        }
        REQUIRE(fs::exists(stopdir / "STOP"));
        s.run(1000);
        CHECK(s.stopped());
        CHECK(s.time() == 100);
        CHECK_FALSE(fs::exists(stopdir / "STOP"));
        CHECK(ckpt_steps(stopdir) == std::vector<std::uint64_t>{100});
        const toml::table m = read_toml(stopdir / "run_manifest.toml");
        CHECK(str_of(m, "run.status") == "stopped");
        CHECK(int_of(m, "run.last_step") == 100);
        CHECK_FALSE(str_of(m, "run.ended_utc").empty());
    }
    ol::Simulation c = ol::Simulation::restart(stopdir);
    CHECK(c.time() == 100);
    CHECK_FALSE(c.stopped());
    c.run(100);
    CHECK(c.time() == 200);
    CHECK_FALSE(c.stopped());
    CHECK(same_bytes(c.field_host("u").bytes, ref_u));
    CHECK(same_bytes(c.field_host("rho").bytes, ref_rho));
    CHECK(std::any_of(ref_u.begin(), ref_u.end(), [](std::byte x) { return x != std::byte{0}; }));
}

TEST_CASE("health stop") {
    const fs::path d = out_dir("arch30_health_stop");
    const auto fast = [&](ol::Simulation& s) { s.init("u", "0.9, 0"); };
    {
        const fs::path dir = d / "fail";
        const Thrown t = catch_error([&] {
            ol::Simulation s(opts({8, 8, 1}, "D2Q9", 0.1));
            fast(s);
            s.output_fields(dir.string(), {"rho"}, 100000);
            s.finalize();
            s.run(1500);
        });
        CHECK(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::Numerical);
        CHECK_MESSAGE(has(t.message, "1000"), "the message names the step of the failed check: " << t.message);
        const toml::table m = read_toml(dir / "run_manifest.toml");
        CHECK(str_of(m, "run.status") == "failed");
        CHECK(int_of(m, "run.last_step") >= 1000);
        CHECK(int_of(m, "health.step") == 1000);
        CHECK(int_of(m, "health.block") == 0);
        CHECK(int_of(m, "health.cell[0]") == 0);
        CHECK(int_of(m, "health.cell[1]") == 0);
        CHECK(int_of(m, "health.cell[2]") == 0);
    }
    {
        ol::Simulation s(opts({8, 8, 1}, "D2Q9", 0.1));
        fast(s);
        const Thrown t = catch_error([&] { s.run(900); });
        CHECK(t.kind == turbolbm::ErrorKind::Numerical);
        CHECK_MESSAGE(has(t.message, "step 900"), t.message);
    }
    {
        const fs::path dir = d / "checkpoint";
        ol::Simulation s(opts({8, 8, 1}, "D2Q9", 0.1));
        fast(s);
        s.checkpoint(dir, 500);
        const Thrown t = catch_error([&] { s.run(900); });
        CHECK(t.kind == turbolbm::ErrorKind::Numerical);
        CHECK_MESSAGE(has(t.message, "step 500"), t.message);
        CHECK(ckpt_steps(dir).empty());
    }
    {
        ol::Options o = opts({8, 8, 1}, "D2Q9", 0.1);
        o.health = false;
        ol::Simulation s(o);
        fast(s);
        CHECK_NOTHROW(s.run(1100));
        CHECK(s.time() == 1100);
    }
}

TEST_CASE("manifest from the API" * doctest::skip(turbolbm_test::no_cpu())) {
    const fs::path d = out_dir("io25_manifest_from_the_api");
    const std::array<std::uint32_t, 3> S{10, 8, 6};
    const fs::path out = d / "out", ck = d / "ck";
    ol::Options o = opts(S, "D3Q19", 0.1);
    o.collision.magic = 0.25;
    o.devices = turbolbm_test::test_devices(true);
    ol::Simulation sim(o);
    sim.init("u", "0.02*sin(2*pi*y/Ny), 0, 0");
    sim.output_fields(out.string(), {"rho"}, 20);
    sim.checkpoint(ck, 1000);
    sim.finalize();
    {
        const toml::table m = read_toml(out / "run_manifest.toml");
        CHECK(str_of(m, "run.status") == "running");
        CHECK(m.at_path("run.ended_utc").node() == nullptr);
        CHECK_FALSE(str_of(m, "run.started_utc").empty());
        const toml::table mc = read_toml(ck / "run_manifest.toml");
        CHECK(str_of(mc, "run.status") == "running");
    }
    sim.run(30);
    sim.write_checkpoint();
    REQUIRE(ckpt_steps(ck) == std::vector<std::uint64_t>{30});

    const toml::table m = read_toml(out / "run_manifest.toml");
    const std::regex iso(R"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)");
    CHECK(str_of(m, "run.status") == "completed");
    CHECK(int_of(m, "run.last_step") == 30);
    CHECK_FALSE(str_of(m, "run.code_version").empty());
    CHECK_MESSAGE(std::regex_match(str_of(m, "run.started_utc"), iso), str_of(m, "run.started_utc"));
    CHECK_MESSAGE(std::regex_match(str_of(m, "run.ended_utc"), iso), str_of(m, "run.ended_utc"));
    CHECK(str_of(m, "run.started_utc") <= str_of(m, "run.ended_utc"));

    const std::set<std::string> want_modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.trt", "observe.health", "output.fields"};
    CHECK(string_set(m.at_path("model.modules")) == want_modules);
    CHECK(bits(m.at_path("model.params.omega.values[0]").value_or(0.0)) == bits(omega_of(0.1)));
    CHECK(bits(m.at_path("model.params.trt_lambda.values[0]").value_or(0.0)) == bits(0.25));

    const toml::table c = read_toml(ckpt_dir(ck, 30) / "checkpoint.toml");
    REQUIRE(m["model"].as_table() != nullptr);
    REQUIRE(c["model"].as_table() != nullptr);
    CHECK_MESSAGE(*m["model"].as_table() == *c["model"].as_table(), "the [model] table of the manifest differs from the one of the checkpoint");
    CHECK(int_of(c, "checkpoint.step") == 30);
    CHECK(int_of(c, "checkpoint.blocks") == 1);
    CHECK(str_of(c, "checkpoint.code_version") == str_of(m, "run.code_version"));

    for (int a = 0; a < 3; ++a) {
        const std::string i = "[" + std::to_string(a) + "]";
        CHECK(int_of(m, "grid.shape" + i) == static_cast<std::int64_t>(S[static_cast<std::size_t>(a)]));
        CHECK(int_of(m, "block[0].owned" + i) == static_cast<std::int64_t>(S[static_cast<std::size_t>(a)]));
        CHECK(int_of(m, "block[0].offset" + i) == 0);
    }
    CHECK(int_of(m, "block[0].index") == 0);
    REQUIRE(m["device"].as_array() != nullptr);
    CHECK(m["device"].as_array()->size() == 1);
    CHECK(m.at_path("device[0].is_cpu").value_or(false));
    CHECK_FALSE(str_of(m, "device[0].name").empty());
    CHECK(m.at_path("floating_point.deterministic").value_or(false));
    CHECK(m.at_path("floating_point.correctly_rounded_divide_sqrt").is_boolean());
    CHECK(m.at_path("floating_point.storage_selftest").is_string());
    CHECK(m.at_path("health.enabled").value_or(false));
    CHECK(int_of(m, "health.interval") == 1000);
    CHECK(std::fabs(m.at_path("health.velocity_limit").value_or(0.0) - 0.5773502691896258) < 1e-15);
    CHECK(m.at_path("units").node() == nullptr);

    CHECK(str_of(read_toml(ck / "run_manifest.toml"), "run.status") == "completed");

    {
        ol::Options ou = opts({8, 6, 4}, "D3Q19", 0.1);
        ou.units = std::array<std::pair<double, double>, 3>{std::pair<double, double>{8.0, 16.0}, std::pair<double, double>{2.0, 0.0625}, std::pair<double, double>{4.0, 1.0}};
        ol::Simulation su(ou);
        su.output_fields((d / "out_units").string(), {"rho"}, 20);
        su.finalize();
        const toml::table mu = read_toml(d / "out_units" / "run_manifest.toml");
        CHECK(mu.at_path("units.m").value_or(0.0) == 0.5);
        CHECK(mu.at_path("units.kg").value_or(0.0) == 0.5);
        CHECK(mu.at_path("units.s").value_or(0.0) == 0.015625);
    }
}

TEST_CASE("checkpoint rotation through the API") {
    const fs::path d = out_dir("io22_rotation_through_the_api");
    const fs::path ck = d / "ck";
    {
        ol::Simulation sim(opts({12, 12, 1}, "D2Q9", 0.1));
        shear_wave(sim);
        sim.checkpoint(ck, 10, 2);
        sim.run(30);
        CHECK(sim.time() == 30);
    }
    CHECK(ckpt_steps(ck) == std::vector<std::uint64_t>{20, 30});
    CHECK(tmp_dirs(ck) == 0);
    CHECK(str_of(read_toml(ck / "run_manifest.toml"), "run.status") == "completed");
    {
        ol::Simulation b = ol::Simulation::restart(ckpt_dir(ck, 20));
        CHECK(b.time() == 20);
    }
    {
        ol::Simulation a = ol::Simulation::restart(ck);
        CHECK(a.time() == 30);
        a.run(10);
        CHECK(a.time() == 40);
    }
    CHECK(ckpt_steps(ck) == std::vector<std::uint64_t>{30, 40});
    CHECK(tmp_dirs(ck) == 0);
    const fs::path empty = d / "empty";
    fs::create_directories(empty / ".tmp_ckpt_000000000010");
    const Thrown t = catch_error([&] { (void)ol::Simulation::restart(empty); });
    CHECK(t.thrown);
    CHECK((t.kind == turbolbm::ErrorKind::Io || t.kind == turbolbm::ErrorKind::InvalidArgument));
    const Thrown t2 = catch_error([&] { (void)ol::Simulation::restart(d / "does_not_exist"); });
    CHECK(t2.thrown);
    CHECK((t2.kind == turbolbm::ErrorKind::Io || t2.kind == turbolbm::ErrorKind::InvalidArgument));
}
