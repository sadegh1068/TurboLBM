#include <cctype>

#include "case_rig.hpp"

using namespace turbolbm_case;
using turbolbm_api::H5;
using turbolbm_api::out_dir;
using turbolbm_api::vtkhdf_files;

namespace {

const char* const kExtra = R"(
[[output]]
path = "out"
fields = ["u"]
every = 100

[checkpoint]
path = "ckpt"
every = 1000
)";

std::string cavity_text() { return replace_all(read_text(data_dir() / "cavity32.toml"), "\r", "") + kExtra; }

std::vector<float> u_of(const fs::path& out, std::uint64_t step) {
    const std::map<std::uint64_t, fs::path> files = vtkhdf_files(out);
    REQUIRE_MESSAGE(files.count(step) == 1, "no output file of step " << step << " in " << u8(out));
    return H5(files.at(step)).floats("/VTKHDF/PointData/u");
}
bool same(const std::vector<float>& a, const std::vector<float>& b) { return !a.empty() && a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0; }

}

TEST_CASE("runner" * doctest::skip(turbolbm_test::no_cpu())) {
    const fs::path d = out_dir("io24_runner");

    write_text(d / "ref" / "case.toml", cavity_text());
    const Child ref = run_runner({(d / "ref" / "case.toml").wstring()}, d, d / "log_ref");
    INFO("stderr of the reference run: " << ref.err);
    REQUIRE(ref.code == 0);
    CHECK(ref.out.size() < 4000);
    CHECK_FALSE(has(ref.err, "error"));
    CHECK_FALSE(fs::exists(d / "out"));
    const std::vector<float> ref100 = u_of(d / "ref" / "out", 100), ref200 = u_of(d / "ref" / "out", 200);
    CHECK_FALSE(same(ref100, ref200));
    {
        const toml::table m = turbolbm_api::read_toml(d / "ref" / "out" / "run_manifest.toml");
        CHECK(turbolbm_api::str_of(m, "run.status") == "completed");
        CHECK(turbolbm_api::int_of(m, "run.last_step") == 200);
    }

    write_text(d / "stp" / "case.toml", cavity_text());
    write_text(d / "stp" / "ckpt" / "STOP", "stop\n");
    const Child stp = run_runner({(d / "stp" / "case.toml").wstring()}, d, d / "log_stp");
    INFO("stderr of the stopped run: " << stp.err);
    CHECK(stp.code == 3);
    CHECK_FALSE(has(stp.err, "error"));
    CHECK_FALSE(fs::exists(d / "stp" / "ckpt" / "STOP"));
    CHECK(turbolbm_api::ckpt_steps(d / "stp" / "ckpt") == std::vector<std::uint64_t>{100});
    for (const char* sub : {"ckpt", "out"}) {
        const fs::path m = d / "stp" / sub / "run_manifest.toml";
        REQUIRE_MESSAGE(fs::exists(m), "no manifest in " << sub);
        const toml::table t = turbolbm_api::read_toml(m);
        CHECK(turbolbm_api::str_of(t, "run.status") == "stopped");
        CHECK(turbolbm_api::int_of(t, "run.last_step") == 100);
    }
    CHECK(same(u_of(d / "stp" / "out", 100), ref100));

    const Child rst = run_runner({(d / "stp" / "case.toml").wstring(), L"--restart", (d / "stp" / "ckpt").wstring()}, d, d / "log_rst");
    INFO("stderr of the restarted run: " << rst.err);
    CHECK(rst.code == 0);
    CHECK_FALSE(has(rst.err, "error"));
    const std::vector<float> rst200 = u_of(d / "stp" / "out", 200);
    CHECK_MESSAGE(same(rst200, ref200), "u of step 200 after the restart differs from the uninterrupted run");
    CHECK(turbolbm_api::str_of(turbolbm_api::read_toml(d / "stp" / "out" / "run_manifest.toml"), "run.status") == "completed");
    CHECK(turbolbm_api::str_of(turbolbm_api::read_toml(d / "stp" / "out" / "run_manifest.toml"), "case.script") == "case.toml");
    CHECK_FALSE(same(rst200, ref100));

    write_text(d / "short" / "case.toml", cavity_text());
    const Child shrt = run_runner({(d / "short" / "case.toml").wstring(), L"--steps", L"100"}, d, d / "log_short");
    CHECK(shrt.code == 0);
    CHECK(turbolbm_api::int_of(turbolbm_api::read_toml(d / "short" / "out" / "run_manifest.toml"), "run.last_step") == 100);
    CHECK(same(u_of(d / "short" / "out", 100), ref100));
}

TEST_CASE("runner errors and usage" * doctest::skip(turbolbm_test::no_cpu())) {
    const fs::path d = out_dir("arch26_runner_errors");
    const fs::path folder = d / fs::path(L"\uD55C\uAE00");

    CHECK(run_runner({}, d, d / "log_none").code == 2);
    CHECK(run_runner({(d / "x.toml").wstring(), L"--bogus"}, d, d / "log_bogus").code == 2);
    CHECK(run_runner({(d / "x.toml").wstring(), L"--steps", L"abc"}, d, d / "log_steps").code == 2);
    CHECK(run_runner({(d / "x.toml").wstring(), L"--steps"}, d, d / "log_steps2").code == 2);
    {
        const Child r = run_runner({(d / "missing.toml").wstring()}, d, d / "log_missing");
        CHECK(r.code == 1);
        CHECK(has(r.err, "missing.toml"));
    }
    {
        write_text(d / "nosteps" / "case.toml", replace_all(replace_all(read_text(data_dir() / "cavity32.toml"), "\r", ""), "steps = 200\n", ""));
        const Child r = run_runner({(d / "nosteps" / "case.toml").wstring()}, d, d / "log_nosteps");
        CHECK(r.code == 2);
        CHECK(has(r.err, "steps"));
    }
    {
        write_text(folder / "bad.toml", replace_all(replace_all(read_text(data_dir() / "cavity32.toml"), "\r", ""), "lattice = ", "lattis = "));
        const Child r = run_runner({(folder / "bad.toml").wstring()}, d, d / "log_bad");
        CHECK(r.code == 1);
        CHECK(has(r.err, "simulation.lattis"));
        CHECK(has(r.err, "bad.toml"));
        CHECK(has(r.err, "line "));
        CHECK_MESSAGE(has(r.err, "\xED\x95\x9C\xEA\xB8\x80"), "the folder name is not in the message as UTF-8: " << r.err);
    }
    {
        write_text(folder / "case.toml", cavity_text());
        const Child r = run_runner({(folder / "case.toml").wstring(), L"--steps", L"100"}, d, d / "log_unicode");
        INFO("stderr: " << r.err);
        CHECK(r.code == 0);
        CHECK(vtkhdf_files(folder / "out").size() == 1);
    }
    {
        write_text(d / "norst" / "case.toml", cavity_text());
        const Child r = run_runner({(d / "norst" / "case.toml").wstring(), L"--restart", (d / "norst" / "none").wstring()}, d, d / "log_norst");
        CHECK(r.code == 1);
        CHECK_FALSE(r.err.empty());
    }
}

TEST_CASE("runner records the case file" * doctest::skip(turbolbm_test::no_cpu())) {
    const fs::path d = out_dir("io25_runner");
    write_text(d / "case.toml", cavity_text());
    const Child r = run_runner({(d / "case.toml").wstring(), L"--steps", L"100"}, d, d / "log");
    REQUIRE(r.code == 0);
    const toml::table m = turbolbm_api::read_toml(d / "out" / "run_manifest.toml");
    CHECK(turbolbm_api::str_of(m, "case.script") == "case.toml");
    CHECK(turbolbm_api::str_of(m, "case.sha256").size() == 64);
    CHECK(fs::exists(d / "out" / "case" / "case.toml"));
}

TEST_CASE("runner numerical failure, usage text, long values" * doctest::skip(turbolbm_test::no_cpu())) {
    const fs::path d = out_dir("arch26_runner_exit4");
    write_text(d / "blowup.toml",
               "[simulation]\nshape = [8, 8]\nlattice = \"D2Q9\"\ndevices = \"cpu\"\nsteps = 1000\n[simulation.collision]\nkind = \"TRT\"\nviscosity = 0.1\n[[init]]\nfield = \"u\"\nexpression = \"0.9, 0\"\n");
    const Child r = run_runner({(d / "blowup.toml").wstring()}, d, d / "log_blowup");
    INFO("stderr: " << r.err);
    CHECK(r.code == 4);
    CHECK(has(r.err, "error"));

    const Child u = run_runner({}, d, d / "log_usage");
    CHECK(u.code == 2);
    for (const char* word : {"0 ", "1 ", "2 ", "3 ", "4 ", "numerical", "stopped", "usage", "target", "--allow-changed-case"}) CHECK_MESSAGE(has(u.err, word), "the usage text lacks '" << word << "': " << u.err);

    std::string text = replace_all(read_text(data_dir() / "cavity32.toml"), "\r", "");
    text = replace_all(text, "lattice = \"D2Q9\"", "lattice = [\"" + std::string(200000, 'B') + " " + std::string(200000, 'C') + "\"]");
    write_text(d / "long.toml", text);
    const Child l = run_runner({(d / "long.toml").wstring()}, d, d / "log_long");
    CHECK(l.code == 1);
    CHECK(l.err.size() < 2000);
    CHECK(has(l.err, "simulation.lattice"));
}

TEST_CASE("restart and a changed case file" * doctest::skip(turbolbm_test::no_cpu())) {
    const fs::path d = out_dir("io24_changed_case");
    const auto stopped = [&](const char* sub) {
        write_text(d / sub / "case.toml", cavity_text());
        write_text(d / sub / "ckpt" / "STOP", "stop\n");
        const Child c = run_runner({(d / sub / "case.toml").wstring()}, d, d / (std::string("log_") + sub));
        REQUIRE(c.code == 3);
    };
    stopped("a");
    const std::string stored = turbolbm_api::str_of(turbolbm_api::read_toml(d / "a" / "ckpt" / "run_manifest.toml"), "case.sha256");
    REQUIRE(stored.size() == 64);

    {
        write_text(d / "same" / "case.toml", cavity_text());
        const Child c = run_runner({(d / "same" / "case.toml").wstring(), L"--restart", (d / "a" / "ckpt").wstring()}, d, d / "log_same");
        INFO("stderr: " << c.err);
        CHECK(c.code == 0);
    }
    stopped("b");
    write_text(d / "b" / "case.toml", cavity_text() + "\n# edited after the checkpoint\n");
    {
        const Child c = run_runner({(d / "b" / "case.toml").wstring(), L"--restart", (d / "b" / "ckpt").wstring()}, d, d / "log_changed");
        CHECK(c.code == 1);
        CHECK(has(c.err, "the case file was changed since the checkpoint"));
        CHECK(has(c.err, stored));
        CHECK(has(c.err, "case.toml"));
        std::size_t hashes = 0;
        for (std::size_t i = 0, run = 0; i <= c.err.size(); ++i) {
            const bool hex = i < c.err.size() && std::isxdigit(static_cast<unsigned char>(c.err[i]));
            run = hex ? run + 1 : 0;
            if (run == 64) ++hashes;
        }
        CHECK(hashes >= 2);
        CHECK(turbolbm_api::ckpt_steps(d / "b" / "ckpt") == std::vector<std::uint64_t>{100});
        CHECK(turbolbm_api::str_of(turbolbm_api::read_toml(d / "b" / "ckpt" / "run_manifest.toml"), "run.status") == "stopped");
    }
    {
        const Child c = run_runner({(d / "b" / "case.toml").wstring(), L"--restart", (d / "b" / "ckpt").wstring(), L"--allow-changed-case"}, d, d / "log_allowed");
        INFO("stderr: " << c.err);
        CHECK(c.code == 0);
        CHECK(has(c.err, "warning"));
        CHECK(has(c.err, "stored declaration"));
    }
    stopped("c");
    {
        const Child no_steps = run_runner({L"--restart", (d / "c" / "ckpt").wstring()}, d, d / "log_nosteps");
        CHECK(no_steps.code == 2);
        const Child c = run_runner({L"--restart", (d / "c" / "ckpt").wstring(), L"--steps", L"200"}, d, d / "log_nocase");
        INFO("stderr: " << c.err);
        CHECK(c.code == 0);
        CHECK(turbolbm_api::int_of(turbolbm_api::read_toml(d / "c" / "ckpt" / "run_manifest.toml"), "run.last_step") == 200);
        CHECK(turbolbm_api::str_of(turbolbm_api::read_toml(d / "c" / "ckpt" / "run_manifest.toml"), "case.script") == "case.toml");
    }
}
TEST_CASE("runner help") {
    const fs::path d = out_dir("arch26_runner_help");
    for (const wchar_t* flag : {L"--help", L"-h"}) {
        const Child r = run_runner({flag}, d, d / (std::wstring(flag) == L"-h" ? "log_h" : "log_help"));
        CHECK(r.code == 0);
        CHECK(r.err.empty());
        for (const char* word : {"usage", "exit codes", "numerical", "target", "--allow-changed-case"}) CHECK_MESSAGE(has(r.out, word), "the help text lacks '" << word << "': " << r.out);
    }
    const Child w = run_runner({L"help"}, d, d / "log_word");
    CHECK(w.code == 1);
    CHECK(has(w.err, "help"));
}