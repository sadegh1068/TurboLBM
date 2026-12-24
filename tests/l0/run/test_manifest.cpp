#include <ostream>

#include <doctest/doctest.h>

#include <toml++/toml.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "sim/core/run/manifest.hpp"
#include "../../common/text_util.hpp"

namespace fs = std::filesystem;
namespace run = turbolbm::sim::run;

namespace {

using turbolbm::test::fresh_dir;

std::string read_bytes(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    REQUIRE_MESSAGE(in.good(), "cannot open " << p.string());
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void write_bytes(const fs::path& p, const std::string& s) {
    fs::create_directories(p.parent_path());
    std::ofstream out(p, std::ios::binary);
    out.write(s.data(), static_cast<std::streamsize>(s.size()));
}

toml::table load(const fs::path& dir) {
    const fs::path f = dir / "run_manifest.toml";
    REQUIRE_MESSAGE(fs::exists(f), "no run_manifest.toml in " << dir.string());
    try {
        return toml::parse_file(f.string());
    } catch (const toml::parse_error& e) {
        FAIL("run_manifest.toml is not valid TOML: " << e.description());
    }
    return {};
}

const toml::table& tbl(const toml::table& t, std::string_view name) {
    const toml::table* p = t.get_as<toml::table>(name);
    REQUIRE_MESSAGE(p != nullptr, "missing table [" << name << "]");
    return *p;
}

template <class T>
T get(const toml::table& t, std::string_view table, std::string_view key) {
    const toml::table& tt = tbl(t, table);
    const toml::value<T>* v = tt.get_as<T>(key);
    REQUIRE_MESSAGE(v != nullptr, "missing or wrongly typed key " << table << "." << key);
    return v->get();
}

bool has(const toml::table& t, std::string_view table, std::string_view key) {
    const toml::table* tt = t.get_as<toml::table>(table);
    return tt != nullptr && tt->contains(key);
}

std::vector<std::int64_t> ints(const toml::table& t, std::string_view table, std::string_view key) {
    const toml::table& tt = tbl(t, table);
    const toml::array* a = tt.get_as<toml::array>(key);
    REQUIRE_MESSAGE(a != nullptr, "missing array " << table << "." << key);
    std::vector<std::int64_t> out;
    for (const toml::node& n : *a) {
        const toml::value<std::int64_t>* v = n.as_integer();
        REQUIRE(v != nullptr);
        out.push_back(v->get());
    }
    return out;
}

const toml::array& block_array(const toml::table& t) {
    const toml::array* a = t.get_as<toml::array>("block");
    REQUIRE_MESSAGE(a != nullptr, "missing [[block]]");
    return *a;
}

const toml::table& block_with_index(const toml::table& t, std::int64_t i) {
    for (const toml::node& n : block_array(t)) {
        const toml::table* b = n.as_table();
        REQUIRE(b != nullptr);
        const toml::value<std::int64_t>* v = b->get_as<std::int64_t>("index");
        if (v != nullptr && v->get() == i) return *b;
    }
    FAIL("no [[block]] with index " << i);
    return *t.get_as<toml::table>("block");
}

std::vector<std::string> names_in(const fs::path& dir) {
    std::vector<std::string> out;
    for (const auto& e : fs::directory_iterator(dir)) out.push_back(e.path().filename().string());
    std::sort(out.begin(), out.end());
    return out;
}

std::string sha(const std::string& s) { return run::sha256_hex(std::as_bytes(std::span<const char>(s.data(), s.size()))); }

template <class F>
std::string io25_message(F&& f) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        return e.what();
    } catch (...) {
        FAIL("threw something other than turbolbm::Error");
    }
    FAIL("expected a turbolbm::Error, none thrown");
    return {};
}

const char kScriptLit[] = "print(\"cavity\")\r\nx = 1\0\xff\xfe\nend";
const std::string kScript(kScriptLit, sizeof(kScriptLit) - 1);
const char* const kScriptSha = "49f2da8cb58c1c7d895c67dee391f39a3fb94d2eda8f3a4efdeac481a9a1ccf2";

const char* const kModelBody =
    "storage = \"f32\"\n"
    "modules = [\"collision.srt\", \"boundary.bounce\", \"observe.health\"]\n"
    "deterministic = true\n"
    "f16s = \"hardware\"\n"
    "params = { omega = { values = [1.8], fold = false }, nu = { values = [0.30000000000000004], fold = true } }";

const char* const kGridBody = "shape = [64, 32, 1]\n";

const char* const kBlocksText =
    "[[block]]\nindex = 0\nowned = [32, 32, 1]\noffset = [0, 0, 0]\nsplit = [0, 0, 0]\nhalo = 0\ndevice = 0\n\n"
    "[[block]]\nindex = 1\nowned = [32, 32, 1]\noffset = [32, 0, 0]\nsplit = [1, 0, 0]\nhalo = 1\ndevice = 1";

run::Manifest full_manifest(const fs::path& script) {
    run::Manifest m;
    m.code_version = "9.8.7-test";
    m.started_utc = "2026-11-19T10:15:30Z";
    m.ended_utc = "2026-11-19T11:45:59Z";
    m.status = "stopped";
    m.last_step = 12345678901ULL;
    m.message = "stopped at the end of a chunk";
    m.model_table = kModelBody;
    m.grid_table = kGridBody;
    m.blocks_table = kBlocksText;
    run::DeviceRecord d0;
    d0.platform_index = 1; d0.device_index = 0; d0.name = "NVIDIA Quadro RTX 4000"; d0.vendor = "NVIDIA Corporation"; d0.driver = "551.23"; d0.platform = "NVIDIA CUDA"; d0.is_cpu = false;
    run::DeviceRecord d1;
    d1.platform_index = 0; d1.device_index = 2; d1.name = "cpu-test-device"; d1.vendor = "GenuineIntel"; d1.driver = "2024.1"; d1.platform = "Portable CPU"; d1.is_cpu = true;
    m.devices = {d0, d1};
    m.deterministic = true;
    m.correctly_rounded_divide_sqrt = false;
    m.build_options = "-cl-std=CL1.2 -DTURBOLBM_X=1";
    m.storage_selftest = "storage self-test: f16s hardware, 65536 patterns, 0 faults";
    m.health_enabled = false;
    m.health_interval = 250;
    m.velocity_limit = 0.4;
    turbolbm::sim::HealthReport h;
    h.step = 4000; h.block = 1; h.invalid = 3; h.fast = 9;
    h.first_invalid = std::array<std::uint32_t, 3>{4, 5, 6};
    h.first_fast = std::array<std::uint32_t, 3>{7, 8, 9};
    m.health_stop = h;
    m.units_m_kg_s = std::array<double, 3>{1.0e-3, 1.0, 0.1 + 0.2};
    m.case_script = script;
    return m;
}

}

TEST_CASE("manifest keys") {
    const fs::path dir = fresh_dir("io25_manifest_keys");
    const fs::path script = dir / "src dir" / "my case.py";
    write_bytes(script, kScript);
    REQUIRE(read_bytes(script).size() == 29);
    const run::Manifest m = full_manifest(script);
    const fs::path out = dir / "out";
    fs::create_directories(out);
    run::write_manifest(out, m);
    const toml::table t = load(out);

    CHECK(get<std::string>(t, "run", "code_version") == "9.8.7-test");
    CHECK(get<std::string>(t, "run", "started_utc") == "2026-11-19T10:15:30Z");
    CHECK(get<std::string>(t, "run", "ended_utc") == "2026-11-19T11:45:59Z");
    CHECK(get<std::string>(t, "run", "status") == "stopped");
    CHECK(get<std::int64_t>(t, "run", "last_step") == 12345678901LL);
    CHECK(get<std::string>(t, "run", "message") == "stopped at the end of a chunk");

    toml::table model_expected, grid_expected;
    model_expected = toml::parse(std::string(kModelBody));
    grid_expected = toml::parse(std::string(kGridBody));
    CHECK((tbl(t, "model") == model_expected));
    CHECK((tbl(t, "grid") == grid_expected));
    CHECK(get<std::string>(t, "model", "storage") == "f32");
    CHECK(ints(t, "grid", "shape") == std::vector<std::int64_t>{64, 32, 1});

    REQUIRE(block_array(t).size() == 2);
    const toml::table& b0 = block_with_index(t, 0);
    const toml::table& b1 = block_with_index(t, 1);
    CHECK(b0.get_as<std::int64_t>("device")->get() == 0);
    CHECK(b1.get_as<std::int64_t>("device")->get() == 1);
    CHECK(b1.get_as<toml::array>("offset")->size() == 3);
    CHECK(b1.get_as<std::int64_t>("halo")->get() == 1);

    const toml::array* devs = t.get_as<toml::array>("device");
    REQUIRE(devs != nullptr);
    REQUIRE(devs->size() == 2);
    const toml::table& dv0 = *(*devs)[0].as_table();
    const toml::table& dv1 = *(*devs)[1].as_table();
    CHECK(dv0.get_as<std::int64_t>("platform_index")->get() == 1);
    CHECK(dv0.get_as<std::int64_t>("device_index")->get() == 0);
    CHECK(dv0.get_as<std::string>("name")->get() == "NVIDIA Quadro RTX 4000");
    CHECK(dv0.get_as<std::string>("vendor")->get() == "NVIDIA Corporation");
    CHECK(dv0.get_as<std::string>("driver")->get() == "551.23");
    CHECK(dv0.get_as<std::string>("platform")->get() == "NVIDIA CUDA");
    CHECK(dv0.get_as<bool>("is_cpu")->get() == false);
    CHECK(dv1.get_as<std::int64_t>("platform_index")->get() == 0);
    CHECK(dv1.get_as<std::int64_t>("device_index")->get() == 2);
    CHECK(dv1.get_as<std::string>("name")->get() == "cpu-test-device");
    CHECK(dv1.get_as<std::string>("platform")->get() == "Portable CPU");
    CHECK(dv1.get_as<bool>("is_cpu")->get() == true);

    CHECK(get<bool>(t, "floating_point", "deterministic") == true);
    CHECK(get<std::string>(t, "floating_point", "contraction") == "off");
    CHECK(get<std::string>(t, "floating_point", "build_options") == "-cl-std=CL1.2 -DTURBOLBM_X=1");
    CHECK(get<bool>(t, "floating_point", "correctly_rounded_divide_sqrt") == false);
    CHECK(get<std::string>(t, "floating_point", "storage_selftest") == "storage self-test: f16s hardware, 65536 patterns, 0 faults");

    CHECK(get<bool>(t, "health", "enabled") == false);
    CHECK(get<std::int64_t>(t, "health", "interval") == 250);
    CHECK(get<double>(t, "health", "velocity_limit") == 0.4);
    CHECK(get<std::int64_t>(t, "health", "step") == 4000);
    CHECK(get<std::int64_t>(t, "health", "block") == 1);
    CHECK(ints(t, "health", "cell") == std::vector<std::int64_t>{4, 5, 6});

    CHECK(get<double>(t, "units", "m") == 1.0e-3);
    CHECK(get<double>(t, "units", "kg") == 1.0);
    CHECK(get<double>(t, "units", "s") == 0.1 + 0.2);

    CHECK(get<std::string>(t, "case", "script") == "my case.py");
    CHECK(get<std::string>(t, "case", "sha256") == kScriptSha);
    CHECK(read_bytes(out / "case" / "my case.py") == kScript);
    CHECK(sha(kScript) == kScriptSha);
}

TEST_CASE("manifest keys of a running minimal manifest") {
    const fs::path dir = fresh_dir("io25_manifest_minimal");
    run::Manifest m;
    run::write_manifest(dir, m);
    const toml::table t = load(dir);
    CHECK(get<std::string>(t, "run", "code_version") == std::string(run::kCodeVersion));
    CHECK(std::string(run::kCodeVersion) == "0.1.0");
    CHECK(get<std::string>(t, "run", "status") == "running");
    CHECK(get<std::int64_t>(t, "run", "last_step") == 0);
    CHECK_FALSE(has(t, "run", "ended_utc"));
    CHECK(t.contains("model"));
    CHECK(t.contains("grid"));
    CHECK(get<bool>(t, "floating_point", "deterministic") == true);
    CHECK(get<std::string>(t, "floating_point", "contraction") == "off");
    CHECK(get<bool>(t, "floating_point", "correctly_rounded_divide_sqrt") == true);
    CHECK(get<bool>(t, "health", "enabled") == true);
    CHECK(get<std::int64_t>(t, "health", "interval") == 1000);
    CHECK(get<double>(t, "health", "velocity_limit") == 0.5773502691896258);
    CHECK_FALSE(has(t, "health", "step"));
    CHECK_FALSE(has(t, "health", "block"));
    CHECK_FALSE(has(t, "health", "cell"));
    CHECK_FALSE(t.contains("units"));
    CHECK_FALSE(t.contains("case"));
    CHECK_FALSE(t.contains("device"));
    CHECK_FALSE(fs::exists(dir / "case"));
}

TEST_CASE("contraction follows the deterministic flag") {
    const fs::path dir = fresh_dir("io25_manifest_contraction");
    run::Manifest m;
    m.deterministic = false;
    run::write_manifest(dir, m);
    const toml::table t = load(dir);
    CHECK(get<bool>(t, "floating_point", "deterministic") == false);
    CHECK(get<std::string>(t, "floating_point", "contraction") == "on");
}

TEST_CASE("health stop without an invalid cell reports the first fast cell") {
    const fs::path dir = fresh_dir("io25_manifest_health_fast");
    run::Manifest m;
    turbolbm::sim::HealthReport h;
    h.step = 777; h.block = 0; h.invalid = 0; h.fast = 2;
    h.first_fast = std::array<std::uint32_t, 3>{1, 2, 3};
    m.health_stop = h;
    run::write_manifest(dir, m);
    const toml::table t = load(dir);
    CHECK(get<std::int64_t>(t, "health", "step") == 777);
    CHECK(get<std::int64_t>(t, "health", "block") == 0);
    CHECK(ints(t, "health", "cell") == std::vector<std::int64_t>{1, 2, 3});
}

TEST_CASE("text and number round trip") {
    const fs::path dir = fresh_dir("io25_manifest_text");
    run::Manifest m;
    m.message = "quote \" backslash \\ tab \t newline \n unicode \xC3\xA9 end";
    m.build_options = "-DNAME=\"a b\" -I C:\\dir with space\\inc";
    m.storage_selftest = "line with 'single' quotes and a # hash";
    m.started_utc = "2026-01-02T03:04:05Z";
    m.velocity_limit = 0.1 + 0.2;
    m.units_m_kg_s = std::array<double, 3>{1.0 / 3.0, 1.0e-300, 123456789.12345678};
    run::write_manifest(dir, m);
    const toml::table t = load(dir);
    CHECK(get<std::string>(t, "run", "message") == m.message);
    CHECK(get<std::string>(t, "floating_point", "build_options") == m.build_options);
    CHECK(get<std::string>(t, "floating_point", "storage_selftest") == m.storage_selftest);
    CHECK(get<std::string>(t, "run", "started_utc") == "2026-01-02T03:04:05Z");
    CHECK(get<double>(t, "health", "velocity_limit") == 0.1 + 0.2);
    CHECK(get<double>(t, "units", "m") == 1.0 / 3.0);
    CHECK(get<double>(t, "units", "kg") == 1.0e-300);
    CHECK(get<double>(t, "units", "s") == 123456789.12345678);

    run::Manifest u;
    u.velocity_limit = std::numeric_limits<double>::infinity();
    const fs::path dir2 = fresh_dir("io25_manifest_inf");
    run::write_manifest(dir2, u);
    const toml::table t2 = load(dir2);
    const double v = get<double>(t2, "health", "velocity_limit");
    CHECK(std::isinf(v));
    CHECK(v > 0.0);
}

TEST_CASE("case script is copied byte for byte and recorded") {
    const fs::path dir = fresh_dir("io25_manifest_case");
    const fs::path script = dir / "elsewhere" / "run_cavity.py";
    write_bytes(script, kScript);
    run::Manifest m;
    m.case_script = script;
    const fs::path out = dir / "out";
    fs::create_directories(out);
    run::write_manifest(out, m);
    CHECK(read_bytes(out / "case" / "run_cavity.py") == kScript);
    toml::table t = load(out);
    CHECK(get<std::string>(t, "case", "script") == "run_cavity.py");
    CHECK(get<std::string>(t, "case", "sha256") == kScriptSha);

    m.status = "completed";
    m.ended_utc = "2026-11-19T12:00:00Z";
    run::write_manifest(out, m);
    CHECK(read_bytes(out / "case" / "run_cavity.py") == kScript);
    t = load(out);
    CHECK(get<std::string>(t, "case", "sha256") == kScriptSha);
    CHECK(get<std::string>(t, "run", "status") == "completed");
    CHECK(names_in(out / "case") == std::vector<std::string>{"run_cavity.py"});
}

TEST_CASE("sha256 FIPS 180-4 vectors") {
    CHECK(sha("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    CHECK(sha(std::string(1000000, 'a')) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    std::vector<std::string> seen;
    for (std::size_t n : {55u, 56u, 63u, 64u, 65u}) {
        const std::string h = sha(std::string(n, 'x'));
        CHECK(h.size() == 64);
        CHECK(std::all_of(h.begin(), h.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); }));
        CHECK(std::find(seen.begin(), seen.end(), h) == seen.end());
        seen.push_back(h);
    }
}

TEST_CASE("atomic rewrite") {
    const fs::path dir = fresh_dir("io25_manifest_atomic");
    run::Manifest m;
    m.status = "running";
    m.started_utc = "2026-11-19T10:00:00Z";
    run::write_manifest(dir, m);
    {
        const toml::table t = load(dir);
        CHECK(get<std::string>(t, "run", "status") == "running");
        CHECK_FALSE(has(t, "run", "ended_utc"));
    }
    CHECK(names_in(dir) == std::vector<std::string>{"run_manifest.toml"});

    m.status = "completed";
    m.last_step = 1000;
    m.ended_utc = "2026-11-19T10:05:00Z";
    run::write_manifest(dir, m);
    const toml::table t = load(dir);
    CHECK(get<std::string>(t, "run", "status") == "completed");
    CHECK(get<std::int64_t>(t, "run", "last_step") == 1000);
    CHECK(get<std::string>(t, "run", "ended_utc") == "2026-11-19T10:05:00Z");
    CHECK(get<std::string>(t, "run", "started_utc") == "2026-11-19T10:00:00Z");
    const std::vector<std::string> names = names_in(dir);
    CHECK(names == std::vector<std::string>{"run_manifest.toml"});
    for (const std::string& n : names) CHECK(n.find("tmp") == std::string::npos);
}

TEST_CASE("refusals leave the previous manifest in place") {
    const fs::path dir = fresh_dir("io25_manifest_refusals");
    run::Manifest good;
    good.message = "first";
    run::write_manifest(dir, good);
    const std::string before = read_bytes(dir / "run_manifest.toml");
    const std::vector<std::string> names_before = names_in(dir);

    auto refuse = [&](const run::Manifest& bad, const char* what) {
        INFO(what);
        const std::string msg = io25_message([&] { run::write_manifest(dir, bad); });
        CHECK(msg.rfind("IO-25", 0) == 0);
        CHECK(read_bytes(dir / "run_manifest.toml") == before);
        CHECK(names_in(dir) == names_before);
    };

    run::Manifest b = good;
    b.status = "finished";
    refuse(b, "status outside the four names");

    b = good;
    b.status = "";
    refuse(b, "empty status");

    b = good;
    b.case_script = dir / "no_such_script.py";
    refuse(b, "case script that does not exist");

    b = good;
    b.model_table = "storage = = \"f32\"\n";
    refuse(b, "model body that is not TOML");

    b = good;
    b.grid_table = "shape = [64, 32\n";
    refuse(b, "grid body that is not TOML");

    b = good;
    b.model_table = "[run]\nstatus = \"hijacked\"\n";
    refuse(b, "model body that redefines [run]");

    for (const char* s : {"running", "completed", "stopped", "failed"}) {
        run::Manifest ok = good;
        ok.status = s;
        run::write_manifest(dir, ok);
        CHECK(get<std::string>(load(dir), "run", "status") == s);
    }

    CHECK_FALSE(fs::exists(dir / "case" / "no_such_script.py"));
}
