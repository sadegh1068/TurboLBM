#include <ostream>

#include <doctest/doctest.h>

#include <csignal>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "sim/core/run/control.hpp"
#include "../../common/text_util.hpp"

namespace fs = std::filesystem;
namespace run = turbolbm::sim::run;

namespace {

using turbolbm::test::fresh_dir;

void touch(const fs::path& p) { std::ofstream(p, std::ios::binary) << "stop\n"; }

volatile int g_hook_calls = 0;
void test_hook(int) { g_hook_calls = g_hook_calls + 1; }
void own_handler(int sig) { std::signal(sig, &own_handler); }

volatile int g_passed_on = 0;
volatile int g_passed_signal = 0;
void counting_handler(int sig) {
    g_passed_on = g_passed_on + 1;
    g_passed_signal = sig;
    std::signal(sig, &counting_handler);
}

using Handler = void (*)(int);

struct CwdGuard {
    fs::path saved = fs::current_path();
    ~CwdGuard() {
        std::error_code ec;
        fs::current_path(saved, ec);
    }
};

}

TEST_CASE("progress line remaining time from the rate of the window") {
    turbolbm::sim::RunStats rs;
    rs.step = 5100;
    rs.steps = 100;
    rs.cells = 1000;
    rs.wall_seconds = 1.0;
    rs.host_seconds = 0.1;
    const std::string line = run::progress_line(5100, 10000, rs, 1000.0, 1000000);
    CHECK(line.find("remaining 49.0 s") != std::string::npos);
    CHECK(line.find("elapsed 1000.0 s") != std::string::npos);

    turbolbm::sim::RunStats none = rs;
    none.steps = 0;
    CHECK(run::progress_line(100, 1000, none, 5.0, 0).find("remaining 0.0 s") != std::string::npos);
    none = rs;
    none.wall_seconds = 0.0;
    const std::string l2 = run::progress_line(100, 1000, none, 5.0, 0);
    CHECK(l2.find("remaining 0.0 s") != std::string::npos);
    CHECK(l2.find("nan") == std::string::npos);
    CHECK(l2.find("inf") == std::string::npos);

    CHECK(run::progress_line(1200, 1000, rs, 5.0, 0).find("remaining 0.0 s") != std::string::npos);
}

TEST_CASE("progress line has no negative number and is never cut") {
    turbolbm::sim::RunStats rs;
    rs.step = 500;
    rs.steps = 500;
    rs.cells = 98400;
    rs.wall_seconds = 4.0;
    rs.host_seconds = 0.124;
    const std::string neg = run::progress_line(500, 1000, rs, -5.0, 1200000);
    CHECK(neg.find('-') == std::string::npos);
    CHECK(neg.find("elapsed 0.0 s") != std::string::npos);

    turbolbm::sim::RunStats huge;
    huge.step = 1000;
    huge.steps = 1000;
    huge.cells = 10000000000000000ULL;
    huge.wall_seconds = 1.0;
    huge.host_seconds = 0.01;
    const std::string line = run::progress_line(1000, 2000, huge, 1.0, 1200000);
    CHECK(line.find("e+13 MLUPS") != std::string::npos);
    CHECK(line.find("remaining 1.0 s") != std::string::npos);
    CHECK(line.find("device 1.2 MB") != std::string::npos);
    CHECK(line.size() > 10);
    CHECK(line.rfind("host 1.0 %") == line.size() - 10);
}

TEST_CASE("relative output directory is made absolute in the constructor") {
    CwdGuard guard;
    const fs::path rel = fs::path("test-output") / "io24_relative";
    std::error_code ec;
    fs::remove_all(rel, ec);
    fs::create_directories(rel / "elsewhere");
    const fs::path abs_dir = fs::absolute(rel);
    run::StopControl sc(rel);
    fs::current_path(abs_dir / "elsewhere");
    CHECK_FALSE(sc.poll());
    touch(abs_dir / "STOP");
    CHECK(sc.poll());
    CHECK_FALSE(fs::exists(abs_dir / "STOP"));
}

TEST_CASE("only one StopControl is installed per process") {
    const fs::path dir = fresh_dir("io24_one_installed");
    const Handler outer = std::signal(SIGINT, &own_handler);
    REQUIRE(outer != SIG_ERR);
    run::StopControl a(dir), b(dir);
    a.install();
    bool threw = false;
    try {
        b.install();
    } catch (const turbolbm::Error&) {
        threw = true;
    } catch (...) {
        FAIL("install() threw something other than turbolbm::Error");
    }
    CHECK(threw);
    CHECK_FALSE(a.poll());
    run::StopControl::set_abort_hook(&test_hook);
    g_hook_calls = 0;
    std::raise(SIGINT);
    CHECK(a.poll());
    CHECK(g_hook_calls == 0);
    a.uninstall();
    CHECK(std::signal(SIGINT, SIG_DFL) == &own_handler);
    std::signal(SIGINT, &own_handler);
    b.install();
    b.uninstall();
    CHECK(std::signal(SIGINT, SIG_DFL) == &own_handler);
    (void)outer;
}

TEST_CASE("an ignored signal stays ignored") {
    const fs::path dir = fresh_dir("io24_ignored");
    REQUIRE(std::signal(SIGINT, SIG_IGN) != SIG_ERR);
    run::StopControl sc(dir);
    sc.install();
    std::raise(SIGINT);
    CHECK_FALSE(sc.poll());
    sc.uninstall();
    CHECK(std::signal(SIGINT, SIG_DFL) == SIG_IGN);
    touch(dir / "STOP");
    run::StopControl sc2(dir);
    CHECK(sc2.poll());
}

TEST_CASE("stop reason") {
    const fs::path dir = fresh_dir("io24_reason");
    run::StopControl::set_abort_hook(&test_hook);
    g_hook_calls = 0;
    {
        run::StopControl sc(dir);
        sc.install();
        CHECK(sc.reason() == run::StopReason::none);
        CHECK_FALSE(sc.poll());
        CHECK(sc.reason() == run::StopReason::none);
        touch(dir / "STOP");
        CHECK(sc.poll());
        CHECK(sc.reason() == run::StopReason::file);
        sc.uninstall();
    }
    {
        run::StopControl sc(dir);
        sc.install();
        CHECK(sc.reason() == run::StopReason::none);
        std::raise(SIGINT);
        CHECK(sc.poll());
        CHECK(sc.reason() == run::StopReason::signal);
        sc.uninstall();
    }
    CHECK(g_hook_calls == 0);
}

TEST_CASE("the handler of the test is back after a signal right before uninstall") {
    const fs::path dir = fresh_dir("io24_late_signal");
    run::StopControl::set_abort_hook(&test_hook);
    g_hook_calls = 0;
    REQUIRE(std::signal(SIGINT, &own_handler) != SIG_ERR);
    run::StopControl sc(dir);
    sc.install();
    std::raise(SIGINT);
    sc.uninstall();
    CHECK(std::signal(SIGINT, SIG_DFL) == &own_handler);
    CHECK(g_hook_calls == 0);
}

TEST_CASE("a signal that no poll has seen reaches the handler from before exactly once") {
    std::vector<int> signals{SIGINT};
#ifdef SIGBREAK
    signals.push_back(SIGBREAK);
#endif
    run::StopControl::set_abort_hook(&test_hook);
    for (const int sig : signals) {
        CAPTURE(sig);
        const Handler outer = std::signal(sig, &counting_handler);
        REQUIRE(outer != SIG_ERR);
        for (const std::string& when : std::vector<std::string>{"never", "after the last poll", "after a STOP file", "before a poll"}) {
            CAPTURE(when);
            const fs::path dir = fresh_dir("io24_passed_on");
            g_hook_calls = 0;
            g_passed_on = 0;
            g_passed_signal = 0;
            run::StopControl sc(dir);
            sc.install();
            if (when == "after a STOP file") touch(dir / "STOP");
            CHECK(sc.poll() == (when == "after a STOP file"));
            if (when != "never") std::raise(sig);
            CHECK(g_passed_on == 0);
            if (when == "before a poll") CHECK(sc.poll());
            sc.uninstall();
            const bool unseen = when == "after the last poll" || when == "after a STOP file";
            CHECK(g_passed_on == (unseen ? 1 : 0));
            CHECK(g_passed_signal == (unseen ? sig : 0));
            CHECK(g_hook_calls == 0);
            sc.uninstall();
            CHECK(g_passed_on == (unseen ? 1 : 0));
        }
        CHECK(std::signal(sig, outer) == &counting_handler);
    }
}
