#include <ostream>

#include <doctest/doctest.h>

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "../../common/test_devices.hpp"

namespace {

using turbolbm::backend::DeviceInfo;

DeviceInfo info(const char* name, bool cpu, std::uint32_t p, std::uint32_t d) {
    DeviceInfo i;
    i.name = name;
    i.is_cpu = cpu;
    i.platform_index = p;
    i.device_index = d;
    return i;
}

const std::vector<DeviceInfo> kAll = {info("Intel(R) Core(TM) i7-14700", true, 0, 0), info("NVIDIA GeForce RTX 5050 Laptop GPU", false, 1, 0),
                                      info("Quadro RTX 4000", false, 1, 1)};

struct EnvGuard {
    std::string old;
    bool had = false;
    explicit EnvGuard(const char* value) : old(turbolbm_test::wanted_test_device()), had(!old.empty()) { set(value); }
    ~EnvGuard() { set(had ? old.c_str() : nullptr); }
    static void set(const char* v) {
#ifdef _WIN32
        _putenv_s("TURBOLBM_TEST_DEVICE", v ? v : "");
#else
        if (v) setenv("TURBOLBM_TEST_DEVICE", v, 1);
        else unsetenv("TURBOLBM_TEST_DEVICE");
#endif
    }
};

}

TEST_CASE("the variable set selects <platform>:<device> of the first device whose name contains it") {
    CHECK(turbolbm_test::resolve_devices("RTX 5050", kAll) == "1:0");
    CHECK(turbolbm_test::resolve_devices("RTX 4000", kAll) == "1:1");
    CHECK(turbolbm_test::resolve_devices("RTX", kAll) == "1:0");
    CHECK(turbolbm_test::resolve_devices("Intel", kAll) == "0:0");
}

TEST_CASE("a name that matches no device is an error naming the variable and the value") {
    bool thrown = false;
    try {
        (void)turbolbm_test::resolve_devices("NOSUCHDEVICE", kAll);
    } catch (const turbolbm::Error& e) {
        thrown = true;
        CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
        CHECK(std::string(e.what()).find("TURBOLBM_TEST_DEVICE=NOSUCHDEVICE") != std::string::npos);
    }
    CHECK(thrown);
}

TEST_CASE("the variable unset selects the first usable GPU, or the CPU runtime without one") {
    CHECK(turbolbm_test::resolve_devices("", kAll) == "auto");
    CHECK(turbolbm_test::resolve_devices("", {}) == "auto");
    const EnvGuard g(nullptr);
    CHECK(turbolbm_test::test_devices() == "auto");
}

TEST_CASE("the value cpu selects the CPU runtime") {
    CHECK(turbolbm_test::resolve_devices("cpu", kAll) == "cpu");
    const EnvGuard g("cpu");
    CHECK(turbolbm_test::test_devices() == "cpu");
}

TEST_CASE("tests that need the CPU runtime are skipped without one, unless the variable asks for it") {
    const std::vector<DeviceInfo> gpus(kAll.begin() + 1, kAll.end());
    CHECK_FALSE(turbolbm_test::lacks_cpu("", kAll));
    CHECK(turbolbm_test::lacks_cpu("", gpus));
    CHECK(turbolbm_test::lacks_cpu("RTX 5050", gpus));
    CHECK_FALSE(turbolbm_test::lacks_cpu("cpu", gpus));
}

TEST_CASE("a test that requires the CPU runtime stays on it whatever the variable names") {
    CHECK(turbolbm_test::resolve_devices("RTX 5050", kAll, true) == "cpu");
    CHECK(turbolbm_test::resolve_devices("NOSUCHDEVICE", kAll, true) == "cpu");
    const EnvGuard g("NOSUCHDEVICE");
    CHECK(turbolbm_test::test_devices(true) == "cpu");
}
