#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "base/error.hpp"
#include "sim/api/support.hpp"

using turbolbm::Error;
using turbolbm::ErrorKind;
using turbolbm::backend::Device;
using turbolbm::backend::DeviceInfo;
using turbolbm::sim::api::open_automatic;

namespace {

DeviceInfo device(const char* name, bool cpu) {
    DeviceInfo i;
    i.name = name;
    i.is_cpu = cpu;
    return i;
}

struct Tried {
    std::vector<std::string> names;
    std::string text;
};

/* Opens nothing: notes the names, and refuses those of `refused`. */
Tried choose(const std::vector<DeviceInfo>& all, const std::vector<std::string>& refused) {
    Tried t;
    (void)open_automatic(all, [&](const DeviceInfo& d) -> std::shared_ptr<Device> {
        t.names.push_back(d.name);
        for (const std::string& r : refused)
            if (r == d.name) throw Error(ErrorKind::Device, "refused");
        return nullptr;
    }, &t.text);
    return t;
}

}

TEST_CASE("automatic device: a graphics card is taken without a warning") {
    const Tried t = choose({device("processor", true), device("card A", false), device("card B", false)}, {"card A"});
    CHECK(t.names == std::vector<std::string>{"card A", "card B"});
    CHECK(t.text.empty());
}

TEST_CASE("automatic device: a warning when the processor is taken") {
    const Tried none = choose({device("processor", true)}, {});
    CHECK(none.names == std::vector<std::string>{"processor"});
    CHECK(none.text.find("processor processor") != std::string::npos);
    CHECK(none.text.find("lists no graphics card") != std::string::npos);

    const Tried refused = choose({device("processor", true), device("card A", false)}, {"card A"});
    CHECK(refused.names == std::vector<std::string>{"card A", "processor"});
    CHECK(refused.text.find("card A: refused") != std::string::npos);
}

TEST_CASE("automatic device: no device can be opened") {
    CHECK_THROWS_AS(choose({device("card A", false)}, {"card A"}), Error);
}
