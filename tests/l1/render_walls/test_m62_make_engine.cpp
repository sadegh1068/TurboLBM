#include "m6_2_rig.hpp"

namespace {

using namespace turbolbm_m62;

#if M62_HAVE_ENGINE

struct Outcome {
    bool built = false;
    bool invalid_argument = false;
    std::string message;
};

Outcome try_make(const U3& blocks, const std::array<bool, 3>& periodic_arg, const std::optional<std::array<bool, 3>>& opt_periodic) {
    be::Device* dev = &be::test_device();
    turbolbm::sim::DriverOptions opt;
    opt.periodic = opt_periodic;
    Outcome o;
    try {
        auto eng = sa::make_engine(blocks, periodic_arg, std::span<be::Device* const>(&dev, 1), turbolbm_m61b::modules(), scene_config({16, 16, 16}), opt);
        o.built = eng != nullptr;
    } catch (const turbolbm::Error& e) {
        o.invalid_argument = e.kind() == turbolbm::ErrorKind::InvalidArgument;
        o.message = e.what();
    }
    return o;
}

#endif

}

TEST_CASE("make_engine refuses DriverOptions::periodic that differs from its periodic argument (F4)") {
#if M62_HAVE_ENGINE
    const std::array<bool, 3> arg{true, false, true};
    const std::array<std::array<bool, 3>, 4> different{{{false, false, true}, {true, true, true}, {false, true, false}, {true, false, false}}};
    for (const U3& blocks : {U3{1, 1, 1}, U3{2, 2, 2}}) {
        INFO("blocks " << blocks[0] << "x" << blocks[1] << "x" << blocks[2]);
        for (const auto& d : different) {
            INFO("option " << d[0] << d[1] << d[2] << " argument " << arg[0] << arg[1] << arg[2]);
            const Outcome o = try_make(blocks, arg, d);
            CHECK_MESSAGE(!o.built, "an engine was built although DriverOptions::periodic differs from the periodic argument");
            CHECK_MESSAGE(o.invalid_argument, "the refusal is not turbolbm::Error of kind InvalidArgument: " << o.message);
            CHECK_MESSAGE(o.message.find("DEV-1") != std::string::npos, "the message does not name DEV-1: " << o.message);
            CHECK_MESSAGE(o.message.find("periodic") != std::string::npos, "the message does not name periodic: " << o.message);
        }
        const Outcome same = try_make(blocks, arg, arg);
        CHECK_MESSAGE(same.built, "equal flags were refused: " << same.message);
        const Outcome unset = try_make(blocks, arg, std::nullopt);
        CHECK_MESSAGE(unset.built, "an unset DriverOptions::periodic was refused: " << unset.message);
        const Outcome all_false = try_make(blocks, {false, false, false}, std::array<bool, 3>{false, false, false});
        CHECK_MESSAGE(all_false.built, "equal non-periodic flags were refused: " << all_false.message);
    }
#else
    M62_NEED_ENGINE();
#endif
}
