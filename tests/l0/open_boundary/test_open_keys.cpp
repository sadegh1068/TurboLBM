#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "obc_1_rig.hpp"
#include "sim/case/case.hpp"

namespace {

using namespace turbolbm_obc1;
namespace fs = std::filesystem;
namespace cs = turbolbm::sim::cases;

const std::string kHead =
    "[simulation]\nshape = [16, 12, 4]\nlattice = \"D3Q19\"\nstorage = \"f32\"\ndevices = \"auto\"\n\n[simulation.collision]\nkind = \"SRT\"\nviscosity = 0.05\n\n";

std::string face_table(const std::string& condition, const std::string& keys) { return "[[boundary]]\nface = \"x+\"\ncondition = \"" + condition + "\"\n" + keys; }

Outcome load(const std::string& name, const std::string& text) {
    const fs::path d = fs::current_path() / "test-output" / "obc_1";
    std::error_code ec;
    fs::create_directories(d, ec);
    const fs::path p = d / (name + ".toml");
    {
        std::ofstream out(p, std::ios::binary);
        REQUIRE_MESSAGE(out.good(), "cannot write " << p.string());
        out << text;
    }
    return attempt([&] {
        auto r = cs::load_case(p);
        (void)r;
    });
}

}

TEST_CASE("case file: every key of CharacteristicBoundary is accepted, alone and together") {
    const std::vector<std::string> alone = {"", "sigma = 0.4\n", "length = 80.0\n", "mach = 0.1\n", "density = 1.0\n", "tangential_rate = 0.002\n"};
    for (std::size_t i = 0; i < alone.size(); ++i) check_accepted(load("keys_alone_" + std::to_string(i), kHead + face_table("CharacteristicBoundary", alone[i])), "keys: " + alone[i]);
    check_accepted(load("keys_all", kHead + face_table("CharacteristicBoundary", "sigma = 0.4\nlength = 80.0\nmach = 0.1\ndensity = 1.0\ntangential_rate = 0.002\n")), "all keys");
    check_accepted(load("keys_edges", kHead + face_table("CharacteristicBoundary", "sigma = 0.0\nmach = 0.0\ntangential_rate = 0.0\n")), "sigma = 0, tangential_rate = 0");
    check_accepted(load("keys_edges_hi", kHead + face_table("CharacteristicBoundary", "tangential_rate = 1.0\nsigma = 0.1\nlength = 200.0\n")), "tangential_rate = 1");
}

TEST_CASE("case file: the keys are in the schema, and a key of this condition on another condition is refused") {
    const std::vector<std::string>& keys = cs::schema_keys();
    for (const char* k : {"boundary.sigma", "boundary.length", "boundary.mach", "boundary.density", "boundary.tangential_rate"})
        CHECK_MESSAGE(std::find(keys.begin(), keys.end(), k) != keys.end(), k << " is not in schema_keys()");
    for (const char* k : {"sigma = 0.4\n", "length = 80.0\n", "mach = 0.1\n", "tangential_rate = 0.002\n"}) {
        const Outcome r = load("other_condition", kHead + face_table("Wall", k));
        check_refused(r, std::string("boundary.") + std::string(k).substr(0, std::string(k).find(' ')), std::string("Wall with ") + k);
        const Outcome p = load("other_condition2", kHead + face_table("PressureOutlet", k));
        check_refused(p, std::string("boundary.") + std::string(k).substr(0, std::string(k).find(' ')), std::string("PressureOutlet with ") + k);
    }
}

TEST_CASE("case file: unknown key, velocity and temperature are refused in the existing key-error forms") {
    {
        const Outcome r = load("unknown_key", kHead + face_table("CharacteristicBoundary", "sgima = 0.4\n"));
        check_refused(r, "unknown key 'boundary.sgima'", "unknown key");
    }
    for (const char* k : {"velocity = [0.0, 0.0, 0.0]\n", "temperature = 1.0\n"}) {
        const Outcome r = load("not_applicable", kHead + face_table("CharacteristicBoundary", k));
        const std::string key = std::string("boundary.") + std::string(k).substr(0, std::string(k).find(' '));
        check_refused(r, key, std::string("CharacteristicBoundary with ") + k);
        if (r.thrown) CHECK_MESSAGE(contains(r.message, "CharacteristicBoundary"), "the message does not name the condition: " << r.message);
    }
}

TEST_CASE("case file: values out of range are refused naming its requirement code, a wrong type names the key") {
    struct Bad {
        const char* keys;
        const char* what;
    };
    const Bad bad[] = {{"sigma = -0.1\n", "sigma < 0"},         {"length = 0.0\n", "length = 0"},           {"length = -3.0\n", "length < 0"},
                       {"mach = -0.1\n", "mach < 0"},           {"mach = 1.0\n", "mach = 1"},               {"mach = 1.5\n", "mach > 1"},
                       {"density = 0.0\n", "density = 0"},      {"density = -1.0\n", "density < 0"},         {"tangential_rate = 1.5\n", "tangential_rate > 1"},
                       {"tangential_rate = -0.1\n", "tangential_rate < 0"}};
    for (const Bad& b : bad) check_refused(load("bad_value", kHead + face_table("CharacteristicBoundary", b.keys)), "OPEN-5", b.what);
    check_refused(load("bad_type", kHead + face_table("CharacteristicBoundary", "sigma = \"high\"\n")), "boundary.sigma", "text for sigma");
    check_refused(load("bad_type2", kHead + face_table("CharacteristicBoundary", "length = [1.0, 2.0]\n")), "boundary.length", "a list for length");
}

TEST_CASE("C++ declaration: FaceCondition with kind CharacteristicBoundary is accepted by Simulation::boundary, bad values are refused") {
    const ol::Options o = options({16, 12, 4});
    check_accepted(attempt([&] {
                       ol::Simulation sim(o);
                       sim.boundary("x+", open_face());
                       sim.boundary("x-", open_face(0.4, 80.0, 0.1, 1.0, 0.002));
                   }),
                   "defaults and all members");
    struct Bad {
        const char* what;
        ol::FaceCondition c;
    };
    const Bad bad[] = {{"sigma < 0", open_face(-0.1)},
                       {"length = 0", open_face(0.25, 0.0)},
                       {"length < 0", open_face(0.25, -1.0)},
                       {"mach < 0", open_face(0.25, std::nullopt, -0.1)},
                       {"mach = 1", open_face(0.25, std::nullopt, 1.0)},
                       {"density = 0", open_face(0.25, std::nullopt, 0.0, 0.0)},
                       {"tangential_rate > 1", open_face(0.25, std::nullopt, 0.0, 1.0, 1.5)},
                       {"tangential_rate < 0", open_face(0.25, std::nullopt, 0.0, 1.0, -0.5)}};
    for (const Bad& b : bad) {
        const Outcome r = attempt([&] {
            ol::Simulation sim(o);
            sim.boundary("x+", b.c);
        });
        check_refused(r, "OPEN-5", b.what);
    }
}
