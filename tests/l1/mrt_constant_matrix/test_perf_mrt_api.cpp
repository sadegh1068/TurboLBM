#include <ostream>

#include <doctest/doctest.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "../../common/test_devices.hpp"
#include "backend/backend.hpp"
#include "l1_device.hpp"
#include "model/collision/mrt.hpp"
#include "model/lattice/lattice.hpp"
#include "turbolbm/turbolbm.hpp"

namespace {

namespace ol = turbolbm;
namespace fs = std::filesystem;
namespace md = turbolbm::model;

fs::path fresh_out(const std::string& name) {
    const fs::path p = fs::current_path() / "test-output" / "perf_mrt" / name;
    std::error_code ec;
    fs::remove_all(p, ec);
    fs::create_directories(p);
    return p;
}

constexpr double kNu = 0.05;

ol::Options options(const std::string& storage, std::array<std::uint32_t, 3> blocks) {
    ol::Options o;
    o.shape = {16, 8, 12};
    o.lattice = "D3Q19";
    o.collision.kind = "MRT";
    o.collision.viscosity = kNu;
    o.storage = storage;
    o.devices = turbolbm_test::test_devices();
    o.blocks = blocks;
    return o;
}

void declare(ol::Simulation& s) {
    ol::FaceCondition wall;
    wall.kind = "Wall";
    ol::FaceCondition lid;
    lid.kind = "MovingWall";
    lid.velocity = {0.05, 0.0, 0.0};
    s.boundary("y-", wall);
    s.boundary("y+", lid);
    ol::ShapeSpec sphere;
    sphere.type = "Sphere";
    sphere.args = {{"center", {8.0, 4.0, 6.0}}, {"radius", {2.5}}};
    (void)s.geometry_add(sphere, "wall");
    s.add_body_force({2e-5, 0.0, -1e-5});
}

std::vector<double> changed_matrix() {
    md::MrtRates r;
    r.omega = 1.3;
    r.preset = md::MrtPreset::unity;
    return md::mrt_collision_matrix(turbolbm::lattice("d3q19"), r);
}

struct Fields {
    std::vector<std::byte> rho, u;
};

Fields fields(ol::Simulation& s) { return {s.field_host("rho").bytes, s.field_host("u").bytes}; }

std::size_t differing(const std::vector<std::byte>& a, const std::vector<std::byte>& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); i += 4) d += std::memcmp(&a[i], &b[i], 4) != 0 ? 1u : 0u;
    return d;
}

Fields run_case(const std::string& storage, std::array<std::uint32_t, 3> blocks, bool change) {
    ol::Simulation s(options(storage, blocks));
    declare(s);
    s.run(20);
    if (change) s.set_parameter("mrt_q", changed_matrix());
    s.run(20);
    REQUIRE(s.time() == 40);
    return fields(s);
}

}

TEST_CASE("blocks: a change of mrt_q mid-run on 2 x 1 x 2 blocks equals the same change on one block (f32, f16s)") {
    for (const char* storage : {"f32", "f16s"}) {
        INFO(storage);
        const Fields one_ctrl = run_case(storage, {1, 1, 1}, false);
        const Fields four_ctrl = run_case(storage, {2, 1, 2}, false);
        REQUIRE(differing(one_ctrl.u, four_ctrl.u) == 0);
        REQUIRE(differing(one_ctrl.rho, four_ctrl.rho) == 0);
        const Fields one = run_case(storage, {1, 1, 1}, true);
        const Fields four = run_case(storage, {2, 1, 2}, true);
        CHECK(differing(one.u, four.u) == 0);
        CHECK(differing(one.rho, four.rho) == 0);
        CHECK(differing(one.u, one_ctrl.u) > 0);
    }
}

TEST_CASE("checkpoint after a change of mrt_q: the restart continues bit for bit (one block and 2 x 1 x 2 blocks)") {
    for (const std::array<std::uint32_t, 3> blocks : {std::array<std::uint32_t, 3>{1, 1, 1}, std::array<std::uint32_t, 3>{2, 1, 2}}) {
        INFO("blocks " << blocks[0] << " x " << blocks[1] << " x " << blocks[2]);
        const fs::path root = fresh_out(std::string("ckpt_") + std::to_string(blocks[0] * blocks[2]));
        Fields straight, ctrl;
        {
            ol::Simulation s(options("f32", blocks));
            declare(s);
            s.checkpoint(root, 1000000);
            s.run(20);
            s.set_parameter("mrt_q", changed_matrix());
            s.run(10);
            s.write_checkpoint();
            s.run(10);
            straight = fields(s);
        }
        {
            ol::Simulation c(options("f32", blocks));
            declare(c);
            c.run(40);
            ctrl = fields(c);
        }
        char name[32];
        std::snprintf(name, sizeof name, "ckpt_%012llu", 30ull);
        const fs::path dir = root / name;
        REQUIRE(fs::exists(dir));
        ol::Simulation r = ol::Simulation::restart(dir);
        CHECK(r.time() == 30);
        r.run(10);
        const Fields restarted = fields(r);
        CHECK(differing(restarted.u, straight.u) == 0);
        CHECK(differing(restarted.rho, straight.rho) == 0);
        CHECK(differing(ctrl.u, straight.u) > 0);
    }
}
