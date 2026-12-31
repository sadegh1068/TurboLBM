// Particles that cross the edge between two blocks: the force lost at walls is that of one block, and no cell outside the stored block decides anything.
#include "m49_rig.hpp"

using namespace turbolbm::test::m49;

namespace {

Case crossing_case(int kernel, int axis, float speed, std::array<std::uint32_t, 3> box) {
    Case c;
    c.box = box;
    c.periodic = {true, true, true};
    c.kernel = kernel;
    c.capacity = 1024;
    c.body_force = {0.0, 0.0, 0.0};
    c.u_mean[static_cast<std::size_t>(axis)] = speed;
    return c;
}

/* walls on the last two layers of the axis, far from the particles: in the lower block, the memory after the last halo cell of a row holds one of them */
void put_walls(sm::BlockGroup& g, const Case& c, int axis) {
    const auto& reg = g.model(0).registry;
    const std::size_t w = md::elem_bytes(reg.celltypes.elem());
    const std::uint32_t wall = reg.celltypes.find("kind")->code("wall");
    std::vector<std::byte> ct(c.cells() * w, std::byte{0});
    std::vector<float> u = initial_u(c);
    for (std::uint32_t z = 0; z < c.box[2]; ++z)
        for (std::uint32_t y = 0; y < c.box[1]; ++y)
            for (std::uint32_t x = 0; x < c.box[0]; ++x) {
                const std::array<std::uint32_t, 3> at{x, y, z};
                if (at[static_cast<std::size_t>(axis)] + 2 < c.box[static_cast<std::size_t>(axis)]) continue;
                std::memcpy(&ct[c.at(x, y, z) * w], &wall, w);
                for (std::size_t a = 0; a < 3; ++a) u[a * c.cells() + c.at(x, y, z)] = 0.0f;
            }
    g.write_field("celltype", ct);
    g.write_field("u", turbolbm_m09b::bytes_of(u));
}

struct Result {
    ParticleState state;
    std::size_t crossed = 0;
};

Result cross(const Case& c, int axis, const Cuts& cuts, std::uint64_t steps, bool walls) {
    const std::size_t a = static_cast<std::size_t>(axis);
    const int cut = static_cast<int>(c.box[a] / 2);
    std::unique_ptr<sm::BlockGroup> g = make_group(c, cuts);
    write_state(*g, c);
    if (walls) put_walls(*g, c, axis);
    g->setup();
    std::array<double, 3> lo{0.1, 0.1, 0.1}, hi{c.box[0] - 0.1, c.box[1] - 0.1, c.box[2] - 0.1};
    lo[a] = cut - 0.6;
    hi[a] = cut - 0.05;
    seed_particles(*g, c, random_particles(77, 400, lo, hi, 2e-3));
    while (g->step() < steps) g->run(std::min<std::uint64_t>(kChunk, steps - g->step()), kStepClass);
    Result r;
    const ParticleImage im = image_of(*g);
    r.state = im.state;
    for (const ParticleRecord& p : im.owned) r.crossed += p.index[a] >= cut ? 1u : 0u;
    return r;
}

}

TEST_CASE("lost force: particles that cross the edge of a block far from any wall lose nothing, with every kernel and on every axis, as on one block") {
    init_cache();
    for (int kernel = 0; kernel < 4; ++kernel)
        for (int axis = 0; axis < 3; ++axis) {
            INFO("kernel " << kernel_name(static_cast<InterpKernel>(kernel)) << ", axis " << axis);
            std::array<std::uint32_t, 3> box{12, 12, 12};
            box[static_cast<std::size_t>(axis)] = 24;
            const Case c = crossing_case(kernel, axis, 0.02f, box);
            Cuts two;
            two[static_cast<std::size_t>(axis)] = {12};
            const Result one = cross(c, axis, Cuts{}, 20, true), many = cross(c, axis, two, 20, true);
            CHECK(one.crossed > 50);
            CHECK(many.crossed == one.crossed);
            for (const auto& f : one.state.lost_force) CHECK(f == decltype(f){});
            CHECK(many.state.lost_force == one.state.lost_force);
            CHECK(many.state.lost_count == one.state.lost_count);
        }
}

TEST_CASE("lost force: a cut along z in a wide, flat domain: the particles above the cut read nothing after the last stored cell") {
    init_cache();
    const Case c = crossing_case(0, 2, 0.02f, {64, 64, 8});
    const Result r = cross(c, 2, Cuts{std::vector<std::uint32_t>{}, {}, {4}}, 60, false);
    CHECK(r.crossed > 200);
    for (const auto& f : r.state.lost_force) CHECK(f == decltype(f){});
}

TEST_CASE("a particle that crosses the edge of a block by more than half a cell in one step: phi2 on two blocks stops with a message, phi3 goes on") {
    init_cache();
    const Cuts two{std::vector<std::uint32_t>{12}, {}, {}};
    std::string text;
    try {
        (void)cross(crossing_case(0, 0, 0.7f, {24, 12, 12}), 0, two, 1, false);
    } catch (const turbolbm::Error& e) {
        text = e.what();
    }
    CHECK_MESSAGE(text.find("half a cell per step") != std::string::npos, text);
    CHECK(cross(crossing_case(1, 0, 0.7f, {24, 12, 12}), 0, two, 1, false).crossed > 200);
}
