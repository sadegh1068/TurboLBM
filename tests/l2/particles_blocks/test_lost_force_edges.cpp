// Particles that cross the edge between two blocks: the force lost at walls is that of one block, and no cell outside the stored block decides anything.
#include "m49_rig.hpp"

using namespace turbolbm::test::m49;

namespace {

Case crossing_case(int kernel, int axis, float speed, std::array<std::uint32_t, 3> box, int integrator = 0) {
    Case c;
    c.box = box;
    c.periodic = {true, true, true};
    c.kernel = kernel;
    c.integrator = integrator;
    c.capacity = 1024;
    c.body_force = {0.0, 0.0, 0.0};
    c.u_mean[static_cast<std::size_t>(axis)] = speed;
    return c;
}

enum class Walls {
    none,
    far,       // on the last two layers of the axis, far from the particles: in the lower block, the memory after the last halo cell of a row holds one of them
    at_edge,   // on half of the second layer behind the cut: the particles that have crossed lose a part of their force to it
    along,     // on one side, across the cut: particles cross the cut next to it
};

void put_walls(sm::BlockGroup& g, const Case& c, int axis, Walls walls) {
    if (walls == Walls::none) return;
    const std::size_t a = static_cast<std::size_t>(axis), side = (a + 1) % 3;

    const auto& reg = g.model(0).registry;
    const std::size_t w = md::elem_bytes(reg.celltypes.elem());
    const std::uint32_t wall = reg.celltypes.find("kind")->code("wall");
    std::vector<std::byte> ct(c.cells() * w, std::byte{0});
    std::vector<float> u = initial_u(c);
    for (std::uint32_t z = 0; z < c.box[2]; ++z)
        for (std::uint32_t y = 0; y < c.box[1]; ++y)
            for (std::uint32_t x = 0; x < c.box[0]; ++x) {
                const std::array<std::uint32_t, 3> at{x, y, z};
                const bool here = walls == Walls::far ? at[a] + 2 >= c.box[a] : walls == Walls::along ? at[side] == 0 : at[a] == c.box[a] / 2 + 1 && 2 * at[side] >= c.box[side];
                if (!here) continue;
                std::memcpy(&ct[c.at(x, y, z) * w], &wall, w);
                for (std::size_t k = 0; k < 3; ++k) u[k * c.cells() + c.at(x, y, z)] = 0.0f;
            }
    g.write_field("celltype", ct);
    g.write_field("u", turbolbm_m09b::bytes_of(u));
}

struct Result {
    ParticleState state;
    std::size_t crossed = 0;
};

std::unique_ptr<sm::BlockGroup> start(const Case& c, int axis, const Cuts& cuts, Walls walls, bool corner = false) {
    const std::size_t a = static_cast<std::size_t>(axis);
    const int cut = static_cast<int>(c.box[a] / 2);
    std::unique_ptr<sm::BlockGroup> g = make_group(c, cuts);
    write_state(*g, c);
    put_walls(*g, c, axis, walls);
    g->setup();
    std::array<double, 3> lo{0.1, 0.1, 0.1}, hi{c.box[0] - 0.1, c.box[1] - 0.1, c.box[2] - 0.1};
    lo[a] = cut - 0.6;
    hi[a] = cut - 0.05;
    if (walls == Walls::along) lo[(a + 1) % 3] = 0.6, hi[(a + 1) % 3] = 2.0;
    if (corner)
        for (std::size_t k = 0; k < 3; ++k) lo[k] = c.box[k] / 2 - 0.6, hi[k] = c.box[k] / 2 - 0.05;
    seed_particles(*g, c, random_particles(77, 400, lo, hi, 2e-3));
    return g;
}

Result run_to(sm::BlockGroup& g, const Case& c, int axis, std::uint64_t steps) {
    const std::size_t a = static_cast<std::size_t>(axis);
    while (g.step() < steps) g.run(std::min<std::uint64_t>(kChunk, steps - g.step()), kStepClass);
    Result r;
    const ParticleImage im = image_of(g);
    r.state = im.state;
    for (const ParticleRecord& p : im.owned) r.crossed += p.index[a] >= static_cast<int>(c.box[a] / 2) ? 1u : 0u;
    return r;
}

Result cross(const Case& c, int axis, const Cuts& cuts, std::uint64_t steps, Walls walls, bool corner = false) { return run_to(*start(c, axis, cuts, walls, corner), c, axis, steps); }

template <class F>
void for_each_crossing(const F& f) {
    for (int kernel = 0; kernel < 4; ++kernel)
        for (int integrator = 0; integrator < 2; ++integrator)
            for (int axis = 0; axis < 3; ++axis) {
                INFO("kernel " << kernel_name(static_cast<InterpKernel>(kernel)) << ", integrator " << integrator << ", axis " << axis);
                std::array<std::uint32_t, 3> box{12, 12, 12};
                box[static_cast<std::size_t>(axis)] = 24;
                Cuts two;
                two[static_cast<std::size_t>(axis)] = {12};
                f(crossing_case(kernel, axis, 0.02f, box, integrator), axis, two);
            }
}

}

TEST_CASE("lost force: particles that cross the edge of a block far from any wall lose nothing, with every kernel and integrator and on every axis, as on one block") {
    init_cache();
    for_each_crossing([](const Case& c, int axis, const Cuts& two) {
        const Result one = cross(c, axis, Cuts{}, 20, Walls::far), many = cross(c, axis, two, 20, Walls::far);
        CHECK(one.crossed > 50);
        CHECK(many.crossed == one.crossed);
        for (const auto& f : one.state.lost_force) CHECK(f == decltype(f){});
        CHECK(many.state.lost_force == one.state.lost_force);
        CHECK(many.state.lost_count == one.state.lost_count);
    });
}

TEST_CASE("lost force: with a wall next to the edge of a block, two blocks give the same force, not zero, as one block, also in the steps in which particles are removed at the wall") {
    init_cache();
    std::uint64_t removed = 0;
    for_each_crossing([&](Case c, int axis, const Cuts& two) {
        c.u_mean[static_cast<std::size_t>(axis)] = 0.05f;
        for (const Walls walls : {Walls::at_edge, Walls::along}) {
            INFO((walls == Walls::along ? "wall along the way of the particles" : "wall behind the cut"));
            const Result one = cross(c, axis, Cuts{}, 40, walls), many = cross(c, axis, two, 40, walls);
            CHECK(one.crossed > 50);
            CHECK(many.crossed == one.crossed);
            for (const auto& f : one.state.lost_force) CHECK(f != decltype(f){});
            CHECK(many.state.lost_force == one.state.lost_force);
            CHECK(many.state.lost_count == one.state.lost_count);
            for (const auto n : one.state.lost_count) removed += n;
        }
    });
    CHECK(removed > 0);
}

TEST_CASE("lost force: a checkpoint right after a step in which particles cross, restarted on one and on two blocks, gives the force of the run without a stop") {
    init_cache();
    for (int kernel = 0; kernel < 4; ++kernel) {
        INFO("kernel " << kernel_name(static_cast<InterpKernel>(kernel)));
        const Case c = crossing_case(kernel, 0, 0.05f, {24, 12, 12}, 1);
        const Cuts two{std::vector<std::uint32_t>{12}, {}, {}};
        std::unique_ptr<sm::BlockGroup> g = start(c, 0, two, Walls::along);
        const Result before = run_to(*g, c, 0, 4), at = run_to(*g, c, 0, 5);
        CHECK(at.crossed > before.crossed);
        CHECK(at.state.lost_force != before.state.lost_force);
        const ck::Loaded loaded = checkpoint_files(*g, c, "lost_force_edge");
        const Result whole = run_to(*g, c, 0, 25);
        CHECK(whole.crossed > at.crossed);
        for (const Cuts& cuts : {Cuts{}, two}) {
            std::unique_ptr<sm::BlockGroup> again = make_group(c, cuts);
            restore_from(*again, loaded);
            CHECK(image_of(*again).state.lost_force == at.state.lost_force);
            const Result r = run_to(*again, c, 0, 25);
            CHECK(r.crossed == whole.crossed);
            CHECK(r.state.lost_force == whole.state.lost_force);
            CHECK(r.state.lost_count == whole.state.lost_count);
        }
    }
}

TEST_CASE("lost force: tracers alone lose nothing; particles with a force that join them during the run lose the same on one and on two blocks") {
    init_cache();
    const Case c = crossing_case(0, 0, 0.05f, {24, 12, 12});
    const std::size_t n = 200;
    std::vector<Result> end;
    for (const Cuts& cuts : {Cuts{}, Cuts{std::vector<std::uint32_t>{12}, {}, {}}}) {
        INFO((cuts[0].empty() ? "one block" : "two blocks"));
        std::unique_ptr<sm::BlockGroup> g = make_group(c, cuts);
        write_state(*g, c);
        put_walls(*g, c, 0, Walls::along);
        g->setup();
        seed_particles(*g, c, random_particles(5, n, {11.4, 0.6, 0.1}, {11.95, 2.0, 11.9}, 2e-3, 1));
        const Result tracers = run_to(*g, c, 0, 10);
        CHECK(tracers.crossed > 20);
        for (const auto& f : tracers.state.lost_force) CHECK(f == decltype(f){});
        std::vector<HP> forced = random_particles(6, n, {11.4, 0.6, 0.1}, {11.95, 2.0, 11.9}, 2e-3);
        for (HP& p : forced) p.id += n;
        seed_particles(*g, c, forced);
        end.push_back(run_to(*g, c, 0, 30));
        for (const auto& f : end.back().state.lost_force) CHECK(f != decltype(f){});
    }
    CHECK(end[0].crossed == end[1].crossed);
    CHECK(end[0].state.lost_force == end[1].state.lost_force);
    CHECK(end[0].state.lost_count == end[1].state.lost_count);
}

TEST_CASE("lost force: eight blocks, particles that cross their common corner: as on one block") {
    init_cache();
    for (int kernel = 0; kernel < 4; ++kernel) {
        INFO("kernel " << kernel_name(static_cast<InterpKernel>(kernel)));
        Case c = crossing_case(kernel, 0, 0.02f, {24, 24, 24});
        c.u_mean = {0.05f, 0.05f, 0.05f};
        const Result one = cross(c, 0, Cuts{}, 30, Walls::at_edge, true), many = cross(c, 0, Cuts{std::vector<std::uint32_t>{12}, {12}, {12}}, 30, Walls::at_edge, true);
        CHECK(one.crossed > 50);
        CHECK(many.crossed == one.crossed);
        for (const auto& f : one.state.lost_force) CHECK(f != decltype(f){});
        CHECK(many.state.lost_force == one.state.lost_force);
        CHECK(many.state.lost_count == one.state.lost_count);
    }
}

TEST_CASE("lost force: a cut along z in a wide, flat domain: the particles above the cut read nothing after the last stored cell") {
    init_cache();
    const Case c = crossing_case(0, 2, 0.02f, {64, 64, 8});
    const Result r = cross(c, 2, Cuts{std::vector<std::uint32_t>{}, {}, {4}}, 60, Walls::none);
    CHECK(r.crossed > 200);
    for (const auto& f : r.state.lost_force) CHECK(f == decltype(f){});
}

TEST_CASE("a particle that crosses the edge of a block by more than half a cell in one step: phi2 on two blocks stops with a message, phi3 goes on") {
    init_cache();
    const Cuts two{std::vector<std::uint32_t>{12}, {}, {}};
    std::string text;
    try {
        (void)cross(crossing_case(0, 0, 0.7f, {24, 12, 12}), 0, two, 1, Walls::none);
    } catch (const turbolbm::Error& e) {
        text = e.what();
    }
    CHECK_MESSAGE(text.find("half a cell per step") != std::string::npos, text);
    CHECK(cross(crossing_case(1, 0, 0.7f, {24, 12, 12}), 0, two, 1, Walls::none).crossed > 200);
}
