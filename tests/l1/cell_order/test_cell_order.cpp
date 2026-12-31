#include "cell_order_rig.hpp"

#include <set>

using namespace turbolbm_order;

namespace {

std::vector<Case> cases() {
    std::vector<Case> v;
    const auto add = [&](std::string name, ol::Options o, std::function<void(ol::Simulation&)> f) { v.push_back({std::move(name), std::move(o), std::move(f)}); };
    // Open and pressure faces: passes over lists of cells, on every kind of face.
    add("open faces, D2Q9 SRT", options("D2Q9", "SRT"), [](ol::Simulation& s) {
        for (const char* f : {"x-", "x+", "y-", "y+"}) s.boundary(f, face("CharacteristicBoundary"));
        waves2(s);
    });
    add("open faces, D3Q19 RR with WALE", options("D3Q19", "RR"), [](ol::Simulation& s) {
        for (const char* f : {"x-", "x+", "y-", "y+"}) s.boundary(f, face("CharacteristicBoundary"));
        s.add_subgrid("wale", 0.5);
        waves(s);
    });
    add("inlet and pressure outlet, D3Q19 TRT", options("D3Q19", "TRT"), [](ol::Simulation& s) {
        s.boundary("x-", face("VelocityInlet", {0.05, 0, 0}));
        s.boundary("x+", face("PressureOutlet"));
        waves(s);
    });
    add("walls and a sphere, D3Q19 TRT with Smagorinsky, f16s", options("D3Q19", "TRT", "f16s"), [](ol::Simulation& s) {
        s.add_body_force({1e-5, 0, 0});
        s.add_subgrid("smagorinsky", 0.1);
        s.boundary("y-", face("Wall"));
        s.boundary("y+", face("MovingWall", {0.05, 0, 0}));
        s.geometry_add(sphere({11.3, 7.2, 3.6}, 2.8), "wall");
        waves(s);
    });
    add("walls, D3Q19 HRR with WALE", options("D3Q19", "HRR"), [](ol::Simulation& s) {
        s.add_subgrid("wale", 0.5);
        s.boundary("y-", face("Wall"));
        s.boundary("y+", face("Wall"));
        s.geometry_add(sphere({11.3, 7.2, 3.6}, 2.8), "wall");
        waves(s);
    });
    add("D2Q9 TRT with WALE, f16c", options("D2Q9", "TRT", "f16c"), [](ol::Simulation& s) {
        s.add_subgrid("wale", 0.5);
        s.boundary("y-", face("Wall"));
        waves2(s);
    });
    add("D3Q27 cumulant", options("D3Q27", "CUMULANT"), [](ol::Simulation& s) {
        s.boundary("z-", face("Wall"));
        waves(s);
    });
    add("interpolated walls, D3Q19 TRT", options("D3Q19", "TRT"), [](ol::Simulation& s) {
        s.geometry_add(sphere({11.3, 7.2, 3.6}, 2.8, true), "wall");
        waves(s);
    });
    {
        ol::Options o = options("D2Q9", "SRT");
        o.thermal.emplace();
        o.thermal->alpha = 0.03;
        o.thermal->beta = 0.1;
        o.thermal->gravity = {0, -1e-4, 0};
        add("temperature, D2Q9 SRT", o, [](ol::Simulation& s) {
            s.boundary("y-", face("Wall"));
            s.boundary("y+", face("Wall"));
            waves2(s);
            s.init("T", "1 + 0.1*sin(0.3*x + 0.5*y)");
        });
    }
    return v;
}

U3 brick_of(const Case& c, std::uint32_t edge) { return {edge, edge, c.opt.shape[2] == 1 ? 1u : edge}; }

std::vector<std::uint32_t> all_rows(const Run& r) {
    std::vector<std::uint32_t> rows;
    for (std::uint64_t n = 0; n < r.cells(); n += r.block().rows) rows.push_back(static_cast<std::uint32_t>(n));
    return rows;
}

}

TEST_CASE("a block stored in bricks takes the steps of a block in the plain order, bit for bit") {
    for (const Case& c : cases()) {
        CAPTURE(c.name);
        const Setup s = setup_of(c);
        Run plain = start(s, {0, 0, 0}, 0);
        for (const std::uint32_t edge : {4u, 8u}) {
            CAPTURE(edge);
            Run bricks = start(s, brick_of(c, edge), edge);
            CHECK(bricks.place(edge) != plain.place(edge));
            if (edge == 4u) {
                same(plain, bricks, "after the setup");
                plain.drv->run(11);
                plain.drv->finish();
            }
            bricks.drv->run(11);
            bricks.drv->finish();
            same(plain, bricks, "after 11 steps");
        }
    }
}

TEST_CASE("a list of rows that names every cell in any order gives the same steps, in bricks and in the plain order") {
    for (const Case& c : cases())
        for (const bool in_bricks : {true, false}) {
            CAPTURE(c.name);
            CAPTURE(in_bricks);
            const Setup s = setup_of(c);
            Run a = start(s, {0, 0, 0}, 0), b = in_bricks ? start(s, brick_of(c, 4), 4) : start(s, {0, 0, 0}, 8);
            std::vector<std::uint32_t> rows = all_rows(b);
            std::reverse(rows.begin(), rows.end());
            const md::CellRowsTable t = md::cell_rows_table(b.block(), {rows, 0, static_cast<std::uint32_t>(rows.size()), false}, 64);
            b.drv->set_cell_rows(t.words);
            b.drv->set_step_items(t.all_items);
            for (Run* r : {&a, &b}) {
                r->drv->run(7);
                r->drv->finish();
            }
            same(a, b, "every row, in the reverse order");
        }
}

TEST_CASE("rows that a list leaves out, or that the step skips, keep their cells; the health check looks at the rows of the list without the ghost rows") {
    const Case c{"", options("D3Q19", "TRT"), [](ol::Simulation& s) { waves(s); }};
    const Setup s = setup_of(c);
    for (const bool in_bricks : {true, false}) {
        CAPTURE(in_bricks);
        Run r = in_bricks ? start(s, {4, 4, 4}, 4) : start(s, {0, 0, 0}, 8);
        const std::uint32_t R = r.block().rows;
        std::vector<std::uint32_t> rows;
        for (const std::uint32_t n : all_rows(r))
            if (n / R % 5 != 2) rows.push_back(n);
        constexpr std::uint32_t kSkipped = 32;
        for (std::size_t i = 0; i < rows.size(); i += 7) rows[i] |= md::kGhostRow;
        const md::CellRowsTable t = md::cell_rows_table(r.block(), {rows, kSkipped, static_cast<std::uint32_t>(rows.size()), false}, 64);
        REQUIRE(t.skip_items == kSkipped * R);
        std::set<std::uint32_t> stepped;
        for (std::size_t i = kSkipped; i < rows.size(); ++i) stepped.insert(rows[i] / R);
        r.drv->set_cell_rows(t.words);
        r.drv->set_step_items(t.all_items, t.skip_items);
        const std::vector<std::byte> before = r.drv->read_field("f");
        r.drv->run(6);
        r.drv->finish();
        const std::vector<std::byte> after = r.drv->read_field("f");
        for (std::uint32_t row = 0; row < r.cells() / R; ++row) {   // the population at rest stays in its cell
            std::size_t changed = 0;
            for (std::uint32_t i = 0; i < R; ++i) changed += std::memcmp(&after[(row * R + i) * 4], &before[(row * R + i) * 4], 4) != 0;
            CAPTURE(row);
            if (stepped.count(row) != 0) CHECK(changed > 0u);
            else CHECK(changed == 0u);
        }
        const auto healthy = [&](std::uint32_t cell) {
            std::vector<std::byte> f = after;
            const float bad = std::numeric_limits<float>::quiet_NaN();
            std::memcpy(&f[cell * 4], &bad, 4);
            (void)r.drv->queue().write(r.drv->buffer("f"), 0, f.size(), f.data());
            try {
                (void)r.drv->require_healthy();
            } catch (const turbolbm::Error&) {
                return false;
            }
            return true;
        };
        CHECK(healthy((rows[7] & ~md::kGhostRow) + 1));   // a ghost row
        CHECK(healthy(2 * R + 1));                        // not in the list
        CHECK_FALSE(healthy(rows[8] + 1));
    }
}

TEST_CASE("cells that are said to be fluid are stepped as fluid") {
    for (const bool wall : {false, true}) {
        CAPTURE(wall);
        const Case c{"", options("D2Q9", "TRT"), [&](ol::Simulation& s) {
                         if (wall) s.boundary("y-", face("Wall"));
                         waves2(s);
                     }};
        const Setup s = setup_of(c);
        Run a = start(s, {4, 4, 1}, 4), b = start(s, {4, 4, 1}, 4);
        b.drv->set_all_fluid(true);
        for (Run* r : {&a, &b}) {
            r->drv->run(4);
            r->drv->finish();
        }
        CHECK((difference(a, b).differ != 0u) == wall);
    }
}

TEST_CASE("the plain order for a while in the middle of a run changes no bit, with the lists of the open and the interpolated cells") {
    for (const Case& c : cases()) {
        CAPTURE(c.name);
        const Setup s = setup_of(c);
        Run a = start(s, brick_of(c, 4), 4), b = start(s, brick_of(c, 4), 4);
        const auto turn = [&](bool plain) {
            const sm::RawState st = b.drv->raw_state();
            const std::uint64_t N = b.cells();
            for (const auto& [name, bytes] : st.fields) {
                const md::FieldSpec& f = *b.built->registry.fields.find(name);
                if (f.kind == md::FieldKind::sparse) continue;
                const std::size_t w = md::elem_bytes(f.elem), parts = bytes.size() / (N * w);
                std::vector<std::byte> v(bytes.size());
                for (std::size_t p = 0; p < parts; ++p)
                    for (std::uint64_t n = 0; n < N; ++n) {
                        const std::uint64_t from = plain ? b.stored(n) : n, to = plain ? n : b.stored(n);
                        std::memcpy(&v[(p * N + to) * w], &bytes[(p * N + from) * w], w);
                    }
                (void)b.drv->queue().write(b.drv->buffer(name), 0, v.size(), v.data());
            }
            b.drv->set_plain_order(plain);
            b.plain = plain;
        };
        for (const bool plain : {true, false, true, false}) {
            turn(plain);
            for (Run* r : {&a, &b}) {
                r->drv->run(3);
                r->drv->finish();
            }
            same(a, b, plain ? "in the plain order" : "back in bricks");
        }
    }
}

TEST_CASE("a health check of a block in bricks names the cell that a block in the plain order names") {
    const Case c{"", options("D3Q19", "TRT"), [](ol::Simulation& s) { waves(s); }};
    const Setup s = setup_of(c);
    Run plain = start(s, {0, 0, 0}, 0), bricks = start(s, {4, 4, 4}, 4);
    const std::uint64_t cell = 13 + 24 * (6 + 16 * 5);
    for (Run* r : {&plain, &bricks}) {
        r->drv->run(4);
        r->drv->finish();
        std::vector<std::byte> f = r->drv->read_field("f");
        const float bad = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(&f[r->place(cell) * 4], &bad, 4);   // the population at rest stays in its cell
        (void)r->drv->queue().write(r->drv->buffer("f"), 0, f.size(), f.data());
        CHECK_THROWS_AS((void)r->drv->require_healthy(), turbolbm::Error);
        REQUIRE(r->drv->health_failure().has_value());
        CHECK(r->drv->health_failure()->invalid == 1u);
        CHECK(r->drv->health_failure()->first_invalid == std::array<std::uint32_t, 3>{13, 6, 5});
    }
}

TEST_CASE("a cell limit leaves the cells behind it alone") {
    const Case c{"", options("D3Q19", "TRT"), [](ol::Simulation& s) { waves(s); }};
    const Setup s = setup_of(c);
    Run r = start(s, {0, 0, 0}, 0);
    r.drv->set_cell_limit(0);
    const std::vector<std::byte> before = r.drv->read_field("f");
    r.drv->run(2);
    r.drv->finish();
    CHECK(r.drv->read_field("f") == before);
    r.drv->set_cell_limit(24 * 16 * 3);
    r.drv->run(6);
    r.drv->finish();
    const std::vector<std::byte> after = r.drv->read_field("f");
    const auto stepped = [&](std::uint64_t layer) {   // the cells of the layer whose population at rest has changed
        std::size_t n = 0;
        for (std::uint64_t i = layer * 24 * 16; i < (layer + 1) * 24 * 16; ++i) n += std::memcmp(&after[i * 4], &before[i * 4], 4) != 0;
        return n;
    };
    for (std::uint64_t z = 0; z < 8; ++z) {
        CAPTURE(z);
        if (z < 3) CHECK(stepped(z) > 300u);
        else CHECK(stepped(z) == 0u);
    }
}

TEST_CASE("cells that are due refuse every read and change until they are up to date") {
    const Case c{"", options("D2Q9", "SRT"), [](ol::Simulation& s) { waves2(s); }};
    const Setup s = setup_of(c);
    Run r = start(s, {0, 0, 0}, 0);
    const std::vector<std::byte> f = r.drv->read_field("f");
    const sm::RawState state = r.drv->raw_state();
    r.drv->set_cells_due(true);
    CHECK_THROWS_AS((void)r.drv->read_field("f"), turbolbm::Error);
    CHECK_THROWS_AS((void)r.drv->raw_state(), turbolbm::Error);
    CHECK_THROWS_AS((void)r.drv->buffer("f"), turbolbm::Error);
    CHECK_THROWS_AS((void)r.drv->check_health(), turbolbm::Error);
    CHECK_THROWS_AS(r.drv->write_field("f", f), turbolbm::Error);
    CHECK_THROWS_AS(r.drv->setup(), turbolbm::Error);
    CHECK_THROWS_AS(r.drv->restore(state), turbolbm::Error);
    CHECK_THROWS_AS(r.drv->retag(0, {}), turbolbm::Error);
    CHECK_THROWS_AS(r.drv->run(1), turbolbm::Error);
    CHECK(r.drv->step() == 0u);
    CHECK_NOTHROW(r.drv->finish());
    r.drv->set_cells_due(false);
    CHECK_NOTHROW((void)r.drv->read_field("f"));
}

TEST_CASE("two drivers on one queue give the results of drivers with their own queues") {
    const Case c{"", options("D2Q9", "TRT"), [](ol::Simulation& s) { waves2(s); }};
    Setup s = setup_of(c);
    Run own = start(s, {0, 0, 0}, 0);
    s.opt.queue = be::test_device().queue();
    Run a = start(s, {0, 0, 0}, 0), b = start(s, {8, 8, 1}, 8);
    CHECK(&a.drv->queue() == &b.drv->queue());
    CHECK(&a.drv->queue() != &own.drv->queue());
    for (int i = 0; i < 3; ++i)
        for (Run* r : {&own, &a, &b}) r->drv->run(3);
    for (Run* r : {&own, &a, &b}) r->drv->finish();
    same(own, a, "shared queue, plain order");
    same(own, b, "shared queue, bricks");
}

TEST_CASE("a pass that forms the place of a cell in the plain order is refused on a block of bricks") {
    const Case c{"", options("D3Q19", "HRR"), [](ol::Simulation& s) {
                     s.geometry_add(sphere({11.3, 7.2, 3.6}, 2.8, true), "wall");
                     waves(s);
                 }};
    const Setup s = setup_of(c);
    CHECK_NOTHROW((void)start(s, {0, 0, 0}, 0));
    std::string text;
    try {
        (void)start(s, {4, 4, 4}, 4);
    } catch (const turbolbm::Error& e) {
        text = e.what();
    }
    CHECK_MESSAGE(text.find("forms the place of a cell in the plain order") != std::string::npos, text);
}

TEST_CASE("what finds cells by their place is refused while a block of bricks is in the plain order, and a state goes back only into the order that it has") {
    const Case c{"", options("D2Q9", "TRT"), [](ol::Simulation& s) { waves2(s); }};
    Setup s = setup_of(c);
    s.cfg.modules.push_back("observe.probes");
    Run r = start(s, {4, 4, 1}, 4), plain = start(s, {0, 0, 0}, 0);
    sm::FieldAccess fields(*r.drv, *r.built);
    const sm::RawState bricks = r.drv->raw_state(), other = plain.drv->raw_state();
    CHECK(bricks.brick == U3{4, 4, 1});
    CHECK(other.brick == U3{0, 0, 0});
    CHECK_THROWS_AS(r.drv->restore(other), turbolbm::Error);
    CHECK_NOTHROW(r.drv->restore(bricks));
    sm::ProbeSeries p;
    p.field = "rho";
    p.cells = {3 + 48 * 4};
    const std::size_t series = r.drv->add_probe_series(p);
    CHECK_THROWS_AS(r.drv->set_plain_order(true), turbolbm::Error);   // the probe would take samples
    r.drv->remove_probe_series(series);
    r.drv->set_plain_order(true);
    CHECK(r.drv->plain_order());
    const sm::RawState turned = r.drv->raw_state();
    CHECK(turned.plain_order);
    CHECK_THROWS_AS(plain.drv->restore(turned), turbolbm::Error);
    CHECK_THROWS_AS((void)r.drv->add_probe_series(p), turbolbm::Error);
    CHECK_THROWS_AS(r.drv->setup(), turbolbm::Error);
    CHECK_THROWS_AS(r.drv->restore(bricks), turbolbm::Error);
    CHECK_THROWS_AS(r.drv->change_cells({}, {}), turbolbm::Error);
    CHECK_THROWS_AS(r.drv->retag(0, {}), turbolbm::Error);
    CHECK_THROWS_AS((void)fields.host("rho"), turbolbm::Error);
    r.drv->set_plain_order(false);
    CHECK_THROWS_AS(r.drv->restore(turned), turbolbm::Error);
    CHECK_NOTHROW(r.drv->restore(bricks));
    CHECK_NOTHROW(r.drv->run(1));
}

TEST_CASE("a sum over a box of a block in bricks takes the cells that the box names") {
    for (const Case& c : {cases()[3], cases()[5]}) {   // walls and a sphere in 3D, a wall in 2D
        CAPTURE(c.name);
        Setup s = setup_of(c);
        s.cfg.modules.push_back("observe.reduce");
        Run plain = start(s, {0, 0, 0}, 0), bricks = start(s, brick_of(c, 4), 4);
        const U3 n = plain.block().owned;
        const auto& kind = *plain.built->registry.celltypes.find("kind");
        const std::uint32_t fluid = 1u << (kind.code("fluid") >> kind.offset);
        for (Run* r : {&plain, &bricks}) {
            r->drv->run(3);
            r->drv->finish();
        }
        std::vector<sm::Box> boxes = {{{0, 0, 0}, n}, {{5, 3, 0}, {6, 4, 1}}, {{1, 1, 0}, {n[0] - 3, n[1] - 2, 1}}, {{7, 0, 0}, n}};
        if (n[2] > 1) boxes.push_back({{3, 2, 1}, {n[0] - 1, n[1] - 5, n[2] - 2}});
        for (const char* field : {"rho", "u"})
            for (const sm::Box& box : boxes) {
                CAPTURE(field);
                const sm::ReduceResult a = plain.drv->reduce(field, box, fluid, sm::ExactScale{2.0, std::nullopt}), b = bricks.drv->reduce(field, box, fluid, sm::ExactScale{2.0, std::nullopt});
                CHECK(a.count == b.count);
                CHECK(a.sum == b.sum);
                CHECK(a.min == b.min);
                CHECK(a.max == b.max);
            }
        bricks.drv->set_plain_order(true);
        CHECK_THROWS_AS((void)bricks.drv->reduce("rho", boxes[0], fluid, sm::ExactScale{2.0, std::nullopt}), turbolbm::Error);
    }
}

TEST_CASE("retag sets the marks of the cells beside walls and moving walls again, and rules_see knows which words matter") {
    const Case c = cases()[3];   // a moving wall and a sphere
    const Setup s = setup_of(c);
    Run r = start(s, {4, 4, 4}, 4);
    const md::CelltypeLayout& layout = r.built->registry.celltypes;
    const std::size_t w = md::elem_bytes(layout.elem());
    const md::BitGroup& kind = *layout.find("kind");
    const std::vector<std::byte> right = r.drv->read_field("celltype");
    std::vector<std::byte> bare = right;
    std::size_t marked = 0;
    for (std::size_t n = 0; n < bare.size() / w; ++n) {
        std::uint32_t v = 0;
        std::memcpy(&v, &bare[n * w], w);
        if ((v & ~kind.mask()) != 0) ++marked;
        v &= kind.mask();
        std::memcpy(&bare[n * w], &v, w);
    }
    CHECK(marked > 50u);
    (void)r.drv->queue().write(r.drv->buffer("celltype"), 0, bare.size(), bare.data());
    r.drv->retag(4, [&](std::size_t part, std::vector<std::uint64_t>& cells) {
        for (std::uint64_t n = part; n < r.cells(); n += 4) cells.push_back(n);
    });
    CHECK(r.drv->read_field("celltype") == right);

    const auto word = [&](const char* k) {
        const std::uint32_t v = kind.code(k);
        std::vector<std::byte> b(w);
        std::memcpy(b.data(), &v, w);
        return b;
    };
    CHECK_FALSE(r.drv->rules_see(word("fluid")));
    CHECK_FALSE(r.drv->rules_see(word("wall")));
    CHECK(r.drv->rules_see(word("moving_wall")));
}
