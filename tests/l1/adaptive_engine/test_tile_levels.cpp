#include <ostream>

#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>

#include "base/error.hpp"
#include "sim/refine/sensor.hpp"
#include "level_rig.hpp"

using namespace adaptive_rig;

namespace {

void covers_domain(const Flow& f, std::uint32_t levels, std::uint64_t steps) {
    CAPTURE(f.lattice);
    CAPTURE(f.collision);
    CAPTURE(f.subgrid);
    const Initial init = waves(f);
    std::vector<std::uint32_t> cap;
    Sets sets;
    for (std::uint32_t l = 1; l <= levels; ++l) {
        rf::TileGrid g(tile_spec(f, l, 1));
        cap.push_back(g.candidate_count() + (l == 1 ? 3 : 0));
        sets.push_back(all_tiles(g));
    }
    auto ml = tile_engine(f, cap);
    start(*ml, f, sets, init);
    Uniform u = uniform(f, levels, init);
    {
        const Diff d = tiles_against_uniform(*ml, levels, *u.drv, f);
        CHECK(d.differ == 0u);
    }
    ml->run(steps);
    u.drv->run(steps << levels);
    const Diff d = tiles_against_uniform(*ml, levels, *u.drv, f);
    const U3 n = ml->tile_grid(levels).cells();
    CHECK(d.cells == static_cast<std::size_t>(n[0]) * n[1] * n[2] * (f.scalar ? 2 : 1));
    CHECK(d.differ == 0u);
    CHECK(d.max == 0.0);
}

Diff tiles_against_patch(rf::MultiLevelEngine& t, std::uint32_t l, rf::MultiLevelEngine& s, const Flow& f, U3 shift) {
    Diff d;
    const rf::TileGrid& g = t.tile_grid(l);
    const rf::PatchGeometry& p = s.geometry(l);
    const U3 n = g.cells();
    for (const std::string& set : sets_of(f)) {
        const std::vector<float> a = t.driver(l).incoming(set), b = s.driver(l).incoming(set);
        for (const U3& i : box_cells(p.interior)) {
            U3 c{0, 0, 0};
            std::size_t at[3];
            for (std::size_t x = 0; x < 3; ++x) at[x] = i[x] + p.pad_lo[x];
            for (std::size_t x = 0; x < static_cast<std::size_t>(f.dim()); ++x) c[x] = (i[x] + static_cast<std::uint32_t>(std::llround((p.cell_lo_0[x] + 0.5) / p.dx)) + (shift[x] << l)) % n[x];
            const std::uint32_t k = g.locate(c);
            REQUIRE(k != rf::kNoTile);
            compare(d, a, static_cast<std::size_t>(g.stored_cells()), k, b, static_cast<std::size_t>(p.shape[0]) * p.shape[1] * p.shape[2], at[0] + p.shape[0] * (at[1] + p.shape[1] * at[2]));
        }
    }
    return d;
}

/* With the hybrid collision (HRR): the marks beside the edge of the next level (1.0e30 in the first component of the stored strain) are in the same cells of all grids; with `bits` the strain is the same too.
   Returns the number of marks by level. */
std::vector<std::size_t> same_marks(rf::MultiLevelEngine& t, rf::MultiLevelEngine& s, const Flow& f, U3 shift, bool bits) {
    std::vector<std::size_t> marks;
    const auto values = [](rf::MultiLevelEngine& e, std::size_t l) {
        const std::vector<std::byte> b = e.driver(l).read_field("reg_s");
        std::vector<float> v(b.size() / 4);
        std::memcpy(v.data(), b.data(), b.size());
        return v;
    };
    for (std::uint32_t l = 0; l < s.patch_count(); ++l) {
        const rf::PatchGeometry& p = s.geometry(l);
        const std::vector<float> a = values(t, l), b = values(s, l);
        const std::size_t na = a.size() / 6, nb = b.size() / 6;
        std::size_t differ = 0, marked = 0;
        for (const U3& i : box_cells(l == 0 ? f.root : p.interior)) {
            U3 c{0, 0, 0}, n{1, 1, 1}, at = i;
            for (std::size_t x = 0; x < static_cast<std::size_t>(f.dim()); ++x) {
                n[x] = f.root[x] << l;
                c[x] = (i[x] + (l == 0 ? 0 : static_cast<std::uint32_t>(std::llround((p.cell_lo_0[x] + 0.5) / p.dx))) + (shift[x] << l)) % n[x];
                if (l > 0) at[x] += p.pad_lo[x];
            }
            const std::size_t j = l == 0 ? c[0] + n[0] * (c[1] + static_cast<std::size_t>(n[1]) * c[2]) : t.tile_grid(l).locate(c);
            const std::size_t k = at[0] + (l == 0 ? n[0] : p.shape[0]) * (at[1] + static_cast<std::size_t>(l == 0 ? n[1] : p.shape[1]) * at[2]);
            for (std::size_t q = 0; q < 6 && bits; ++q) differ += std::memcmp(&a[q * na + j], &b[q * nb + k], 4) != 0;
            differ += (a[j] == 1.0e30f) != (b[k] == 1.0e30f);
            marked += b[k] == 1.0e30f;
        }
        CHECK_MESSAGE(differ == 0u, (bits ? "at the start" : "after the run"), ", level ", l);
        marks.push_back(marked);
    }
    return marks;
}

struct Boxes {
    U3 lo, hi;
    std::optional<std::pair<U3, U3>> second;
    U3 shift{0, 0, 0};
};
std::pair<double, double> box_against_patch(const Flow& f, const Boxes& b, std::uint64_t steps, bool exact) {
    CAPTURE(f.lattice);
    CAPTURE(f.collision);
    const std::uint32_t B = f.block;
    const std::size_t dim = static_cast<std::size_t>(f.dim());
    std::vector<rf::PatchDecl> decl(b.second ? 2 : 1);
    U3 sh{0, 0, 0}, tlo = b.lo, thi = b.hi;
    for (std::size_t a = 0; a < 3; ++a) {
        decl[0].lo[a] = a < dim ? b.lo[a] * B : 0;
        decl[0].hi[a] = a < dim ? b.hi[a] * B : 1;
        sh[a] = b.shift[a] * B;
        tlo[a] += b.shift[a];
        thi[a] += b.shift[a];
    }
    std::vector<std::uint32_t> cap;
    Sets sets;
    const rf::TileGrid g1(tile_spec(f, 1, 1));
    sets.push_back(box_tiles(g1, tlo, thi));
    cap.push_back(static_cast<std::uint32_t>(sets[0].size()) + 1);
    if (b.second) {
        decl[1].parent = 1;
        U3 lo = b.second->first, hi = b.second->second;
        for (std::size_t a = 0; a < 3; ++a) {
            decl[1].lo[a] = a < dim ? lo[a] * B - decl[0].lo[a] * 2 : 0;
            decl[1].hi[a] = a < dim ? hi[a] * B - decl[0].lo[a] * 2 : 1;
            lo[a] += 2 * b.shift[a];
            hi[a] += 2 * b.shift[a];
        }
        sets.push_back(box_tiles(rf::TileGrid(tile_spec(f, 2, 1)), lo, hi));
        cap.push_back(static_cast<std::uint32_t>(sets[1].size()));
    }
    auto t = tile_engine(f, cap);
    start(*t, f, sets, waves(f, sh));
    auto s = static_engine(f, decl, waves(f));
    const auto marks = [&](bool bits) {
        if (f.collision != "hrr") return;
        const std::vector<std::size_t> n = same_marks(*t, *s, f, sh, bits);
        for (std::size_t l = 0; l < n.size(); ++l) CHECK_MESSAGE((n[l] > 0) == (l + 1 < n.size()), n[l], " marks on level ", l);
    };
    marks(true);
    t->run(steps);
    s->run(steps);
    marks(false);
    Diff fine;
    double worst = 0.0;
    for (std::uint32_t l = 1; l <= sets.size(); ++l) {
        CAPTURE(l);
        fine = tiles_against_patch(*t, l, *s, f, sh);
        if (exact) CHECK(fine.differ == 0u);
        worst = std::max(worst, fine.max);
    }
    const Diff root = roots(*t, *s, f, sh);
    if (exact) CHECK(root.differ == 0u);
    return {worst, root.max};
}

}

TEST_CASE("tile levels: one level over the whole domain equals the uniform grid bit for bit, 2D") {
    covers_domain(flow("d2q9", "srt"), 1, 20);
    covers_domain(flow("d2q9", "trt", "", md::Elem::f32, false, true), 1, 20);
    covers_domain(flow("d2q9", "rr", "smagorinsky"), 1, 20);
    covers_domain(flow("d2q9", "srt", "", md::Elem::f16s, true), 1, 20);
    covers_domain(flow("d2q9", "trt", "wale"), 1, 20);
}

TEST_CASE("tile levels: one level over the whole domain equals the uniform grid bit for bit, 3D") {
    covers_domain(flow("d3q19", "srt"), 1, 20);
    covers_domain(flow("d3q19", "trt", "smagorinsky", md::Elem::f16c), 1, 20);
    covers_domain(flow("d3q19", "trt", "wale", md::Elem::f16s), 1, 20);
    covers_domain(flow("d3q19", "rr", "smagorinsky"), 1, 20);
    covers_domain(flow("d3q19", "srt", "", md::Elem::f32, true, true), 1, 20);
    covers_domain(flow("d3q27", "cumulant", "wale"), 1, 20);
}

TEST_CASE("tile levels: two levels over the whole domain equal the uniform grid of the finest one") {
    covers_domain(flow("d2q9", "rr", "smagorinsky"), 2, 20);
    covers_domain(flow("d2q9", "trt", "wale", md::Elem::f16s), 2, 20);
    covers_domain(flow("d2q9", "srt", "", md::Elem::f16s, true), 2, 20);
    covers_domain(flow("d3q19", "srt", "wale"), 2, 20);
}

TEST_CASE("tile levels: launches of shape grid3d with free slots, over the whole domain and as a box") {
    for (const char* lattice : {"d2q9", "d3q19"}) {
        Flow f = flow(lattice, "trt", "smagorinsky");
        f.shape = md::LaunchShape::grid3d;
        covers_domain(f, 1, 10);
        f.root = f.dim() == 2 ? U3{24, 20, 1} : U3{16, 16, 16};
        box_against_patch(f, {{1, 1, f.dim() == 2 ? 0u : 1u}, {3, 3, f.dim() == 2 ? 1u : 2u}, {}}, 10, true);
    }
}

TEST_CASE("tile levels: a box of tiles equals the static patch bit for bit") {
    Flow f = flow("d2q9", "trt", "smagorinsky", md::Elem::f32, false, true);
    f.root = {24, 20, 1};
    box_against_patch(f, {{1, 1, 0}, {4, 3, 1}, {}}, 20, true);
    box_against_patch(f, {{1, 1, 0}, {4, 3, 1}, {}, {3, 2, 0}}, 20, true);
    box_against_patch(f, {{0, 1, 0}, {6, 3, 1}, {}}, 20, true);
    f.scalar = true;
    f.storage = md::Elem::f16s;
    box_against_patch(f, {{1, 1, 0}, {2, 2, 1}, {}}, 20, true);
    f = flow("d3q19", "rr", "smagorinsky");
    f.root = {16, 16, 16};
    box_against_patch(f, {{1, 1, 1}, {3, 3, 2}, {}}, 20, true);
    box_against_patch(f, {{1, 1, 1}, {3, 3, 2}, {}, {2, 1, 2}}, 20, true);
}

TEST_CASE("tile levels: a tile of 512 parent cells per axis in 2D equals the static patch bit for bit") {
    Flow f = flow("d2q9", "srt");
    f.block = 512;
    f.root = {1024, 1024, 1};
    box_against_patch(f, {{0, 0, 0}, {1, 1, 1}, {}}, 4, true);
}

TEST_CASE("tile levels: a second level inside, across the tiles of the first") {
    Flow f = flow("d2q9", "srt");
    f.root = {24, 20, 1};
    box_against_patch(f, {{1, 1, 0}, {5, 4, 1}, std::pair<U3, U3>{{3, 3, 0}, {8, 6, 1}}}, 20, true);
    box_against_patch(f, {{1, 1, 0}, {5, 4, 1}, std::pair<U3, U3>{{3, 3, 0}, {8, 6, 1}}, {3, 2, 0}}, 20, true);
    f = flow("d3q19", "trt", "smagorinsky", md::Elem::f16c);
    f.root = {16, 16, 16};
    box_against_patch(f, {{1, 1, 1}, {3, 3, 3}, std::pair<U3, U3>{{3, 3, 3}, {5, 5, 4}}}, 10, true);
}

/* The bits of the run differ: a level of tiles takes the strain of both ghost layers from the populations alone, a fixed patch only that of the outermost one. */
TEST_CASE("tile levels with buoyancy: the uniform fine grid, and the static patch on one and two levels, bit for bit") {
    const auto buoyant = [](Flow f) {
        f.scalar = f.buoyancy = true;
        return f;
    };
    covers_domain(buoyant(flow("d2q9", "trt", "smagorinsky")), 1, 20);
    covers_domain(buoyant(flow("d2q9", "srt", "", md::Elem::f16s)), 2, 20);
    covers_domain(buoyant(flow("d3q19", "srt", "", md::Elem::f32, true, true)), 1, 10);
    for (const char* collision : {"srt", "trt"}) {
        Flow f = buoyant(flow("d2q9", collision, "smagorinsky", md::Elem::f32, true, true));
        f.root = {24, 20, 1};
        box_against_patch(f, {{1, 1, 0}, {4, 3, 1}, {}, {3, 2, 0}}, 20, true);
        box_against_patch(f, {{1, 1, 0}, {5, 4, 1}, std::pair<U3, U3>{{3, 3, 0}, {8, 6, 1}}}, 20, true);
    }
    Flow f = buoyant(flow("d3q19", "srt"));
    f.root = {16, 16, 16};
    box_against_patch(f, {{1, 1, 1}, {3, 3, 2}, {}}, 10, true);
}

TEST_CASE("tile levels with buoyancy: the force of each level, and beta, T0 and gravity that change in the run") {
    Flow f = flow("d2q9", "trt", "", md::Elem::f32, true);
    f.root = {32, 32, 1};
    f.buoyancy = true;
    const Sets s = two_ells(f);
    const auto gravity = [&](std::uint32_t l) { return level_config(f, uniform_geometry(f, l)).params.at("gravity").v; };   // by hand: 4e-4 and -1e-3 over 2^l
    CHECK(gravity(1)[0] == doctest::Approx(2e-4));
    CHECK(gravity(2)[1] == doctest::Approx(-2.5e-4));
    const auto given = [&](double beta, double T0, std::vector<double> g) {   // an engine that is built with these values
        std::vector<rf::MultiLevelEngine::PatchSetup> p;
        for (std::uint32_t l = 0; l <= 2; ++l) {
            const rf::TileSpec t = tile_spec(f, std::max(l, 1u), room(s)[std::max(l, 1u) - 1]);
            p.push_back(level_setup(f, l == 0 ? uniform_geometry(f, 0) : rf::tile_level_geometry(t), options(f)));
            if (l > 0) p.back().tiles = t;
            p.back().model_cfg.params.at("beta").v = {beta};
            p.back().model_cfg.params.at("T0").v = {T0};
            p.back().model_cfg.params.at("gravity").v = {g[0] / (1u << l), g[1] / (1u << l), 0.0};
        }
        return std::make_unique<rf::MultiLevelEngine>(be::test_device(), modules(), std::move(p));
    };
    const auto equal = [&](rf::MultiLevelEngine& a, rf::MultiLevelEngine& b) {
        bool all = roots(a, b, f, {0, 0, 0}).differ == 0;
        for (std::uint32_t l = 1; l <= 2; ++l) all = all && same(of_tiles(a, l, f, s[l - 1]), of_tiles(b, l, f, s[l - 1]));
        return all;
    };
    const std::vector<double> g0 = {4e-4, -1e-3, 0.0}, g1 = {-3e-4, 2e-3, 0.0}, none = {0.0, 0.0, 0.0};
    const auto a = given(0.8, 1.0, g0), b = given(0.5, 0.9, g1), passive = given(0.0, 1.0, none);
    a->set_parameter("beta", {0.0});   // beta and gravity may be 0 for a while, in either order
    a->set_parameter("gravity", none);
    a->set_parameter("beta", {0.5});
    a->set_parameter("gravity", g1);
    CHECK_THROWS_AS(a->set_parameter("gravity", {0.0, 1.0}), turbolbm::Error);   // a refused value changes nothing
    CHECK_THROWS_AS(a->set_parameter("beta", {0.1, 0.2}), turbolbm::Error);
    CHECK_THROWS_AS(a->set_parameter("T0", {std::nan("")}), turbolbm::Error);
    a->set_parameter("T0", {0.9});
    for (rf::MultiLevelEngine* e : {a.get(), b.get(), passive.get()}) {   // the start takes the force too, so the values are set ahead of it
        start(*e, f, s, waves(f));
        e->run(6);
    }
    CHECK(equal(*a, *b));
    CHECK(!equal(*b, *passive));   // the force acts
    const auto c = given(0.8, 1.0, g0);
    c->set_parameter("beta", {0.0});
    start(*c, f, s, waves(f));
    c->run(6);
    CHECK(equal(*c, *passive));
}

TEST_CASE("tile levels: with the hybrid collision a box of tiles marks the same cells as the static patch and stays close to it, on one and two levels") {
    const auto close = [](const Flow& f, const Boxes& b, std::uint64_t steps) {
        const auto [fine, root] = box_against_patch(f, b, steps, false);
        MESSAGE("largest difference of a population: patches ", fine, ", root ", root);
        CHECK(fine < 1e-4);
        CHECK(root < 1e-4);
    };
    Flow f = flow("d2q9", "hrr");
    f.root = {24, 20, 1};
    close(f, {{1, 1, 0}, {4, 3, 1}, {}}, 20);
    close(f, {{1, 1, 0}, {5, 4, 1}, std::pair<U3, U3>{{3, 3, 0}, {8, 6, 1}}}, 20);
    close(f, {{1, 1, 0}, {5, 4, 1}, std::pair<U3, U3>{{3, 3, 0}, {8, 6, 1}}, {3, 2, 0}}, 20);
    f = flow("d3q19", "hrr");
    f.root = {16, 16, 16};
    close(f, {{1, 1, 1}, {3, 3, 3}, std::pair<U3, U3>{{3, 3, 3}, {5, 5, 4}}}, 10);
}

TEST_CASE("tile levels: with the hybrid collision levels over the whole domain equal the uniform grid bit for bit") {
    covers_domain(flow("d2q9", "hrr"), 1, 20);
    covers_domain(flow("d2q9", "hrr"), 2, 10);
    covers_domain(flow("d3q19", "hrr"), 1, 10);
}

TEST_CASE("tile levels: with WALE a box of tiles is close to the static patch, whose outer ghost layer has another eddy viscosity") {
    Flow f = flow("d2q9", "srt", "wale");
    f.root = {24, 20, 1};
    const auto [fine, root] = box_against_patch(f, {{1, 1, 0}, {4, 3, 1}, {}}, 20, false);
    MESSAGE("largest difference of a population: patch ", fine, ", root ", root);
    CHECK(fine < 1e-4);
    CHECK(root < 1e-4);
}

TEST_CASE("tile levels: the cell types of the caller follow a tile into its slot, and read_tiles gives the tiles in ascending id") {
    Flow f = flow("d2q9", "srt");
    f.root = {24, 24, 1};
    const rf::TileGrid g(tile_spec(f, 1, 1));
    const std::uint32_t solid = g.id({1, 1, 0}), a = g.id({3, 3, 0}), b = g.id({4, 4, 0}), late = g.id({2, 1, 0});
    auto ml = tile_engine(f, {4});
    const auto& groups = ml->built_model(1).registry.celltypes;
    const std::uint32_t wall = groups.find("kind")->code("wall"), beside = groups.find("wall_adjacent")->code("set");
    std::vector<std::uint32_t> asked;
    ml->set_tile_cell_types([&](std::uint32_t level, std::uint32_t id, std::span<std::byte> words) {
        CHECK(level == 1u);
        asked.push_back(id);
        const std::size_t w = words.size() / g.tile_cells();
        if (id == solid || id == late)
            for (std::size_t y = 5; y <= 7; ++y)
                for (std::size_t x = 4; x <= 6; ++x) std::memcpy(words.data() + w * (x + 12 * y), x == 5 && y == 6 ? &wall : &beside, w);
    });
    start(*ml, f, Sets{{a, b, a - 1}}, waves(f));
    ml->run(1);
    ml->set_tiles(Sets{{a, b, solid, late}});
    std::vector<std::uint32_t> every = all_tiles(g);
    std::sort(every.begin(), every.end());
    CHECK(asked == every);
    ml->run(1);
    ml->set_tiles(Sets{{solid, late}});
    ml->run(1);
    ml->set_tiles(Sets{{solid, a}});
    ml->run(1);
    CHECK(asked.size() == g.candidate_count());
    const rf::TileArray ct = ml->read_tiles(1, "celltype", true), u = ml->read_tiles(1, "u");
    CHECK(ct.ids == std::vector<std::uint32_t>{std::min(solid, a), std::max(solid, a)});
    const std::size_t w = md::elem_bytes(ct.elem);
    std::size_t walls = 0, marked = 0;
    for (std::size_t i = 0; i < ct.bytes.size() / w; ++i) {
        std::uint32_t v = 0;
        std::memcpy(&v, ct.bytes.data() + i * w, w);
        if (v == 0) continue;
        const std::size_t at = i - (solid < a ? 0u : 144u), x = at % 12, y = at / 12;
        CHECK((x >= 4 && x <= 6 && y >= 5 && y <= 7));
        CHECK(v == (x == 5 && y == 6 ? wall : beside));
        ++(v == wall ? walls : marked);
    }
    CHECK(walls == 1u);
    CHECK(marked == 8u);
    CHECK(u.shape == U3{8, 8, 1});
    std::vector<float> v(u.bytes.size() / 4);
    std::memcpy(v.data(), u.bytes.data(), u.bytes.size());
    const std::vector<float> all = [&] {
        const std::vector<std::byte> x = ml->driver(1).read("u");
        std::vector<float> y(x.size() / 4);
        std::memcpy(y.data(), x.data(), x.size());
        return y;
    }();
    std::size_t bad = 0;
    for (std::size_t c = 0; c < 2; ++c)
        for (std::size_t t = 0; t < 2; ++t)
            for (std::uint32_t y = 0; y < 8; ++y)
                for (std::uint32_t x = 0; x < 8; ++x) bad += v[((c * 2 + t) * 8 + y) * 8 + x] == all[c * ml->tile_grid(1).stored_cells() + ml->tile_grid(1).stored(ml->tile_grid(1).slot_of(u.ids[t]), {x + 2, y + 2, 0})] ? 0u : 1u;
    CHECK(bad == 0u);
}

TEST_CASE("tile levels: the same set changes nothing, and tiles that stay keep every bit when they move to other slots") {
    for (const char* subgrid : {"", "wale"}) {
        CAPTURE(subgrid);
        Flow f = flow("d2q9", "trt", subgrid, md::Elem::f16s, *subgrid == 0);
        f.root = {24, 24, 1};
        const rf::TileGrid g(tile_spec(f, 1, 1));
        const Sets a = {{g.id({1, 1, 0}), g.id({2, 1, 0}), g.id({1, 2, 0}), g.id({2, 2, 0}), g.id({4, 4, 0}), g.id({3, 1, 0})}};
        const std::vector<std::uint32_t> stay = {g.id({2, 2, 0}), g.id({4, 4, 0}), g.id({3, 1, 0})};
        Sets b = {stay};
        b[0].push_back(g.id({3, 2, 0}));
        auto ml = tile_engine(f, {8});
        start(*ml, f, a, waves(f));
        auto twin = tile_engine(f, {8});
        start(*twin, f, a, waves(f));
        ml->run(5);
        twin->run(5);
        for (const rf::TileChange& c : ml->set_tiles(a)) CHECK(c.empty());
        ml->run(5);
        twin->run(5);
        CHECK(same(of_tiles(*ml, 1, f, a[0]), of_tiles(*twin, 1, f, a[0])));
        const auto before = of_tiles(*ml, 1, f, stay);
        const auto viscosity = [&] {
            std::vector<std::vector<std::byte>> v;
            if (*subgrid == 0) return v;
            const rf::TileArray n = ml->read_tiles(1, "wale_nu_t");
            const std::size_t bytes = n.bytes.size() / n.ids.size();
            for (std::size_t i = 0; i < n.ids.size(); ++i)
                if (std::find(stay.begin(), stay.end(), n.ids[i]) != stay.end()) v.emplace_back(n.bytes.begin() + static_cast<std::ptrdiff_t>(i * bytes), n.bytes.begin() + static_cast<std::ptrdiff_t>((i + 1) * bytes));
            CHECK(v.size() == stay.size());
            CHECK(std::any_of(v[0].begin(), v[0].end(), [](std::byte x) { return x != std::byte{0}; }));
            return v;
        };
        const auto nut = viscosity();
        const std::vector<rf::TileChange> c = ml->set_tiles(b);
        CHECK(nut == viscosity());
        CHECK((c[0].moved.size() >= 1u) == !f.whole);
        CHECK(c[0].added.size() == 1u);
        CHECK(same(before, of_tiles(*ml, 1, f, stay)));
    }
}

TEST_CASE("tile levels: the slot of a tile has no influence on the result") {
    for (const char* subgrid : {"smagorinsky", "wale"}) {
        CAPTURE(subgrid);
        Flow f = flow("d2q9", "srt", subgrid);
        f.root = {24, 24, 1};
        const rf::TileGrid g(tile_spec(f, 1, 1));
        std::vector<std::uint32_t> ids = {g.id({1, 1, 0}), g.id({2, 1, 0}), g.id({1, 2, 0}), g.id({4, 4, 0}), g.id({5, 4, 0})};
        auto a = tile_engine(f, {5});
        start(*a, f, Sets{ids}, waves(f));
        const std::vector<std::uint32_t> other = {ids[3], ids[1], ids[4], ids[0], ids[2]};
        auto b = tile_engine(f, {9});
        start(*b, f, Sets{other}, waves(f));
        a->run(15);
        b->run(15);
        CHECK(same(of_tiles(*a, 1, f, ids), of_tiles(*b, 1, f, ids)));
        CHECK(roots(*a, *b, f, {0, 0, 0}).differ == 0u);
    }
}

TEST_CASE("tile levels: rest and uniform flow stay exact to round-off while the set changes, two levels, with a health check every step") {
    for (const char* lattice : {"d2q9", "d3q19"}) {
        for (const float u0 : {0.0f, 0.05f}) {
            CAPTURE(lattice);
            CAPTURE(u0);
            Flow f = flow(lattice, "trt", "wale");
            f.health = true;
            f.root = f.dim() == 2 ? U3{24, 24, 1} : U3{16, 16, 16};
            const Initial init = [&](std::uint32_t, U3) {
                Cell c;
                c.u[0] = u0;
                c.u[1] = -0.4f * u0;
                return c;
            };
            const rf::TileGrid g1(tile_spec(f, 1, 1)), g2(tile_spec(f, 2, 1));
            const std::uint32_t zt = f.dim() == 2 ? 1 : 3;
            auto ml = tile_engine(f, {g1.candidate_count(), 40});
            start(*ml, f, Sets{box_tiles(g1, {0, 0, 0}, {3, 3, zt}), {}}, init);
            std::mt19937 rng(11);
            const int rounds = f.dim() == 2 ? 12 : 6;
            for (int r = 0; r < rounds; ++r) {
                const U3 at = {static_cast<std::uint32_t>(rng() % 6), static_cast<std::uint32_t>(rng() % 6), f.dim() == 2 ? 0u : static_cast<std::uint32_t>(rng() % 4)};
                Sets s = {box_tiles(g1, at, {at[0] + 3, at[1] + 3, at[2] + zt}), {}};
                if (r % 3 != 0) s[1] = box_tiles(g2, {2 * at[0] + 1, 2 * at[1] + 1, f.dim() == 2 ? 0u : 2 * at[2] + 1}, {2 * at[0] + 5, 2 * at[1] + 4, f.dim() == 2 ? 1u : 2 * at[2] + 3});
                if (r == rounds - 2) s = {{}, {}};
                ml->set_tiles(s);
                ml->run(3);
            }
            double worst = 0.0;
            for (std::uint32_t l = 1; l <= 2; ++l) {
                const rf::TileArray u = ml->read_tiles(l, "u"), rho = ml->read_tiles(l, "rho");
                REQUIRE(!u.ids.empty());
                std::vector<float> v(u.bytes.size() / 4), p(rho.bytes.size() / 4);
                std::memcpy(v.data(), u.bytes.data(), u.bytes.size());
                std::memcpy(p.data(), rho.bytes.data(), rho.bytes.size());
                const std::size_t n = v.size() / u.components;
                for (std::size_t i = 0; i < v.size(); ++i) worst = std::max(worst, std::abs(static_cast<double>(v[i]) - (i < n ? u0 : i < 2 * n ? -0.4f * u0 : 0.0f)));
                for (const float x : p) worst = std::max(worst, std::abs(static_cast<double>(x) - 1.0));
            }
            CHECK(worst < 1e-6);
            CHECK(ml->warnings().empty());
        }
    }
}

TEST_CASE("tile levels: a level that keeps its set follows the parent tiles that change their slots") {
    Flow f = flow("d2q9", "trt", "smagorinsky");
    f.root = {24, 24, 1};
    const rf::TileGrid g1(tile_spec(f, 1, 1)), g2(tile_spec(f, 2, 1));
    const std::vector<std::uint32_t> inner = box_tiles(g2, {3, 3, 0}, {5, 5, 1});
    const std::uint32_t far1 = g1.id({5, 5, 0}), far2 = g1.id({4, 5, 0});
    const std::vector<std::uint32_t> need = {g1.id({1, 1, 0}), g1.id({2, 1, 0}), g1.id({1, 2, 0}), g1.id({2, 2, 0})};
    auto ml = tile_engine(f, {6, 4});
    start(*ml, f, Sets{{far1, need[0], far2, need[1], need[2], need[3]}, inner}, waves(f));
    auto twin = tile_engine(f, {6, 4});   // whose tiles need not move
    start(*twin, f, Sets{{need[0], need[1], need[2], need[3], far1, far2}, inner}, waves(f));
    ml->run(3);
    twin->run(3);
    const auto fine = of_tiles(*ml, 2, f, inner);
    const std::vector<rf::TileChange> c = ml->set_tiles(Sets{need, inner});
    CHECK(c[0].moved.size() == (f.whole ? 0u : 2u));
    CHECK(c[1].empty());
    CHECK(same(fine, of_tiles(*ml, 2, f, inner)));
    CHECK(twin->set_tiles(Sets{need, inner})[0].moved.empty());
    ml->run(4);
    twin->run(4);
    CHECK(roots(*ml, *twin, f, {0, 0, 0}).differ == 0u);
    CHECK(same(of_tiles(*ml, 1, f, need), of_tiles(*twin, 1, f, need)));
    CHECK(same(of_tiles(*ml, 2, f, inner), of_tiles(*twin, 2, f, inner)));
}

TEST_CASE("tile levels: setup() again after another assign_tiles gives the run of a new engine") {
    Flow f = flow("d2q9", "srt", "wale");
    f.root = {24, 24, 1};
    const rf::TileGrid g(tile_spec(f, 1, 1));
    const Sets first = {box_tiles(g, {0, 0, 0}, {3, 2, 1})}, second = {box_tiles(g, {2, 2, 0}, {4, 4, 1})};
    auto a = tile_engine(f, {8}), b = tile_engine(f, {8});
    start(*a, f, first, waves(f));
    start(*a, f, second, waves(f));
    start(*b, f, second, waves(f));
    CHECK(a->step() == 0u);
    a->run(5);
    b->run(5);
    CHECK(roots(*a, *b, f, {0, 0, 0}).differ == 0u);
    CHECK(same(of_tiles(*a, 1, f, second[0]), of_tiles(*b, 1, f, second[0])));
}

TEST_CASE("tile levels: one long run gives every cell of every level the bits of many short ones") {
    for (const char* subgrid : {"smagorinsky", "wale"}) {
        for (const std::uint32_t health : {0u, 5u}) {
            CAPTURE(subgrid);
            CAPTURE(health);
            Flow f = flow("d2q9", "trt", subgrid);
            f.root = {40, 40, 1};
            f.block = 8;
            f.health = health != 0;
            f.health_interval = health;
            const Sets s = {box_tiles(rf::TileGrid(tile_spec(f, 1, 1)), {0, 0, 0}, {4, 4, 1}), box_tiles(rf::TileGrid(tile_spec(f, 2, 1)), {1, 1, 0}, {6, 6, 1})};
            auto a = tile_engine(f, {16, 25}), b = tile_engine(f, {16, 25});
            b->set_full_coupling(true);
            start(*a, f, s, waves(f));
            start(*b, f, s, waves(f));
            a->run(12);
            for (int i = 0; i < 12; ++i) b->run(1);
            CHECK(roots(*a, *b, f, {0, 0, 0}).differ == 0u);
            for (std::uint32_t l = 1; l <= 2; ++l) CHECK(same(of_tiles(*a, l, f, s[l - 1]), of_tiles(*b, l, f, s[l - 1])));
            if (std::string(subgrid) == "wale")
                for (std::size_t l = 0; l < 2; ++l) CHECK((l == 0 ? a->driver(0).read("wale_nu_t") == b->driver(0).read("wale_nu_t") : a->read_tiles(1, "wale_nu_t").bytes == b->read_tiles(1, "wale_nu_t").bytes));
        }
    }
}

TEST_CASE("tile levels: whatever reads a covered cell after a long run finds the full restriction") {
    for (const char* subgrid : {"smagorinsky", "wale"}) {
        CAPTURE(subgrid);
        Flow f = flow("d2q9", "trt", subgrid);
        f.root = {40, 40, 1};
        f.block = 8;
        const rf::TileGrid g1(tile_spec(f, 1, 1)), g2(tile_spec(f, 2, 1));
        const Sets s = {box_tiles(g1, {0, 0, 0}, {4, 4, 1}), box_tiles(g2, {1, 1, 0}, {6, 6, 1})};
        auto a = tile_engine(f, {16, 25}), b = tile_engine(f, {16, 25});
        b->set_full_coupling(true);
        start(*a, f, s, waves(f));
        start(*b, f, s, waves(f));
        const auto go = [&](int n) {
            a->run(static_cast<std::uint64_t>(n));
            for (int i = 0; i < n; ++i) b->run(1);
        };
        const auto signal = [&](rf::MultiLevelEngine& ml, std::size_t l) {
            rf::SensorSpec sp;
            sp.dim = 2;
            sp.block = f.block;
            sp.buffer = 2;
            sp.ref = 0.05;
            const bool tiled = l > 0, whole = tiled && f.whole;
            sp.interior = tiled ? U3{2 * f.block, 2 * f.block, 1} : f.root;
            sp.stored = whole ? ml.tile_grid(l).cells() : tiled ? ml.tile_grid(l).tile_shape() : f.root;
            sp.pad_lo = tiled && !whole ? U3{2, 2, 0} : U3{0, 0, 0};
            sp.placed = whole;
            if (whole) sp.brick = ml.tile_grid(l).brick();
            sp.tiles = tiled ? ml.tile_grid(l).spec().capacity : 1;
            if (!tiled || whole) sp.periodic = {true, true, false};
            const auto& ct = ml.built_model(l).registry.celltypes;
            sp.celltype_elem = ct.elem();
            sp.kind_mask = ct.find("kind")->mask();
            sp.kind_fluid = ct.find("kind")->code("fluid");
            rf::BlockSensor sensor(be::test_device(), sp);
            sm::Driver& d = ml.driver(l);
            (void)d.bring_current("u");
            return sensor.evaluate(d.queue(), d.buffer("u"), d.buffer("celltype"), tiled ? ml.tile_grid(l).active() : 1, 0.02f, 0.01f, {}, tiled ? ml.tile_grid(l).places() : std::vector<std::array<std::uint32_t, 4>>{});
        };
        const auto readers = [&](const char* when) {
            CAPTURE(when);
            for (std::size_t l = 0; l <= 2; ++l) {
                CAPTURE(l);
                if (l > 0 && a->tile_grid(l).active() == 0) continue;
                const auto x = signal(*a, l), y = signal(*b, l);
                REQUIRE(x.size() == y.size());
                bool equal = true, seen = false;
                for (std::size_t i = 0; i < x.size(); ++i) {
                    equal = equal && std::memcmp(&x[i], &y[i], sizeof x[i]) == 0;
                    seen = seen || x[i].max > 0.0f;
                }
                CHECK_MESSAGE(equal, "sensor");
                CHECK(seen);
                for (const char* name : {"rho", "u"}) {
                    if (l == 0) CHECK_MESSAGE(a->read_field(0, name, false).bytes == b->read_field(0, name, false).bytes, "root output");
                    else CHECK_MESSAGE(a->read_tiles(l, name).bytes == b->read_tiles(l, name).bytes, "tile output");
                }
            }
        };
        go(7);
        readers("two levels");
        const Sets fewer = {box_tiles(g1, {0, 0, 0}, {4, 4, 1}), box_tiles(g2, {1, 1, 0}, {5, 6, 1})}, one = {fewer[0], {}}, corner = {box_tiles(g1, {0, 0, 0}, {3, 4, 1}), {}}, none = {{}, {}};
        const std::pair<const char*, const Sets*> sets[] = {{"tiles of level 2 off", &fewer}, {"level 2 empty", &one}, {"tiles of level 1 off", &corner}, {"no tiles", &none}, {"tiles again", &s}};
        for (const auto& [when, set] : sets) {
            a->set_tiles(*set);
            b->set_tiles(*set);
            readers(when);
            go(6);
            readers(when);
        }
    }
}

TEST_CASE("tile levels: a regrid of level 2 alone reads the cells of level 1 after its links are undone") {
    Flow f = flow("d3q19", "srt");
    f.root = {64, 64, 64};
    f.block = 8;
    const rf::TileGrid one(tile_spec(f, 1, 1)), two(tile_spec(f, 2, 1));
    std::vector<std::uint32_t> few, many;
    for (std::uint32_t k : {3u, 4u}) few.push_back(two.id({k, 3, 3}));
    many = few;
    for (std::uint32_t k = 6; k < 12; ++k)
        for (std::uint32_t j : {7u, 8u}) many.push_back(two.id({k, j, 8}));
    const Sets before{all_tiles(one), few}, after{before[0], many};
    const auto a = tile_engine(f, room(after)), full = tile_engine(f, room(after));
    full->set_full_coupling(true);
    for (rf::MultiLevelEngine* e : {a.get(), full.get()}) {
        start(*e, f, before, waves(f));
        for (int i = 0; i < 3; ++i) {
            e->run(2);
            e->set_tiles(after);
            e->run(1);
            e->set_tiles(before);
        }
        e->run(2);
        e->set_tiles(after);
    }
    for (std::uint32_t l = 1; l <= 2; ++l) CHECK_MESSAGE(same(of_tiles(*a, l, f, after[l - 1]), of_tiles(*full, l, f, after[l - 1])), "level ", l);
}

TEST_CASE("tile levels: single populations between tiles give the bits of whole ghost layers, nothing reads the ghost cells of linked tiles, and the slots have no influence, also beside walls") {
    struct Case {
        const char *lattice, *collision, *subgrid;
        bool scalar, walls;
        md::Elem storage;
    };
    const Case cases[] = {{"d2q9", "trt", "smagorinsky", false, false, md::Elem::f32}, {"d2q9", "srt", "", true, false, md::Elem::f32},      {"d2q9", "trt", "smagorinsky", false, true, md::Elem::f16s},
                          {"d2q9", "srt", "", true, true, md::Elem::f32},              {"d2q9", "trt", "wale", false, true, md::Elem::f32},  {"d3q19", "rr", "smagorinsky", false, false, md::Elem::f32},
                          {"d3q19", "trt", "", true, true, md::Elem::f32},             {"d3q19", "trt", "wale", false, true, md::Elem::f32}, {"d3q27", "cumulant", "", false, false, md::Elem::f32},
                          {"d3q27", "trt", "smagorinsky", false, true, md::Elem::f32}};
    for (const Case& k : cases) {
        CAPTURE(std::string(k.lattice));
        CAPTURE(std::string(k.collision));
        CAPTURE(std::string(k.subgrid));
        CAPTURE(k.scalar);
        CAPTURE(k.walls);
        Flow f = flow(k.lattice, k.collision, k.subgrid, k.storage, k.scalar);
        const bool flat = f.dim() == 2;
        f.root = flat ? U3{32, 32, 1} : U3{16, 16, 16};
        const Solid solid = k.walls ? shapes(f) : Solid{};
        const Sets s = two_ells(f), other = backwards(s), fewer = {s[0], {s[1].front()}};
        const auto a = tile_engine(f, room(s)), full = tile_engine(f, room(s)), unlinked = tile_engine(f, room(s)), linked = tile_engine(f, room(s)), moved = tile_engine(f, room(s));
        unlinked->set_links(false);
        bool spoil = false;
        spoil_linked(*linked, spoil);
        full->set_full_coupling(true);
        for (rf::MultiLevelEngine* e : {a.get(), full.get(), unlinked.get(), linked.get()}) start(*e, f, s, waves(f), solid);
        start(*moved, f, other, waves(f), solid);
        CHECK(a->tile_grid(1).slots() != moved->tile_grid(1).slots());
        const auto equal = [&](const Sets& now, const char* when) {
            for (rf::MultiLevelEngine* e : {full.get(), unlinked.get(), linked.get(), moved.get()}) {
                const std::string who = std::string(e == full.get() ? "full scheme, " : e == moved.get() ? "other slots, " : e == linked.get() ? "NaN in the linked ghost cells, " : "without links, ") + when;
                CHECK_MESSAGE(roots(*a, *e, f, {0, 0, 0}).differ == 0u, who);
                for (std::uint32_t l = 1; l <= 2; ++l) CHECK_MESSAGE(same(of_tiles(*a, l, f, now[l - 1]), of_tiles(*e, l, f, now[l - 1])), who, ", level ", l);
                if (std::string(k.subgrid) != "wale") continue;
                for (std::uint32_t l = 1; l <= 2; ++l) CHECK_MESSAGE(a->read_tiles(l, "wale_nu_t").bytes == e->read_tiles(l, "wale_nu_t").bytes, who, ", eddy viscosity of level ", l);
            }
        };
        const auto go = [&](std::uint64_t n) {
            spoil = n > 1;
            for (rf::MultiLevelEngine* e : {a.get(), full.get(), unlinked.get(), linked.get(), moved.get()}) e->run(n);
        };
        go(1);
        equal(s, "one step");
        go(flat ? 19 : 8);
        equal(s, "two levels");
        const auto set = [&](const Sets& now) {
            for (rf::MultiLevelEngine* e : {a.get(), full.get(), unlinked.get(), linked.get(), moved.get()}) e->set_tiles(now);
        };
        set(fewer);
        go(4);
        set(s);
        go(3);
        go(5);
        equal(s, "after two regrids");
        const rf::TileArray u = a->read_tiles(2, "u");
        bool finite = true, moves = false;
        for (std::size_t i = 0; i < u.bytes.size() / 4; ++i) {
            float v = 0;
            std::memcpy(&v, u.bytes.data() + 4 * i, 4);
            finite = finite && std::isfinite(v) && std::abs(v) < 0.3f;
            moves = moves || std::abs(v) > 0.005f;
        }
        CHECK(finite);
        CHECK(moves);
        if (k.walls) {
            std::size_t mixed = 0;
            for (const U3& c : tile_cells(a->tile_grid(1))) mixed += !solid(1, c) && solid(0, {c[0] / 2, c[1] / 2, c[2] / 2}) ? 1u : 0u;
            CHECK(mixed > 0u);
        }
    }
}

TEST_CASE("tile levels beside walls: one level over the whole domain equals the uniform fine grid with the walls of the fine grid") {
    for (const char* lattice : {"d2q9", "d3q27"})
        for (const char* subgrid : {"", "smagorinsky", "wale"}) {
            CAPTURE(std::string(lattice));
            CAPTURE(std::string(subgrid));
            Flow f = flow(lattice, "trt", subgrid);
            f.root = f.dim() == 2 ? U3{32, 32, 1} : U3{16, 16, 16};
            const Solid solid = shapes(f);
            Uniform u = uniform(f, 1, waves(f), solid);
            const Sets s = {all_tiles(rf::TileGrid(tile_spec(f, 1, 1)))};
            const auto ml = tile_engine(f, room(s));
            start(*ml, f, s, waves(f), solid);
            ml->run(6);
            u.drv->run(12);
            u.drv->finish();
            const Diff d = tiles_against_uniform(*ml, 1, *u.drv, f);
            CHECK(d.cells > 0u);
            CHECK(d.differ == 0u);
        }
}
