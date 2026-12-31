#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <string>

#include "base/error.hpp"
#include "level_rig.hpp"

using namespace adaptive_rig;

namespace {

turbolbm::ErrorKind kind_of(const std::function<void()>& go) {
    try {
        go();
    } catch (const turbolbm::Error& e) {
        return e.kind();
    }
    FAIL("no error");
    return turbolbm::ErrorKind::Internal;
}

std::string text_of(const std::function<void()>& go) {
    try {
        go();
    } catch (const turbolbm::Error& e) {
        return e.what();
    }
    return "no error";
}

/* The engine of tile_engine with other options or parameters of the unrefined grid. */
std::unique_ptr<rf::MultiLevelEngine> changed_engine(const Flow& f, const std::vector<std::uint32_t>& capacity, const std::function<void(rf::MultiLevelEngine::PatchSetup&)>& change) {
    std::vector<rf::MultiLevelEngine::PatchSetup> s = {level_setup(f, uniform_geometry(f, 0), options(f))};
    for (std::uint32_t l = 1; l <= capacity.size(); ++l) {
        const rf::TileSpec t = tile_spec(f, l, capacity[l - 1]);
        s.push_back(level_setup(f, rf::tile_level_geometry(t), options(f)));
        s.back().tiles = t;
    }
    change(s[0]);
    auto ml = std::make_unique<rf::MultiLevelEngine>(be::test_device(), modules(), std::move(s));
    ml->set_spoil_due(f.spoil);
    return ml;
}

void check_equal(rf::MultiLevelEngine& a, rf::MultiLevelEngine& b, const Flow& f, const Sets& s) {
    CHECK(a.step() == b.step());
    CHECK(roots(a, b, f, {0, 0, 0}).differ == 0u);
    for (std::uint32_t l = 1; l <= s.size(); ++l) CHECK_MESSAGE(same(of_tiles(a, l, f, s[l - 1]), of_tiles(b, l, f, s[l - 1])), "level ", l);
}

}

TEST_CASE("tile levels: after an error inside run() the levels are out of step, and the engine refuses to go on until setup()") {
    Flow f = flow("d2q9", "trt", "smagorinsky");
    f.root = {32, 32, 1};
    const Sets s = two_ells(f);
    using K = turbolbm::ErrorKind;
    struct Stop : std::runtime_error {
        Stop() : std::runtime_error("stop") {}
    };
    bool armed = false;
    const auto watch = [&](rf::MultiLevelEngine& e) {   // throws after the first of the two steps of level 1
        sm::Consumer c;
        c.name = "stop";
        c.fields = {"u"};
        c.start = 1;
        c.every = 1;
        c.on_sample = [&armed](sm::Driver&, std::uint64_t t) {
            if (armed && t % 2 == 1) throw Stop{};
        };
        (void)e.driver(1).add_consumer(std::move(c));
    };
    const auto a = tile_engine(f, room(s)), b = tile_engine(f, room(s));
    for (rf::MultiLevelEngine* e : {a.get(), b.get()}) start(*e, f, s, waves(f));
    watch(*a);
    const auto equal = [&](const std::string& when) {
        CHECK(a->step() == b->step());
        CHECK_MESSAGE(roots(*a, *b, f, {0, 0, 0}).differ == 0u, when);
        for (std::uint32_t l = 1; l <= 2; ++l) CHECK_MESSAGE(same(of_tiles(*a, l, f, s[l - 1]), of_tiles(*b, l, f, s[l - 1])), when, ", level ", l);
    };
    a->run(3);
    b->run(3);
    armed = true;
    CHECK_THROWS_AS(a->run(5), Stop);
    armed = false;
    CHECK(a->patch_step(1) != 2 * a->patch_step(0));
    for (int i = 0; i < 2; ++i) CHECK(kind_of([&] { a->run(1); }) == K::Internal);
    CHECK(kind_of([&] { a->set_tiles(Sets{s[0], {}}); }) == K::Internal);
    CHECK_NOTHROW((void)a->read_field(0, "u"));
    CHECK_NOTHROW((void)a->read_tiles(1, "u"));
    CHECK_NOTHROW((void)a->read_tiles(2, "rho"));
    for (rf::MultiLevelEngine* e : {a.get(), b.get()}) {
        start(*e, f, s, waves(f));   // ends with setup()
        e->run(4);
    }
    equal("after setup()");

    Flow h = f;   // a numerical stop
    h.health = true;
    h.health_velocity = 1e-3;
    const auto e = tile_engine(h, room(s));
    start(*e, h, s, waves(h));
    CHECK(kind_of([&] { e->run(20); }) == K::Numerical);
    CHECK(kind_of([&] { e->run(1); }) == K::Internal);
    CHECK_NOTHROW((void)e->read_field(0, "u"));   // the failed checks of all levels have ended with run()
    CHECK_NOTHROW((void)e->read_tiles(1, "u"));
    CHECK_NOTHROW((void)e->read_tiles(2, "u"));

    rf::PatchDecl d;   // fixed patches go on as before
    d.lo = {8, 8, 0};
    d.hi = {20, 20, 1};
    const auto p = static_engine(f, {d}, waves(f));
    watch(*p);
    armed = true;
    CHECK_THROWS_AS(p->run(5), Stop);
    armed = false;
    CHECK_NOTHROW(p->run(1));
}

TEST_CASE("tile levels: refusals leave the state as it was; tiles that do not fit the grid are refused at construction") {
    Flow f = flow("d2q9", "srt");
    f.root = {24, 24, 1};
    const rf::TileGrid g1(tile_spec(f, 1, 1)), g2(tile_spec(f, 2, 1));
    const Sets a = {box_tiles(g1, {0, 0, 0}, {3, 3, 1}), box_tiles(g2, {1, 1, 0}, {3, 3, 1})};
    auto ml = tile_engine(f, {9, 6});
    start(*ml, f, a, waves(f));
    ml->run(2);
    const auto before = of_tiles(*ml, 1, f, a[0]);
    using K = turbolbm::ErrorKind;
    CHECK(kind_of([&] { ml->set_tiles(Sets{a[0]}); }) == K::InvalidArgument);
    CHECK(kind_of([&] { ml->set_tiles(Sets{{0, 0}, {}}); }) == K::InvalidArgument);
    CHECK(kind_of([&] { ml->set_tiles(Sets{box_tiles(g1, {0, 0, 0}, {5, 2, 1}), {}}); }) == K::InvalidArgument);   // 10 tiles, 9 slots
    CHECK(kind_of([&] { ml->set_tiles(Sets{{g1.id({0, 0, 0})}, a[1]}); }) == K::InvalidArgument);   // not nested
    CHECK(same(before, of_tiles(*ml, 1, f, a[0])));
    ml->run(1);
    ml->assign_tiles(Sets{{g1.id({2, 2, 0})}, {}});   // the cells of these tiles hold nothing until setup()
    CHECK(kind_of([&] { ml->run(1); }) == K::InvalidArgument);
    start(*ml, f, a, waves(f));
    ml->run(1);

    const auto refused = [&](const std::function<void(rf::MultiLevelEngine::PatchSetup&)>& change) {
        std::vector<rf::MultiLevelEngine::PatchSetup> s = {level_setup(f, uniform_geometry(f, 0), options(f))};
        const rf::TileSpec t = tile_spec(f, 1, 2);
        s.push_back(level_setup(f, rf::tile_level_geometry(t), options(f)));
        s.back().tiles = t;
        change(s.back());
        return kind_of([&] { rf::MultiLevelEngine e(be::test_device(), modules(), std::move(s)); }) == K::Configuration;
    };
    CHECK(refused([](auto& s) { s.tiles->block = 5; }));
    CHECK(refused([](auto& s) { s.tiles->root = {28, 24, 1}; }));
}

TEST_CASE("tile levels: a tile takes fluid and walls at rest without a fixed temperature only, and the run goes on after the refusal") {
    Flow f = flow("d2q9", "srt");
    f.root = {24, 24, 1};
    f.scalar = true;
    const rf::TileGrid g1(tile_spec(f, 1, 1)), g2(tile_spec(f, 2, 1));
    const Sets s = {box_tiles(g1, {0, 0, 0}, {3, 3, 1}), box_tiles(g2, {1, 1, 0}, {3, 3, 1})}, next = {box_tiles(g1, {0, 0, 0}, {3, 4, 1}), s[1]};
    const auto a = tile_engine(f, {16, 6}), b = tile_engine(f, {16, 6});
    for (rf::MultiLevelEngine* e : {a.get(), b.get()}) {
        start(*e, f, s, waves(f));
        e->run(3);
    }
    const auto& ct = a->built_model(1).registry.celltypes;
    const md::BitGroup &kind = *ct.find("kind"), &heat = *ct.find("thermal_kind");
    const std::size_t w = md::elem_bytes(ct.elem());
    const std::vector<std::byte> fluid = solid_words(a->built_model(1), f, 1, tile_cells(a->tile_grid(1)), [](std::uint32_t, U3) { return false; });
    const std::string why = "a cell of a tile is neither fluid nor a wall at rest without a fixed temperature";
    using K = turbolbm::ErrorKind;
    for (const std::uint32_t code : {kind.code("pressure"), kind.code("moving_wall"), kind.code("equilibrium"), kind.code("wall") | heat.code("fixed")}) {
        CAPTURE(code);
        std::vector<std::byte> words = fluid;
        std::memcpy(words.data() + words.size() - w, &code, w);   // the last cell of the last tile
        const auto upload = [&] { a->upload_tiles(1, "celltype", words); };
        CHECK(kind_of(upload) == K::InvalidArgument);
        CHECK(text_of(upload).find(why) != std::string::npos);
        // The same from the function that gives the cell types, in a tile that is not in use.
        a->set_tile_cell_types([&, code](std::uint32_t level, std::uint32_t id, std::span<std::byte> to) {
            if (level == 1 && id == g1.id({5, 5, 0})) std::memcpy(to.data(), &code, w);
        });
        const auto regrid = [&] { a->set_tiles(next); };
        CHECK(kind_of(regrid) == K::InvalidArgument);
        CHECK(text_of(regrid).find(why) != std::string::npos);
        CHECK(a->tile_grid(1).active() == s[0].size());
    }
    check_equal(*a, *b, f, s);
    for (rf::MultiLevelEngine* e : {a.get(), b.get()}) {
        e->set_tile_cell_types([](std::uint32_t, std::uint32_t, std::span<std::byte>) {});
        e->run(2);
        e->set_tiles(next);
        e->run(3);
    }
    check_equal(*a, *b, f, next);
}

TEST_CASE("tile levels: one step alone cannot be announced, nor follow an announcement") {
    Flow f = flow("d2q9", "trt", "smagorinsky");
    f.root = {32, 32, 1};
    const Sets s = two_ells(f);
    const auto a = tile_engine(f, room(s)), b = tile_engine(f, room(s));
    for (rf::MultiLevelEngine* e : {a.get(), b.get()}) start(*e, f, s, waves(f));
    using K = turbolbm::ErrorKind;
    CHECK(kind_of([&] { a->run(2, 1); }) == K::InvalidArgument);
    CHECK(a->step() == 0u);
    a->run(2, 4);
    CHECK(kind_of([&] { a->run(1); }) == K::InvalidArgument);
    CHECK(kind_of([&] { a->run(1, 1); }) == K::InvalidArgument);
    CHECK(a->step() == 2u);
    a->run(1, 3);   // one step with more to come is no step alone
    a->run(3);
    b->run(6);
    check_equal(*a, *b, f, s);
}

TEST_CASE("tile levels: a parameter that would switch buoyancy on is refused, and the scalar runs on") {
    Flow f = flow("d2q9", "srt");
    f.root = {32, 32, 1};
    f.scalar = true;
    const Sets s = two_ells(f);
    const std::vector<double> down = {0.0, -1e-4, 0.0}, none = {0.0, 0.0, 0.0};
    using K = turbolbm::ErrorKind;
    const auto a = tile_engine(f, room(s)), b = tile_engine(f, room(s));
    for (rf::MultiLevelEngine* e : {a.get(), b.get()}) {
        start(*e, f, s, waves(f));
        e->run(2);
    }
    const auto refused = [](rf::MultiLevelEngine& e, const char* name, const std::vector<double>& v) {
        const auto go = [&] { e.set_parameter(name, v); };
        CHECK(kind_of(go) == K::Configuration);
        CHECK(text_of(go).find("buoyancy") != std::string::npos);
    };
    a->set_parameter("beta", {0.1});
    refused(*a, "gravity", down);
    a->run(3);
    a->set_parameter("beta", {0.0});
    a->set_parameter("gravity", down);
    refused(*a, "beta", {0.1});
    a->run(3);
    a->set_parameter("gravity", none);
    CHECK_THROWS_AS(a->set_parameter("beta", {0.1, 0.2}), turbolbm::Error);   // a value that is refused does not count
    CHECK_NOTHROW(a->set_parameter("gravity", down));
    a->set_parameter("gravity", none);
    a->set_parameter("beta", {0.1});
    a->run(2);
    b->run(8);
    check_equal(*a, *b, f, s);   // beta or gravity alone does nothing

    for (const bool beta : {false, true}) {   // the other one was given at construction
        CAPTURE(beta);
        const auto e = changed_engine(f, room(s), [&](auto& p) { p.model_cfg.params[beta ? "beta" : "gravity"] = md::ParamValue{beta ? std::vector<double>{0.1} : down, false}; });
        start(*e, f, s, waves(f));
        if (beta) refused(*e, "gravity", down);
        else refused(*e, "beta", {0.1});
        CHECK_NOTHROW(e->run(2));
    }
}

TEST_CASE("tile levels: after a setup() that throws the engine refuses to run until a setup() succeeds") {
    Flow f = flow("d2q9", "srt");
    f.root = {32, 32, 1};
    const Sets s = two_ells(f);
    const auto a = changed_engine(f, room(s), [](auto& p) { p.driver_opt.checks = sm::CheckPolicy::strict; }), b = tile_engine(f, room(s));
    using K = turbolbm::ErrorKind;
    const std::vector<float> fast(static_cast<std::size_t>(f.dim()) * f.root[0] * f.root[1], 0.5f);
    for (const bool first : {true, false}) {   // the first setup(), and one after a run
        CAPTURE(first);
        if (first) a->assign_tiles(s);
        else a->run(3);
        a->upload_initial(0, "u", raw(fast));   // the check of the unrefined grid refuses it, when the finer levels are done
        CHECK(kind_of([&] { a->setup(); }) == K::Configuration);
        for (int i = 0; i < 2; ++i) CHECK(kind_of([&] { a->run(2); }) == K::Internal);
        CHECK(kind_of([&] { a->set_tiles(Sets{s[0], {}}); }) == K::Internal);
        for (rf::MultiLevelEngine* e : {a.get(), b.get()}) {
            start(*e, f, s, waves(f));
            e->run(4);
        }
        check_equal(*a, *b, f, s);
    }
}

TEST_CASE("tile levels: a state cannot be taken or given yet, and the run goes on after the refusal") {
    Flow f = flow("d2q9", "trt", "smagorinsky");
    f.root = {32, 32, 1};
    const Sets s = two_ells(f);
    const auto a = tile_engine(f, room(s)), b = tile_engine(f, room(s));
    using K = turbolbm::ErrorKind;
    CHECK(kind_of([&] { (void)a->raw_states(); }) == K::Configuration);
    for (rf::MultiLevelEngine* e : {a.get(), b.get()}) {
        start(*e, f, s, waves(f));
        e->run(3);
    }
    const std::vector<sm::RawState> none(3);
    CHECK(kind_of([&] { (void)a->raw_states(); }) == K::Configuration);
    CHECK(kind_of([&] { a->restore(none); }) == K::Configuration);
    CHECK(kind_of([&] { a->restore({}); }) == K::Configuration);
    for (rf::MultiLevelEngine* e : {a.get(), b.get()}) e->run(3);
    CHECK(a->step() == 6u);
    CHECK(roots(*a, *b, f, {0, 0, 0}).differ == 0u);
    for (std::uint32_t l = 1; l <= 2; ++l) CHECK(same(of_tiles(*a, l, f, s[l - 1]), of_tiles(*b, l, f, s[l - 1])));
}

TEST_CASE("tile levels: a model that tiles cannot run is refused with the same text in both storage forms, before a grid is built") {
    Flow f = flow("d2q9", "srt");
    f.root = {24, 24, 1};
    f.scalar = true;
    const auto set = [](md::ModelConfig& c, const char* name, std::vector<double> v) { c.params[name] = md::ParamValue{std::move(v), false}; };
    /* The parameter body1_T_w without a moving body stops the construction of the unrefined grid, which is the first. A refusal that comes later would not be seen. */
    const auto text = [&](bool whole, const std::function<void(md::ModelConfig&)>& change) {
        Flow g = f;
        g.whole = whole;
        const rf::TileSpec t = tile_spec(g, 1, 4);
        std::vector<rf::MultiLevelEngine::PatchSetup> s = {level_setup(g, uniform_geometry(g, 0), options(g)), level_setup(g, rf::tile_level_geometry(t), options(g))};
        s[1].tiles = t;
        for (auto& p : s) change(p.model_cfg);
        set(s[0].model_cfg, "body1_T_w", {1.0});
        try {
            rf::MultiLevelEngine e(be::test_device(), modules(), std::move(s));
        } catch (const turbolbm::Error& e) {
            CHECK(e.kind() == turbolbm::ErrorKind::Configuration);
            return std::string(e.what());
        }
        FAIL("no error");
        return std::string();
    };
    const auto has = [](const std::string& t, const std::string& part) { return t.find(part) != std::string::npos; };
    struct Case {
        const char* names;   // what the text has to name
        std::function<void(md::ModelConfig&)> change;
    };
    const auto with = [](std::vector<std::string> names) {
        return [names](md::ModelConfig& c) { c.modules.insert(c.modules.end(), names.begin(), names.end()); };
    };
    const std::vector<Case> refused = {
        {"'observe.force'", with({"observe.force"})},
        {"'observe.reduce'", with({"observe.reduce"})},
        {"'boundary.pressure'", with({"boundary.pressure"})},
        {"'boundary.interpolated'", with({"boundary.interpolated"})},
        {"'boundary.open'", with({"boundary.open"})},
        {"'particles'", with({"particles"})},
        {"'force_static'", with({"force.static"})},
        {"'streaming.inplace'", [](md::ModelConfig& c) { std::replace(c.modules.begin(), c.modules.end(), std::string("streaming.inplace"), std::string("streaming.two_array")); }},
        {"'implicit'", [](md::ModelConfig& c) { c.wall = md::WallMode::implicit; }},
        {"stochastic rounding", [](md::ModelConfig& c) { c.stochastic_rounding = true; }},
        {"buoyancy", [&](md::ModelConfig& c) { set(c, "beta", {0.1}), set(c, "gravity", {0.0, -1e-4, 0.0}); }},
    };
    for (const Case& k : refused) {
        CAPTURE(std::string(k.names));
        const std::string slots = text(false, k.change), whole = text(true, k.change);
        CHECK_MESSAGE(has(slots, "adaptive refinement: "), slots);
        CHECK_MESSAGE(has(slots, k.names), slots);
        CHECK(slots == whole);
    }
    // What tiles can run gets as far as the unrefined grid.
    const std::vector<std::function<void(md::ModelConfig&)>> accepted = {[](md::ModelConfig&) {}, [&](md::ModelConfig& c) { set(c, "beta", {0.1}); }, [&](md::ModelConfig& c) { set(c, "gravity", {0.0, -1e-4, 0.0}); }};
    for (std::size_t i = 0; i < accepted.size(); ++i)
        for (const bool whole : {false, true}) {
            CAPTURE(i);
            const std::string t = text(whole, accepted[i]);
            CHECK_MESSAGE(has(t, "body1_T_w"), t);
            CHECK_MESSAGE(!has(t, "adaptive refinement"), t);
        }
}
