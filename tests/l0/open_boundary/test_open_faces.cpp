#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "assembler/m17b_support.hpp"
#include "obc_1_rig.hpp"

namespace {

using namespace turbolbm_obc1;

using Planes = std::array<std::array<bool, 2>, 3>;

void declare_open(ol::Simulation& sim, const Planes& planes, const ol::FaceCondition& c = open_face()) {
    const char* names[3][2] = {{"x-", "x+"}, {"y-", "y+"}, {"z-", "z+"}};
    for (int a = 0; a < 3; ++a)
        for (int s = 0; s < 2; ++s)
            if (planes[static_cast<std::size_t>(a)][static_cast<std::size_t>(s)]) sim.boundary(names[a][s], c);
}

struct Counts {
    std::size_t face = 0, edge = 0, corner = 0, open = 0;
};

Counts check_planes(const Cells& c, const Planes& planes, const char* what) {
    INFO(what);
    Counts n;
    std::size_t wrong_bit = 0, not_fluid = 0;
    for (std::uint32_t k = 0; k < c.shape[2]; ++k)
        for (std::uint32_t j = 0; j < c.shape[1]; ++j)
            for (std::uint32_t i = 0; i < c.shape[0]; ++i) {
                const int role = roles(c, i, j, k, planes);
                if (c.open(i, j, k) != (role > 0)) ++wrong_bit;
                if (c.open(i, j, k) && !c.fluid(i, j, k)) ++not_fluid;
                if (role == 1) ++n.face;
                if (role == 2) ++n.edge;
                if (role == 3) ++n.corner;
                if (c.open(i, j, k)) ++n.open;
            }
    CHECK_MESSAGE(wrong_bit == 0, wrong_bit << " cells whose open bit differs from the plane test");
    CHECK_MESSAGE(not_fluid == 0, not_fluid << " open cells that are not of kind fluid");
    return n;
}

}

TEST_CASE("face resolution: roles and the open bit on the face planes, kind fluid, plain flow stays u8 (twin-jet-like box, all six faces open, 2D)") {
    {
        const Planes planes = {{{true, true}, {true, true}, {false, false}}};
        ol::Simulation sim(options({12, 10, 6}));
        declare_open(sim, planes);
        sim.finalize();
        const Cells c = read_cells(sim);
        REQUIRE(c.has_open);
        CHECK(c.elem == "u8");
        const Counts n = check_planes(c, planes, "x+-, y+- open");
        CHECK(n.face == 2u * 6u * (10u - 2u) + 2u * 6u * (12u - 2u));
        CHECK(n.edge == 4u * 6u);
        CHECK(n.corner == 0u);
        CHECK(n.open == n.face + n.edge);
    }
    {
        const Planes planes = {{{true, true}, {true, true}, {true, true}}};
        ol::Simulation sim(options({8, 8, 8}));
        declare_open(sim, planes);
        sim.finalize();
        const Cells c = read_cells(sim);
        REQUIRE(c.has_open);
        const Counts n = check_planes(c, planes, "six faces open");
        CHECK(n.face == 6u * 6u * 6u);
        CHECK(n.edge == 12u * 6u);
        CHECK(n.corner == 8u);
    }
    {
        const Planes planes = {{{true, true}, {true, true}, {false, false}}};
        ol::Simulation sim(options({16, 12, 1}, "D2Q9"));
        declare_open(sim, planes);
        sim.finalize();
        const Cells c = read_cells(sim);
        REQUIRE(c.has_open);
        const Counts n = check_planes(c, planes, "D2Q9, four faces open");
        CHECK(n.face == 2u * (12u - 2u) + 2u * (16u - 2u));
        CHECK(n.edge == 4u);
        CHECK(n.corner == 0u);
    }
    for (const bool open_first : {true, false}) {
        ol::Simulation sim(options({12, 10, 6}));
        if (open_first) {
            sim.boundary("x-", open_face());
            sim.boundary("x+", open_face());
        }
        sim.boundary("y-", cond("Wall"));
        sim.boundary("y+", cond("Wall"));
        if (!open_first) {
            sim.boundary("x-", open_face());
            sim.boundary("x+", open_face());
        }
        sim.finalize();
        const Cells c = read_cells(sim);
        std::size_t open = 0, bad = 0;
        for (std::uint32_t k = 0; k < 6; ++k)
            for (std::uint32_t j = 0; j < 10; ++j)
                for (std::uint32_t i = 0; i < 12; ++i) {
                    const bool wall_plane = j == 0 || j == 9;
                    const bool x_plane = i == 0 || i == 11;
                    if (wall_plane && !c.wall(i, j, k)) ++bad;
                    if (c.open(i, j, k)) {
                        ++open;
                        if (!(x_plane && !wall_plane && c.fluid(i, j, k))) ++bad;
                    } else if (x_plane && !wall_plane) {
                        ++bad;
                    }
                }
        CHECK_MESSAGE(bad == 0, bad << " cells differ from the expected resolution (open_first = " << open_first << ")");
        CHECK(open == 2u * 6u * (10u - 2u));
    }
}

TEST_CASE("minimum sizes: 3 cells normal to an open face and a non-periodic span of 2 cells are refused naming its requirement code, 4 cells and a span of 3 are accepted") {
    const auto run = [](std::array<std::uint32_t, 3> shape, bool y_walls) {
        return build(options(shape), [&](ol::Simulation& sim) {
            sim.boundary("x-", cond("Wall"));
            sim.boundary("x+", open_face());
            if (y_walls) {
                sim.boundary("y-", cond("Wall"));
                sim.boundary("y+", cond("Wall"));
            }
        });
    };
    check_refused(run({3, 10, 6}, false), "OPEN-3", "3 cells normal to the open face x+");
    check_accepted(run({4, 10, 6}, false), "4 cells normal to the open face x+");
    check_refused(run({12, 4, 6}, true), "OPEN-3", "span of 2 cells (ny = 4 between walls)");
    check_accepted(run({12, 5, 6}, true), "span of 3 cells (ny = 5 between walls)");
    const Outcome r = run({3, 10, 6}, false);
    if (r.thrown) CHECK_MESSAGE(contains(r.message, "x+"), "the message names no face: " << r.message);
}

TEST_CASE("K1 above 1 is a configuration error (declaration or finalisation)") {
    check_refused(build(options({16, 12, 6}), [](ol::Simulation& sim) {
                      sim.boundary("x-", open_face(10.0, 1.0));
                      sim.boundary("x+", open_face());
                  }),
                  "OPEN-5", "sigma 10, length 1: K1 = 5.8");
    check_refused(build(options({16, 12, 6}), [](ol::Simulation& sim) {
                      sim.boundary("x-", open_face(0.25, std::nullopt, 0.0, 1.0, 0.5));
                      sim.boundary("x+", open_face(0.25, 0.1));
                  }),
                  "OPEN-5", "length 0.1: K1 > 1");
}

namespace {

void four_open(ol::Simulation& sim) {
    for (const char* f : {"x-", "x+", "y-", "y+"}) sim.boundary(f, open_face());
}

}

TEST_CASE("configuration refusals (configuration level): every combination of the list is refused naming its requirement code, the positive controls are accepted") {
    const std::array<std::uint32_t, 3> shape{16, 12, 6};
    check_accepted(build(options(shape), four_open), "x+-, y+- open with z periodic");
    check_accepted(build(options(shape),
                         [](ol::Simulation& sim) {
                             sim.boundary("x+", open_face());
                             sim.boundary("y-", cond("Wall"));
                             sim.boundary("y+", cond("Wall"));
                             sim.boundary("x-", cond("EquilibriumBoundary", {0.02, 0, 0}, 1.0));
                         }),
                   "x+ open with y+- walls and an x- equilibrium face");
    check_accepted(build(options(shape, "D3Q27"), four_open), "D3Q27");
    check_accepted(build(options(shape, "D3Q15"), four_open), "D3Q15");
    {
        ol::Options o = options(shape);
        o.collision.kind = "TRT";
        check_accepted(build(o, four_open), "TRT");
    }
    {
        ol::Options o = options(shape);
        o.storage = "f16s";
        check_accepted(build(o, four_open), "f16s");
        o.storage = "f16c";
        check_accepted(build(o, four_open), "f16c");
    }

    {
        ol::Options o = options(shape);
        o.collision.kind = "MRT";
        check_refused(build(o, four_open), "OPEN-12", "MRT");
    }
    check_refused(build(options(shape), [](ol::Simulation& sim) { four_open(sim); sim.add_body_force({1e-5, 0, 0}); }), "OPEN-12", "uniform body force");
    {
        ol::Options o = options(shape);
        o.free_surface = ol::FreeSurface{};
        check_refused(build(o, [](ol::Simulation& sim) {
                          four_open(sim);
                          ol::ShapeSpec s;
                          s.type = "Sphere";
                          s.args = {{"center", {8.0, 6.0, 3.0}}, {"radius", {2.0}}};
                          sim.fill(s);
                      }),
                      "OPEN-12", "free surface");
    }
    {
        ol::Options o = options(shape);
        ol::Thermal t;
        t.alpha = 0.05;
        o.thermal = t;
        check_refused(build(o, four_open), "OPEN-12", "thermal");
    }
    {
        ol::Options o = options(shape);
        o.particles.push_back(ol::Particles{});
        check_refused(build(o, four_open), "OPEN-12", "particles");
    }
    check_refused(build(options(shape),
                        [](ol::Simulation& sim) {
                            four_open(sim);
                            ol::ShapeSpec s;
                            s.type = "Sphere";
                            s.args = {{"center", {8.0, 6.0, 3.0}}, {"radius", {2.0}}};
                            ol::Motion m;
                            m.times = {0.0, 100.0};
                            m.position = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
                            sim.geometry_add_moving(s, m);
                        }),
                  "OPEN-12", "a moving body");
    {
        ol::Options o = options(shape);
        o.blocks = {2, 1, 1};
        check_refused(build(o, four_open), "OPEN-12", "two blocks");
    }

    const struct {
        const char* kind;
        std::array<double, 3> v;
    } meeting[] = {{"MovingWall", {0.01, 0, 0}}, {"VelocityInlet", {0.01, 0, 0}}, {"EquilibriumBoundary", {0.01, 0, 0}}, {"PressureOutlet", {0, 0, 0}}};
    for (const auto& m : meeting)
        check_refused(build(options(shape),
                            [&](ol::Simulation& sim) {
                                sim.boundary("x-", open_face());
                                sim.boundary("x+", open_face());
                                sim.boundary("y-", cond(m.kind, m.v));
                            }),
                      "OPEN-12", std::string("open faces meeting a ") + m.kind + " face");
    check_refused(build(options(shape), [](ol::Simulation& sim) { sim.boundary("x+", open_face()); }), "OPEN-12", "x+ open, x- periodic (not declared)");
    check_refused(build(options(shape),
                        [](ol::Simulation& sim) {
                            sim.boundary("x+", open_face());
                            sim.boundary("x-", cond("Periodic"));
                        }),
                  "OPEN-12", "x+ open, x- declared periodic");
    for (const char* kind : {"MovingWall", "VelocityInlet", "PressureOutlet"})
        check_refused(build(options(shape),
                            [&](ol::Simulation& sim) {
                                sim.boundary("x+", open_face());
                                sim.boundary("x-", cond(kind, {0.01, 0, 0}));
                            }),
                      "OPEN-12", std::string("x+ open, x- ") + kind);
}

TEST_CASE("static force field: the module force.static with boundary.open is refused naming its requirement code (model level, no front end declares it)") {
    using namespace turbolbm_m17b;
    const md::ModuleRegistry reg = registry_with();
    md::ModelConfig cfg = config(kD3Q19, "streaming.inplace", md::WallMode::one_step, {"boundary.open", "force.static"});
    cfg.modules.erase(std::find(cfg.modules.begin(), cfg.modules.end(), "force.uniform"));
    std::string message;
    try {
        const md::ProgramSource ps = md::assemble(reg, cfg);
        (void)ps;
    } catch (const std::exception& e) {
        message = e.what();
    }
    CHECK_MESSAGE(!message.empty(), "accepted");
    CHECK_MESSAGE(message.find("OPEN-12") != std::string::npos, "the message does not name OPEN-12: " << message);
}

namespace {

std::string sig4(double v) {
    char a[64];
    std::snprintf(a, sizeof a, "%.3e", v);
    return a;
}
bool has_k_value(const std::string& line, const char* label, double v) {
    char a[64], b[64];
    std::snprintf(a, sizeof a, "%.3e", v);
    std::snprintf(b, sizeof b, "%.4g", v);
    std::string a2 = a;
    const std::size_t e = a2.find('e');
    std::string mant = a2.substr(0, e), ex = a2.substr(e + 1);
    const char sign = ex[0];
    std::string digits = ex.substr(1);
    while (digits.size() > 2 && digits[0] == '0') digits.erase(0, 1);
    std::string one = digits;
    while (one.size() > 1 && one[0] == '0') one.erase(0, 1);
    const std::vector<std::string> forms = {a, b, mant + "e" + sign + digits, mant + "e" + sign + one};
    const std::size_t at = line.find(label);
    if (at == std::string::npos) return false;
    const std::string tail = line.substr(at);
    for (const std::string& f : forms)
        if (tail.find(f) != std::string::npos) return true;
    return false;
}

}

TEST_CASE("describe lines (face part): one line per open face with its parameters, K1 and Kt, the edge line, the cell counts, the statement on samples") {
    ol::Simulation sim(options({20, 16, 4}));
    for (const char* f : {"x-", "x+", "y-", "y+"}) sim.boundary(f, open_face(0.4, 80.0, 0.0, 1.0));
    const std::string d = sim.describe();
    const double k1 = 0.4 * std::sqrt(1.0 / 3.0) / 80.0;
    INFO(d);
    std::vector<std::string> lines;
    {
        std::string cur;
        for (const char ch : d) {
            if (ch == '\n') {
                lines.push_back(cur);
                cur.clear();
            } else {
                cur += ch;
            }
        }
        if (!cur.empty()) lines.push_back(cur);
    }
    for (const char* f : {"x-", "x+", "y-", "y+"}) {
        std::size_t found = 0;
        for (const std::string& l : lines) {
            if (l.find(std::string("face ") + f) == std::string::npos || l.find("K1") == std::string::npos) continue;
            ++found;
            INFO("line: " << l);
            CHECK(contains(l, "CharacteristicBoundary"));
            CHECK(contains(l, "sigma"));
            CHECK(contains(l, "0.4"));
            CHECK(contains(l, "length"));
            CHECK(contains(l, "80"));
            CHECK(contains(l, "mach"));
            CHECK(contains(l, "density"));
            CHECK_MESSAGE(has_k_value(l, "K1", k1), "K1 = " << sig4(k1) << " (four significant digits) not found after 'K1'");
            CHECK(contains(l, "Kt"));
            CHECK_MESSAGE(has_k_value(l, "Kt", k1), "Kt = " << sig4(k1) << " (the default: equal to K1) not found after 'Kt'");
        }
        CHECK_MESSAGE(found == 1u, found << " describe lines for face " << f << " with K1");
    }
    {
        bool edge = false;
        for (const std::string& l : lines)
            if (contains(l, "boundary.open") && contains(l, "x-/y-") && contains(l, "x-/y+") && contains(l, "x+/y-") && contains(l, "x+/y+") && contains(l, "sum the target increments of their faces") &&
                contains(l, "rebuilt like face cells") && contains(l, "OPEN-9"))
                edge = true;
        CHECK_MESSAGE(edge, "no boundary.open line names the four edges x-/y-, x-/y+, x+/y-, x+/y+ and the edge rule (sum of the face increments, rebuilt like face cells, OPEN-9)");
    }
    {
        bool counts = false;
        for (const std::string& l : lines)
            if (contains(l, "boundary.open") && contains(l, "256 face") && contains(l, "16 edge") && contains(l, "0 corner")) counts = true;
        CHECK_MESSAGE(counts, "no boundary.open line with '256 face', '16 edge', '0 corner'");
    }
    {
        bool one_ahead = false;
        for (const std::string& l : lines)
            if (contains(l, "boundary.open") && contains(l, "one step ahead")) one_ahead = true;
        CHECK_MESSAGE(one_ahead, "no boundary.open line says that samples show the open cells one step ahead");
    }
}

namespace {

void put(ol::FieldArray& a, std::uint32_t comp, std::uint32_t i, std::uint32_t j, std::uint32_t k, float value) {
    const std::size_t idx = i + static_cast<std::size_t>(a.shape[0]) * (j + static_cast<std::size_t>(a.shape[1]) * (k + static_cast<std::size_t>(a.shape[2]) * comp));
    REQUIRE((idx + 1) * sizeof(float) <= a.bytes.size());
    std::memcpy(&a.bytes[idx * sizeof(float)], &value, sizeof value);
}

}

TEST_CASE("edit refusal names the pass: an edit of rho or u at an open cell between steps is refused naming its requirement code and open_target, the same edit at an input cell and a read at the open cell are accepted") {
    ol::Simulation sim(options({16, 12, 4}));
    for (const char* f : {"x-", "x+", "y-", "y+"}) sim.boundary(f, open_face());
    {
        ol::ShapeSpec shape;
        shape.type = "Box";
        shape.args = {{"lo", {7.5, 4.5, 0.5}}, {"hi", {8.5, 5.5, 1.5}}};
        sim.geometry_add(shape, "moving_wall", std::array<double, 3>{0.0, 0.0, 0.0});
    }
    sim.finalize();
    sim.run(2);
    const std::uint32_t oi = 15, oj = 5, ok = 1;
    const std::uint32_t fi = 8, fj = 5;
    for (const char* name : {"rho", "u"}) {
        INFO("field " << name);
        const ol::FieldArray base = sim.field_host(name);
        ol::FieldArray e = base;
        put(e, 0, oi, oj, ok, 1.01f);
        const Outcome r = attempt([&] { sim.field_upload(name, base, e); });
        CHECK_MESSAGE(r.thrown, "an edit of " << name << " at an open cell was accepted");
        if (r.thrown) {
            CHECK_MESSAGE(contains(r.message, "OPEN-4"), "the message does not name OPEN-4: " << r.message);
            CHECK_MESSAGE(contains(r.message, "open_target"), "the message does not name the pass open_target: " << r.message);
        }
        ol::FieldArray g = base;
        put(g, 0, fi, fj, ok, 1.01f);
        const Outcome a = attempt([&] { sim.field_upload(name, base, g); });
        CHECK_MESSAGE(!a.thrown, "an edit of " << name << " at an input cell (moving wall) was refused: " << a.message);
    }
}
