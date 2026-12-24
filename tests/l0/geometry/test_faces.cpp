#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "sim/geometry/faces.hpp"

using namespace turbolbm::sim::geo;

namespace {

constexpr std::uint8_t kFluid = 0, kWall = 1, kMoving = 2, kEquil = 3, kPressure = 4;
constexpr float kRhoSentinel = 7.0f, kUSentinel = -9.0f;

Grid make_grid(std::uint32_t nx, std::uint32_t ny, std::uint32_t nz, std::uint32_t dim) {
    Grid g;
    g.shape = {nx, ny, nz};
    g.dim = dim;
    const std::size_t n = static_cast<std::size_t>(nx) * ny * nz;
    g.kind.assign(n, kFluid);
    g.user.resize(n);
    for (std::size_t c = 0; c < n; ++c) g.user[c] = static_cast<std::uint8_t>(c % 4);
    g.rho.assign(n, kRhoSentinel);
    g.u.assign(n * dim, kUSentinel);
    return g;
}

std::size_t at(const Grid& g, std::uint32_t i, std::uint32_t j, std::uint32_t k) {
    return i + static_cast<std::size_t>(g.shape[0]) * (j + static_cast<std::size_t>(g.shape[1]) * k);
}

FaceSpec spec(Face f, Condition c, std::uint32_t order, std::array<double, 3> v = {0, 0, 0}, double rho = 1.0) {
    FaceSpec s;
    s.face = f;
    s.cond = c;
    s.velocity = v;
    s.density = rho;
    s.order = order;
    return s;
}

std::uint8_t code_of(Condition c) {
    switch (c) {
        case Condition::wall: return kWall;
        case Condition::moving_wall: return kMoving;
        case Condition::equilibrium: return kEquil;
        case Condition::pressure: return kPressure;
        default: return kFluid;
    }
}
const char* name_of(std::uint8_t kind) {
    static const char* const names[] = {"fluid", "wall", "moving_wall", "equilibrium", "pressure"};
    return names[kind];
}
const char* face_name(int f) {
    static const char* const names[] = {"x-", "x+", "y-", "y+", "z-", "z+"};
    return names[f];
}

std::optional<FaceSpec> resolve(const std::array<std::uint32_t, 3>& shape, std::uint32_t i, std::uint32_t j, std::uint32_t k, const std::vector<FaceSpec>& specs) {
    std::array<std::optional<FaceSpec>, 6> last;
    std::array<std::size_t, 6> pos{};
    for (std::size_t q = 0; q < specs.size(); ++q) {
        const int f = static_cast<int>(specs[q].face);
        if (!last[f] || specs[q].order >= last[f]->order) {
            last[f] = specs[q];
            pos[f] = q;
        }
    }
    const std::array<std::uint32_t, 3> idx = {i, j, k};
    std::optional<FaceSpec> best;
    int best_rank = 0;
    std::size_t best_pos = 0;
    std::vector<std::array<double, 3>> moving;
    bool tangential = true;
    for (int f = 0; f < 6; ++f) {
        if (!last[f] || last[f]->cond == Condition::periodic) continue;
        const int axis = f / 2;
        const bool on = (f % 2 == 0) ? idx[axis] == 0 : idx[axis] == shape[axis] - 1;
        if (!on) continue;
        if (last[f]->cond == Condition::moving_wall) {
            moving.push_back(last[f]->velocity);
            tangential = tangential && last[f]->velocity[axis] == 0.0;
        }
        const int rank = last[f]->cond == Condition::wall ? 3 : last[f]->cond == Condition::moving_wall ? 2 : 1;
        const bool wins = !best || rank > best_rank || (rank == best_rank && (last[f]->order > best->order || (last[f]->order == best->order && pos[f] > best_pos)));
        if (wins) {
            best = last[f];
            best_rank = rank;
            best_pos = pos[f];
        }
    }
    if (best && best->cond == Condition::moving_wall && tangential && std::any_of(moving.begin(), moving.end(), [&](const auto& v) { return v != moving.front(); })) best->velocity = {0, 0, 0};
    return best;
}

std::size_t verify(const Grid& g, const std::vector<FaceSpec>& specs, std::string& first) {
    std::size_t wrong = 0;
    const std::size_t n = g.kind.size();
    for (std::uint32_t k = 0; k < g.shape[2]; ++k)
        for (std::uint32_t j = 0; j < g.shape[1]; ++j)
            for (std::uint32_t i = 0; i < g.shape[0]; ++i) {
                const std::size_t c = at(g, i, j, k);
                const std::optional<FaceSpec> w = resolve(g.shape, i, j, k, specs);
                const std::uint8_t kind = w ? code_of(w->cond) : kFluid;
                float rho = kRhoSentinel;
                std::array<float, 3> u = {kUSentinel, kUSentinel, kUSentinel};
                if (w && (kind == kMoving || kind == kEquil)) for (int a = 0; a < 3; ++a) u[a] = static_cast<float>(w->velocity[a]);
                if (w && (kind == kEquil || kind == kPressure)) rho = static_cast<float>(w->density);
                bool ok = g.kind[c] == kind && g.rho[c] == rho && g.user[c] == static_cast<std::uint8_t>(c % 4);
                for (std::uint32_t a = 0; a < g.dim; ++a) ok = ok && g.u[a * n + c] == u[a];
                if (!ok) {
                    if (wrong == 0) {
                        std::ostringstream o;
                        o << "cell (" << i << "," << j << "," << k << ") kind " << int(g.kind[c]) << " expected " << int(kind) << " rho " << g.rho[c] << " expected " << rho;
                        first = o.str();
                    }
                    ++wrong;
                }
            }
    return wrong;
}

void expect_invalid_io8(const std::function<void()>& f) {
    bool thrown = false;
    try {
        f();
    } catch (const turbolbm::Error& e) {
        thrown = true;
        CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
        CHECK(std::string(e.what()).rfind("IO-8", 0) == 0);
    }
    CHECK(thrown);
}

std::string edge_line(int a, int b, const std::array<std::uint32_t, 3>& shape, const std::vector<FaceSpec>& specs) {
    const int c = 3 - a / 2 - b / 2;
    std::string kinds;
    std::vector<std::uint8_t> seen;
    for (std::uint32_t t = 0; t < shape[c]; ++t) {
        std::array<std::uint32_t, 3> p = {0, 0, 0};
        p[a / 2] = (a % 2) ? shape[a / 2] - 1 : 0;
        p[b / 2] = (b % 2) ? shape[b / 2] - 1 : 0;
        p[c] = t;
        const std::optional<FaceSpec> w = resolve(shape, p[0], p[1], p[2], specs);
        const std::uint8_t kind = w ? code_of(w->cond) : kFluid;
        if (std::find(seen.begin(), seen.end(), kind) != seen.end()) continue;
        seen.push_back(kind);
        kinds += std::string(kinds.empty() ? "" : ", ") + name_of(kind);
    }
    return std::string("edge ") + face_name(a) + "/" + face_name(b) + ": " + kinds;
}

std::vector<std::string> lines_of(const std::string& text) {
    std::vector<std::string> out;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (!line.empty()) out.push_back(line);
    }
    return out;
}

}

TEST_CASE("faces: parse_face maps the six names and refuses everything else with a message") {
    CHECK(parse_face("x-") == Face::xm);
    CHECK(parse_face("x+") == Face::xp);
    CHECK(parse_face("y-") == Face::ym);
    CHECK(parse_face("y+") == Face::yp);
    CHECK(parse_face("z-") == Face::zm);
    CHECK(parse_face("z+") == Face::zp);
    for (const char* bad : {"", "x", "X-", "w-", "x--", "-x", "xp", "x +", "z"}) {
        INFO("text '" << bad << "'");
        expect_invalid_io8([&] { parse_face(bad); });
    }
}

TEST_CASE("faces: lid-driven cavity 6x6x1, the lid row is moving wall at i = 1..4 and wall in both corners") {
    Grid g = make_grid(6, 6, 1, 2);
    const std::vector<FaceSpec> specs = {spec(Face::xm, Condition::wall, 0), spec(Face::xp, Condition::wall, 1), spec(Face::ym, Condition::wall, 2),
                                         spec(Face::yp, Condition::moving_wall, 3, {0.1, 0, 0})};
    apply_faces(g, specs);
    const std::size_t n = g.kind.size();
    std::size_t fluid = 0, walls = 0, lid = 0;
    for (std::uint32_t j = 0; j < 6; ++j)
        for (std::uint32_t i = 0; i < 6; ++i) {
            const std::uint8_t expect = (i == 0 || i == 5 || j == 0) ? kWall : (j == 5 ? kMoving : kFluid);
            const std::size_t c = at(g, i, j, 0);
            INFO("cell (" << i << "," << j << ")");
            CHECK(int(g.kind[c]) == int(expect));
            fluid += g.kind[c] == kFluid;
            walls += g.kind[c] == kWall;
            lid += g.kind[c] == kMoving;
            CHECK(g.rho[c] == kRhoSentinel);
            if (expect == kMoving) {
                CHECK(g.u[0 * n + c] == 0.1f);
                CHECK(g.u[1 * n + c] == 0.0f);
            } else {
                CHECK(g.u[0 * n + c] == kUSentinel);
                CHECK(g.u[1 * n + c] == kUSentinel);
            }
            CHECK(g.user[c] == c % 4);
        }
    CHECK(fluid == 16);
    CHECK(lid == 4);
    CHECK(walls == 16);
    std::string first;
    CHECK(verify(g, specs, first) == 0);
}

TEST_CASE("faces: channel 8x5x1, inlet x- (moving wall), outlet x+ (pressure 1.02), walls y-: corners are wall") {
    const std::vector<FaceSpec> specs = {spec(Face::xm, Condition::moving_wall, 0, {0.05, 0, 0}), spec(Face::xp, Condition::pressure, 1, {0, 0, 0}, 1.02),
                                         spec(Face::ym, Condition::wall, 2), spec(Face::yp, Condition::wall, 3)};
    Grid g = make_grid(8, 5, 1, 2);
    apply_faces(g, specs);
    const std::size_t n = g.kind.size();
    for (std::uint32_t j = 0; j < 5; ++j)
        for (std::uint32_t i = 0; i < 8; ++i) {
            const std::uint8_t expect = (j == 0 || j == 4) ? kWall : (i == 0 ? kMoving : (i == 7 ? kPressure : kFluid));
            const std::size_t c = at(g, i, j, 0);
            INFO("cell (" << i << "," << j << ")");
            CHECK(int(g.kind[c]) == int(expect));
            CHECK(g.rho[c] == (expect == kPressure ? 1.02f : kRhoSentinel));
            CHECK(g.u[0 * n + c] == (expect == kMoving ? 0.05f : kUSentinel));
            CHECK(g.u[1 * n + c] == (expect == kMoving ? 0.0f : kUSentinel));
        }
    std::vector<int> perm = {0, 1, 2, 3};
    do {
        std::vector<FaceSpec> p;
        for (int a = 0; a < 4; ++a) {
            FaceSpec s = specs[perm[a]];
            s.order = static_cast<std::uint32_t>(a);
            p.push_back(s);
        }
        Grid h = make_grid(8, 5, 1, 2);
        apply_faces(h, p);
        CHECK(h.kind == g.kind);
        CHECK(h.rho == g.rho);
        CHECK(h.u == g.u);
    } while (std::next_permutation(perm.begin(), perm.end()));
}

TEST_CASE("faces: between two pressure faces the later declaration wins at the corner; a face declared twice acts once, the later declaration winning") {
    SUBCASE("x- (1.01) then y- (1.03): the corner (0,0) takes y-") {
        Grid g = make_grid(6, 6, 1, 2);
        apply_faces(g, std::vector<FaceSpec>{spec(Face::xm, Condition::pressure, 0, {0, 0, 0}, 1.01), spec(Face::ym, Condition::pressure, 1, {0, 0, 0}, 1.03)});
        CHECK(int(g.kind[at(g, 0, 0, 0)]) == int(kPressure));
        CHECK(g.rho[at(g, 0, 0, 0)] == 1.03f);
        for (std::uint32_t j = 1; j < 6; ++j) {
            CHECK(int(g.kind[at(g, 0, j, 0)]) == int(kPressure));
            CHECK(g.rho[at(g, 0, j, 0)] == 1.01f);
        }
        for (std::uint32_t i = 1; i < 6; ++i) {
            CHECK(int(g.kind[at(g, i, 0, 0)]) == int(kPressure));
            CHECK(g.rho[at(g, i, 0, 0)] == 1.03f);
        }
        CHECK(int(g.kind[at(g, 1, 1, 0)]) == int(kFluid));
        CHECK(int(g.kind[at(g, 5, 5, 0)]) == int(kFluid));
        CHECK(g.rho[at(g, 5, 5, 0)] == kRhoSentinel);
    }
    SUBCASE("y- (1.03) then x- (1.01): the corner takes x-") {
        Grid g = make_grid(6, 6, 1, 2);
        apply_faces(g, std::vector<FaceSpec>{spec(Face::ym, Condition::pressure, 0, {0, 0, 0}, 1.03), spec(Face::xm, Condition::pressure, 1, {0, 0, 0}, 1.01)});
        CHECK(g.rho[at(g, 0, 0, 0)] == 1.01f);
        CHECK(g.rho[at(g, 3, 0, 0)] == 1.03f);
        CHECK(g.rho[at(g, 0, 3, 0)] == 1.01f);
    }
    SUBCASE("x- declared wall, then moving wall: the later declaration replaces the first on the whole face") {
        Grid g = make_grid(6, 6, 1, 2);
        g.kind[at(g, 0, 2, 0)] = kPressure;
        apply_faces(g, std::vector<FaceSpec>{spec(Face::xm, Condition::wall, 0), spec(Face::xm, Condition::moving_wall, 1, {0.3, 0, 0})});
        const std::size_t n = g.kind.size();
        for (std::uint32_t j = 0; j < 6; ++j) {
            CHECK(int(g.kind[at(g, 0, j, 0)]) == int(kMoving));
            CHECK(g.u[at(g, 0, j, 0)] == 0.3f);
            CHECK(g.u[n + at(g, 0, j, 0)] == 0.0f);
        }
        CHECK(int(g.kind[at(g, 1, 2, 0)]) == int(kFluid));
    }
    SUBCASE("x- declared wall, then periodic: no layer") {
        Grid g = make_grid(6, 6, 1, 2);
        const Grid before = g;
        apply_faces(g, std::vector<FaceSpec>{spec(Face::xm, Condition::wall, 0), spec(Face::xm, Condition::periodic, 1)});
        CHECK(g.kind == before.kind);
        CHECK(g.rho == before.rho);
        CHECK(g.u == before.u);
    }
    SUBCASE("two moving walls with a normal velocity: the later declaration wins at the edge, the wall of the third face beats both") {
        Grid g = make_grid(5, 5, 1, 2);
        apply_faces(g, std::vector<FaceSpec>{spec(Face::xm, Condition::moving_wall, 0, {0.1, 0, 0}), spec(Face::ym, Condition::moving_wall, 1, {0, 0.2, 0})});
        const std::size_t n = g.kind.size();
        const std::size_t corner = at(g, 0, 0, 0);
        CHECK(int(g.kind[corner]) == int(kMoving));
        CHECK(g.u[corner] == 0.0f);
        CHECK(g.u[n + corner] == 0.2f);
        CHECK(g.u[at(g, 0, 2, 0)] == 0.1f);
        CHECK(g.u[n + at(g, 3, 0, 0)] == 0.2f);
        Grid h = make_grid(5, 5, 1, 2);
        apply_faces(h, std::vector<FaceSpec>{spec(Face::xm, Condition::moving_wall, 0, {0.1, 0, 0}), spec(Face::ym, Condition::moving_wall, 1, {0, 0.2, 0}),
                                              spec(Face::xp, Condition::wall, 2)});
        CHECK(int(h.kind[at(h, 4, 0, 0)]) == int(kWall));
        CHECK(h.u[at(h, 4, 0, 0)] == kUSentinel);
    }
}

TEST_CASE("faces: where moving walls meet in 3D the edges and the corner are at rest if they move along themselves with different velocities") {
    const std::array<double, 3> a = {0, 0, 0.1}, b = {0.05, 0.02, 0};
    Grid g = make_grid(5, 5, 5, 3);
    const std::vector<FaceSpec> specs = {spec(Face::xp, Condition::moving_wall, 0, a), spec(Face::yp, Condition::moving_wall, 1, a), spec(Face::zp, Condition::moving_wall, 2, b),
                                         spec(Face::zm, Condition::pressure, 3, {0, 0, 0}, 1.1)};
    apply_faces(g, specs);
    std::string first;
    CHECK(verify(g, specs, first) == 0);
    INFO(first);
    const std::size_t n = g.kind.size();
    const auto u = [&](std::uint32_t i, std::uint32_t j, std::uint32_t k) { return std::array<float, 3>{g.u[at(g, i, j, k)], g.u[n + at(g, i, j, k)], g.u[2 * n + at(g, i, j, k)]}; };
    const std::array<float, 3> rest = {0, 0, 0}, ua = {0, 0, 0.1f};
    for (std::uint32_t t = 0; t < 4; ++t) {
        CHECK(u(4, 4, t) == ua);
        CHECK(u(4, t, 4) == rest);
        CHECK(u(t, 4, 4) == rest);
    }
    CHECK(u(4, 4, 4) == rest);
    CHECK(int(g.kind[at(g, 4, 4, 4)]) == int(kMoving));
    CHECK(int(g.kind[at(g, 4, 4, 0)]) == int(kMoving));
}

TEST_CASE("faces: two walls that move along themselves meet at rest up to a velocity inlet, whose edges and corner take the later declaration") {
    const std::array<double, 3> in = {0.05, 0, 0}, lid = {0.1, 0, 0}, side = {0, 0.1, 0};
    for (const bool inlet_last : {false, true}) {
        INFO("inlet declared last " << inlet_last);
        Grid g = make_grid(5, 5, 5, 3);
        const std::vector<FaceSpec> specs = {spec(Face::xm, Condition::moving_wall, inlet_last ? 2 : 0, in), spec(Face::yp, Condition::moving_wall, 1, lid),
                                             spec(Face::zp, Condition::moving_wall, inlet_last ? 0 : 2, side)};
        apply_faces(g, specs);
        std::string first;
        CHECK(verify(g, specs, first) == 0);
        INFO(first);
        const std::size_t n = g.kind.size();
        const auto u = [&](std::uint32_t i, std::uint32_t j, std::uint32_t k) { return std::array<float, 3>{g.u[at(g, i, j, k)], g.u[n + at(g, i, j, k)], g.u[2 * n + at(g, i, j, k)]}; };
        const std::array<float, 3> rest = {0, 0, 0}, uin = {0.05f, 0, 0}, ulid = {0.1f, 0, 0}, uside = {0, 0.1f, 0};
        for (std::uint32_t i = 1; i < 5; ++i) CHECK(u(i, 4, 4) == rest);
        CHECK(u(0, 4, 4) == (inlet_last ? uin : uside));
        CHECK(u(0, 4, 2) == (inlet_last ? uin : ulid));
        CHECK(u(0, 2, 4) == (inlet_last ? uin : uside));
    }
}

TEST_CASE("faces: a 5x5x5 box with six different conditions, every cell against the precedence rule, values and untouched cells") {
    const std::vector<FaceSpec> specs = {
        spec(Face::xm, Condition::moving_wall, 0, {0.1, 0, 0}),
        spec(Face::ym, Condition::moving_wall, 1, {0, 0.2, 0}),
        spec(Face::xp, Condition::pressure, 2, {0, 0, 0}, 1.1),
        spec(Face::yp, Condition::equilibrium, 3, {0.03, 0.04, 0.05}, 1.2),
        spec(Face::zm, Condition::equilibrium, 4, {0.01, 0.02, 0.03}, 1.3),
        spec(Face::zp, Condition::wall, 5),
    };
    Grid g = make_grid(5, 5, 5, 3);
    apply_faces(g, specs);
    std::string first;
    CHECK(verify(g, specs, first) == 0);
    INFO(first);
    const std::size_t n = g.kind.size();
    CHECK(int(g.kind[at(g, 0, 0, 0)]) == int(kMoving));
    CHECK(g.u[0 * n + at(g, 0, 0, 0)] == 0.0f);
    CHECK(g.u[1 * n + at(g, 0, 0, 0)] == 0.2f);
    CHECK(int(g.kind[at(g, 4, 4, 4)]) == int(kWall));
    CHECK(int(g.kind[at(g, 4, 2, 2)]) == int(kPressure));
    CHECK(g.rho[at(g, 4, 2, 2)] == 1.1f);
    CHECK(int(g.kind[at(g, 4, 4, 2)]) == int(kEquil));
    CHECK(g.rho[at(g, 4, 4, 2)] == 1.2f);
    CHECK(g.u[2 * n + at(g, 4, 4, 2)] == 0.05f);
    CHECK(int(g.kind[at(g, 2, 2, 0)]) == int(kEquil));
    CHECK(g.u[0 * n + at(g, 2, 2, 0)] == 0.01f);
    CHECK(int(g.kind[at(g, 2, 2, 2)]) == int(kFluid));
    std::size_t non_fluid = 0;
    for (std::uint8_t k : g.kind) non_fluid += k != kFluid;
    CHECK(non_fluid == 125 - 27);
}

TEST_CASE("faces: in 2D the faces z- and z+ must be periodic, anything else is an InvalidArgument error") {
    for (Condition c : {Condition::wall, Condition::moving_wall, Condition::equilibrium, Condition::pressure})
        for (Face f : {Face::zm, Face::zp}) {
            Grid g = make_grid(6, 6, 1, 2);
            const std::vector<FaceSpec> specs = {spec(f, c, 0, {0.1, 0, 0}, 1.0)};
            expect_invalid_io8([&] { apply_faces(g, specs); });
        }
    Grid ok = make_grid(6, 6, 1, 2);
    CHECK_NOTHROW(apply_faces(ok, std::vector<FaceSpec>{spec(Face::zm, Condition::periodic, 0), spec(Face::zp, Condition::periodic, 1), spec(Face::xm, Condition::wall, 2)}));
    CHECK(int(ok.kind[at(ok, 0, 3, 0)]) == int(kWall));
    Grid g3 = make_grid(4, 4, 4, 3);
    CHECK_NOTHROW(apply_faces(g3, std::vector<FaceSpec>{spec(Face::zm, Condition::wall, 0)}));
    CHECK(int(g3.kind[at(g3, 1, 1, 0)]) == int(kWall));
    CHECK(int(g3.kind[at(g3, 1, 1, 1)]) == int(kFluid));
}

TEST_CASE("faces: describe_faces names every edge and corner of a 4x4x4 box with all six faces non-periodic (12 edges, 8 corners)") {
    SUBCASE("all walls: every line ends in wall, the 12 edge lines have the exact form") {
        std::vector<FaceSpec> specs;
        for (int f = 0; f < 6; ++f) specs.push_back(spec(static_cast<Face>(f), Condition::wall, static_cast<std::uint32_t>(f)));
        Grid g = make_grid(4, 4, 4, 3);
        apply_faces(g, specs);
        const std::vector<std::string> lines = lines_of(describe_faces(specs, {4, 4, 4}, 3));
        CHECK(lines.size() == 20);
        std::set<std::string> edges, expected;
        std::size_t corners = 0;
        for (const std::string& l : lines) {
            if (l.rfind("edge ", 0) == 0) edges.insert(l);
            if (l.rfind("corner", 0) == 0) ++corners;
        }
        for (int a = 0; a < 6; ++a)
            for (int b = a + 1; b < 6; ++b)
                if (a / 2 != b / 2) expected.insert(std::string("edge ") + face_name(a) + "/" + face_name(b) + ": wall");
        CHECK(expected.size() == 12);
        CHECK(edges == expected);
        CHECK(corners == 8);
        for (const std::string& l : lines) CHECK(l.size() >= 5);
        for (const std::string& l : lines) CHECK(l.substr(l.size() - 6) == ": wall");
        for (int sx = 0; sx < 2; ++sx)
            for (int sy = 0; sy < 2; ++sy)
                for (int sz = 0; sz < 2; ++sz) {
                    std::size_t hits = 0;
                    for (const std::string& l : lines)
                        if (l.rfind("corner", 0) == 0 && l.find(face_name(sx)) != std::string::npos && l.find(face_name(2 + sy)) != std::string::npos &&
                            l.find(face_name(4 + sz)) != std::string::npos)
                            ++hits;
                    CHECK(hits == 1);
                }
    }
    SUBCASE("six different conditions: every edge and corner line names the winner of the precedence rule") {
        const std::vector<FaceSpec> specs = {
            spec(Face::xm, Condition::moving_wall, 0, {0.1, 0, 0}), spec(Face::ym, Condition::moving_wall, 1, {0, 0.2, 0}), spec(Face::xp, Condition::pressure, 2, {0, 0, 0}, 1.1),
            spec(Face::yp, Condition::equilibrium, 3, {0.03, 0.04, 0.05}, 1.2), spec(Face::zm, Condition::equilibrium, 4, {0.01, 0.02, 0.03}, 1.3), spec(Face::zp, Condition::wall, 5)};
        Grid g = make_grid(4, 4, 4, 3);
        apply_faces(g, specs);
        const std::vector<std::string> lines = lines_of(describe_faces(specs, {4, 4, 4}, 3));
        CHECK(lines.size() == 20);
        std::set<std::string> have(lines.begin(), lines.end()), expected;
        std::size_t corner_ok = 0;
        for (int a = 0; a < 6; ++a)
            for (int b = a + 1; b < 6; ++b) {
                if (a / 2 == b / 2) continue;
                expected.insert(edge_line(a, b, g.shape, specs));
            }
        std::set<std::string> edge_have;
        for (const std::string& l : have) if (l.rfind("edge ", 0) == 0) edge_have.insert(l);
        CHECK(edge_have == expected);
        for (int sx = 0; sx < 2; ++sx)
            for (int sy = 0; sy < 2; ++sy)
                for (int sz = 0; sz < 2; ++sz) {
                    const std::optional<FaceSpec> w = resolve(g.shape, sx ? 3 : 0, sy ? 3 : 0, sz ? 3 : 0, specs);
                    REQUIRE(w.has_value());
                    const std::string tail = std::string(": ") + name_of(code_of(w->cond));
                    for (const std::string& l : lines)
                        if (l.rfind("corner", 0) == 0 && l.find(face_name(sx)) != std::string::npos && l.find(face_name(2 + sy)) != std::string::npos &&
                            l.find(face_name(4 + sz)) != std::string::npos && l.size() >= tail.size() && l.substr(l.size() - tail.size()) == tail)
                            ++corner_ok;
                }
        CHECK(corner_ok == 8);
    }
    SUBCASE("a box without any boundary layer lists nothing (negative control)") {
        CHECK(lines_of(describe_faces(std::vector<FaceSpec>{}, {4, 4, 4}, 3)).empty());
    }
}

TEST_CASE("faces: at an edge or corner two faces of equal rank and equal order are decided by the later position in the vector (all orders 0)") {
    SUBCASE("x- pressure 1.01, y- pressure 1.03: rho 1.03 at (0,0)") {
        Grid g = make_grid(4, 4, 1, 2);
        apply_faces(g, std::vector<FaceSpec>{spec(Face::xm, Condition::pressure, 0, {0, 0, 0}, 1.01), spec(Face::ym, Condition::pressure, 0, {0, 0, 0}, 1.03)});
        CHECK(g.rho[at(g, 0, 0, 0)] == 1.03f);
        CHECK(g.rho[at(g, 0, 2, 0)] == 1.01f);
        CHECK(g.rho[at(g, 2, 0, 0)] == 1.03f);
    }
    SUBCASE("the same two faces declared in the other order: the corner takes x-") {
        Grid g = make_grid(4, 4, 1, 2);
        apply_faces(g, std::vector<FaceSpec>{spec(Face::ym, Condition::pressure, 0, {0, 0, 0}, 1.03), spec(Face::xm, Condition::pressure, 0, {0, 0, 0}, 1.01)});
        CHECK(g.rho[at(g, 0, 0, 0)] == 1.01f);
    }
    SUBCASE("x- moving wall u 0.1, y- moving wall u 0.2: u 0.2 at the corner") {
        Grid g = make_grid(4, 4, 1, 2);
        apply_faces(g, std::vector<FaceSpec>{spec(Face::xm, Condition::moving_wall, 0, {0.1, 0, 0}), spec(Face::ym, Condition::moving_wall, 0, {0.2, 0, 0})});
        CHECK(int(g.kind[at(g, 0, 0, 0)]) == int(kMoving));
        CHECK(g.u[at(g, 0, 0, 0)] == 0.2f);
        CHECK(g.u[at(g, 0, 2, 0)] == 0.1f);
    }
    SUBCASE("x- equilibrium, y- pressure: the corner is pressure") {
        Grid g = make_grid(4, 4, 1, 2);
        apply_faces(g, std::vector<FaceSpec>{spec(Face::xm, Condition::equilibrium, 0, {0.05, 0, 0}, 1.2), spec(Face::ym, Condition::pressure, 0, {0, 0, 0}, 1.03)});
        CHECK(int(g.kind[at(g, 0, 0, 0)]) == int(kPressure));
        CHECK(g.rho[at(g, 0, 0, 0)] == 1.03f);
        CHECK(int(g.kind[at(g, 0, 2, 0)]) == int(kEquil));
    }
    SUBCASE("a face declared twice with equal orders: the later position replaces the earlier") {
        Grid g = make_grid(4, 4, 1, 2);
        apply_faces(g, std::vector<FaceSpec>{spec(Face::xm, Condition::wall, 0), spec(Face::xm, Condition::pressure, 0, {0, 0, 0}, 1.05)});
        CHECK(int(g.kind[at(g, 0, 2, 0)]) == int(kPressure));
    }
}

TEST_CASE("faces: apply_faces with dim 2 and Nz != 1 is an InvalidArgument error \"a 2D grid has Nz = 1\"") {
    for (const std::vector<FaceSpec>& specs : {std::vector<FaceSpec>{}, std::vector<FaceSpec>{spec(Face::xm, Condition::wall, 0)}}) {
        Grid g = make_grid(4, 4, 2, 2);
        bool thrown = false;
        try {
            apply_faces(g, specs);
        } catch (const turbolbm::Error& e) {
            thrown = true;
            CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
            CHECK(std::string(e.what()).rfind("IO-8: a 2D grid has Nz = 1", 0) == 0);
        }
        CHECK(thrown);
    }
    Grid ok = make_grid(4, 4, 1, 2);
    CHECK_NOTHROW(apply_faces(ok, std::vector<FaceSpec>{spec(Face::xm, Condition::wall, 0)}));
}

TEST_CASE("faces: describe_faces lists every distinct kind along an edge in the order of first occurrence from the low end, from the declarations alone") {
    const std::vector<FaceSpec> specs = {spec(Face::xm, Condition::pressure, 0, {0, 0, 0}, 1.01), spec(Face::ym, Condition::pressure, 1, {0, 0, 0}, 1.03), spec(Face::zm, Condition::wall, 2)};
    const std::vector<std::string> lines = lines_of(describe_faces(specs, {4, 4, 2}, 3));
    std::size_t hits = 0;
    for (const std::string& l : lines)
        if (l.rfind("edge x-/y-:", 0) == 0) {
            ++hits;
            CHECK(l == "edge x-/y-: wall, pressure");
        }
    CHECK(hits == 1);
    bool xz = false;
    for (const std::string& l : lines)
        if (l.rfind("edge x-/z-:", 0) == 0) {
            xz = true;
            CHECK(l == "edge x-/z-: wall");
        }
    CHECK(xz);
    CHECK(describe_faces(specs, {4, 4, 2}, 3) == describe_faces(specs, {4, 4, 2}, 3));
    std::vector<FaceSpec> six = specs;
    six.push_back(spec(Face::zp, Condition::wall, 3));
    for (const std::string& l : lines_of(describe_faces(six, {4, 4, 3}, 3)))
        if (l.rfind("edge x-/y-:", 0) == 0) CHECK(l == "edge x-/y-: wall, pressure");
}
