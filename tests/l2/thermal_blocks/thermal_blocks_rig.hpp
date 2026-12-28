#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <doctest/doctest.h>

#include "../../l1/blocks/blocks_rig.hpp"
#include "modules_core/m08_output.hpp"
#include "thermal_bc_rig.hpp"

namespace turbolbm_m44 {

namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
namespace be = turbolbm::backend;
namespace dm = turbolbm::domain;
namespace m24 = turbolbm_m24;
using turbolbm_m41::Setup;
using turbolbm_m42::World;
using Cuts = std::array<std::vector<std::uint32_t>, 3>;

template <class E>
bool set_fault_g_limited(E& out) {
    if constexpr (requires { E::g_limited_faces; }) {
        out = E::g_limited_faces;
        return true;
    } else {
        (void)out;
        return false;
    }
}
inline sm::ExchangeFault fault_g_limited() {
    sm::ExchangeFault f = sm::ExchangeFault::none;
    REQUIRE_MESSAGE(set_fault_g_limited(f), "ExchangeFault::g_limited_faces is missing (interface N1 of tests/l2/thermal_blocks/thermal_blocks_rig.hpp, needed for the negative control)");
    return f;
}
template <class G>
std::uint64_t field_exchanges(const G& g, std::string_view field) {
    if constexpr (requires { g.field_exchanges(field); }) {
        return g.field_exchanges(field);
    } else {
        (void)g;
        (void)field;
        FAIL("BlockGroup::field_exchanges(field) is missing (interface N2 of tests/l2/thermal_blocks/thermal_blocks_rig.hpp)");
        return 0;
    }
}

struct Extras {
    bool moving = false, equilibrium = false, pressure = false, outlet = false, health = false;
};

inline md::ModelConfig config_of(const Setup& s, const Extras& x) {
    md::ModelConfig cfg = turbolbm_m41::config_of(s);
    const auto at = std::find(cfg.modules.begin(), cfg.modules.end(), "output.fields");
    std::vector<std::string> add;
    if (x.pressure) add.push_back("boundary.pressure");
    if (x.equilibrium) add.push_back("boundary.equilibrium");
    if (x.moving) add.push_back("boundary.moving_wall");
    if (x.outlet) add.push_back("thermal.outlet");
    if (x.health) add.push_back("observe.health");
    cfg.modules.insert(at, add.begin(), add.end());
    return cfg;
}

struct Geometry {
    std::string name;
    World w;
    Extras x;
};

namespace detail {
inline double draw(std::mt19937& g) { return 2.0 * m24::unif(g) - 1.0; }
}

inline Geometry t1a_geometry(std::uint32_t seed = 41) {
    Setup s;
    s.d3 = true;
    s.box = {4, 34, 4};
    s.omega = 1.0 / 0.8;
    s.tau_T = 1.0;
    s.T0 = s.T_ref = 1.0;
    World w(s, 1.0f);
    std::mt19937 g(seed);
    const double Th = 1.5, Tc = 0.5, H = 32.0;
    for (std::uint32_t z = 0; z < 4; ++z)
        for (std::uint32_t y = 0; y < 34; ++y)
            for (std::uint32_t x = 0; x < 4; ++x) {
                const std::size_t n = turbolbm_m41::index_of(s, x, y, z);
                const double r_obstacle = m24::unif(g);
                const double r[7] = {detail::draw(g), detail::draw(g), detail::draw(g), detail::draw(g), detail::draw(g), 0.0, 0.0};
                if (y == 0 || y == 33) {
                    w.kind[n] = "wall";
                    w.tkind[n] = "fixed";
                    w.T[n] = static_cast<float>(y == 0 ? Th : Tc);
                    continue;
                }
                if (r_obstacle < 0.06) {
                    w.kind[n] = "wall";
                    w.tkind[n] = "adiabatic";
                    w.T[n] = 1.0f;
                    continue;
                }
                const double Tex = Th + (Tc - Th) * (y - 0.5) / H;
                w.rho[n] = static_cast<float>(1.0 + 0.01 * r[0]);
                w.set_u(n, {0.02 * r[1], 0.02 * r[2], 0.02 * r[3]});
                w.T[n] = static_cast<float>(Tex + 0.1 * std::sin(3.14159265358979323846 * (y - 0.5) / H) + 0.05 * r[4]);
            }
    return Geometry{"T1 (a) 4 x 34 x 4", std::move(w), Extras{}};
}

inline Geometry t4_geometry(std::uint32_t L = 64, bool isolated = false, std::uint32_t seed = 44) {
    Setup s;
    s.d3 = true;
    s.box = {L + 2, 4, 4};
    s.omega = 1.0 / 0.8;
    s.tau_T = 1.0;
    s.T0 = s.T_ref = 1.0;
    const double U = 0.05, T_in = 2.0;
    World w(s, 1.0f);
    std::mt19937 g(seed);
    for (std::uint32_t z = 0; z < 4; ++z)
        for (std::uint32_t y = 0; y < 4; ++y)
            for (std::uint32_t x = 0; x < L + 2; ++x) {
                const std::size_t n = turbolbm_m41::index_of(s, x, y, z);
                const double r[5] = {detail::draw(g), detail::draw(g), detail::draw(g), detail::draw(g), detail::draw(g)};
                w.set_u(n, {U, 0.0, 0.0});
                if (x == 0) {
                    w.kind[n] = "equilibrium";
                    w.T[n] = static_cast<float>(T_in);
                } else if (x == L + 1) {
                    w.kind[n] = "pressure";
                } else {
                    w.rho[n] = static_cast<float>(1.0 + 0.005 * r[0]);
                    w.set_u(n, {U + 0.01 * r[1], 0.01 * r[2], 0.01 * r[3]});
                    w.T[n] = static_cast<float>(1.0 + 0.3 * r[4]);
                }
            }
    if (isolated) {
        const std::size_t n = turbolbm_m41::index_of(s, L / 2 + 1, 2, 2);
        w.kind[n] = "pressure";
        w.rho[n] = 1.0f;
        w.set_u(n, {0.0, 0.0, 0.0});
        w.T[n] = 1.0f;
    }
    Extras x;
    x.equilibrium = x.pressure = x.outlet = true;
    return Geometry{"T4 L = " + std::to_string(L) + (isolated ? " with an isolated pressure cell" : ""), std::move(w), x};
}

inline Geometry t5b_geometry(std::uint32_t seed = 45) {
    Setup s;
    s.d3 = false;
    s.box = {96, 48, 1};
    s.omega = 1.0 / 0.8;
    s.tau_T = 0.8;
    s.T0 = s.T_ref = 1.0;
    const double U = 0.05;
    World w(s, 1.3f);
    std::mt19937 g(seed);
    for (std::uint32_t y = 0; y < 48; ++y)
        for (std::uint32_t x = 0; x < 96; ++x) {
            const std::size_t n = turbolbm_m41::index_of(s, x, y, 0);
            const double r_obstacle = m24::unif(g);
            const double r[4] = {detail::draw(g), detail::draw(g), detail::draw(g), detail::draw(g)};
            if (x < 16 && y >= 16 && y < 32) {
                w.kind[n] = "moving_wall";
                w.tkind[n] = "adiabatic";
                w.set_u(n, {U, 0.0, 0.0});
                w.T[n] = 1.3f;
                continue;
            }
            if (r_obstacle < 0.04) {
                w.kind[n] = "wall";
                w.tkind[n] = "adiabatic";
                w.T[n] = 1.3f;
                continue;
            }
            w.rho[n] = static_cast<float>(1.0 + 0.005 * r[0]);
            w.set_u(n, {U + 0.005 * r[1], 0.005 * r[2], 0.0});
            w.T[n] = static_cast<float>(1.3 + 0.1 * r[3]);
        }
    Extras x;
    x.moving = true;
    return Geometry{"T5 (b) D2Q9 + D2Q5 96 x 48", std::move(w), x};
}

inline std::vector<std::byte> celltype_words(const md::CelltypeLayout& layout, const World& w) {
    const md::BitGroup* kind = layout.find("kind");
    const md::BitGroup* tk = layout.find("thermal_kind");
    REQUIRE(kind != nullptr);
    REQUIRE(tk != nullptr);
    const std::size_t width = md::elem_bytes(layout.elem());
    std::vector<std::byte> out(w.cells() * width);
    for (std::size_t n = 0; n < w.cells(); ++n) {
        const std::uint32_t word = kind->code(w.kind[n]) | tk->code(w.tkind[n]);
        std::memcpy(&out[n * width], &word, width);
    }
    return out;
}

inline dm::PartitionSpec partition_of(const World& w, const Cuts& cuts) {
    dm::PartitionSpec p;
    p.global = w.s.box;
    p.cuts = cuts;
    p.periodic = {true, true, true};
    p.halo = 1;
    p.devices = 1;
    return p;
}

inline std::string cuts_label(const Cuts& c) {
    std::string s;
    const char* axis = "xyz";
    for (std::size_t a = 0; a < 3; ++a) {
        if (c[a].empty()) continue;
        s += std::string(s.empty() ? "" : " ") + axis[a] + "{";
        for (std::size_t i = 0; i < c[a].size(); ++i) s += (i ? "," : "") + std::to_string(c[a][i]);
        s += "}";
    }
    return s.empty() ? "1 block" : s;
}

struct CutLinks {
    std::size_t wall_like = 0, equilibrium = 0, pressure = 0, equilibrium_fluid = 0, pressure_fluid = 0;
};
inline CutLinks cut_links(const World& w, const dm::Partition& part, const turbolbm::Lattice& lat) {
    CutLinks r;
    const auto& b = w.s.box;
    for (std::uint32_t z = 0; z < b[2]; ++z)
        for (std::uint32_t y = 0; y < b[1]; ++y)
            for (std::uint32_t x = 0; x < b[0]; ++x) {
                const std::size_t n = turbolbm_m41::index_of(w.s, x, y, z);
                const std::uint32_t me = part.owner({x, y, z});
                for (int k = 1; k < lat.q; k += 2) {
                    std::int64_t p[3];
                    for (std::size_t a = 0; a < 3; ++a) {
                        const std::int64_t e = static_cast<std::int64_t>(b[a]);
                        p[a] = ((static_cast<std::int64_t>(a == 0 ? x : (a == 1 ? y : z)) + lat.c[static_cast<std::size_t>(k)][a]) % e + e) % e;
                    }
                    const std::size_t m = turbolbm_m41::index_of(w.s, static_cast<std::uint32_t>(p[0]), static_cast<std::uint32_t>(p[1]), static_cast<std::uint32_t>(p[2]));
                    const std::uint32_t other = part.owner({static_cast<std::uint32_t>(p[0]), static_cast<std::uint32_t>(p[1]), static_cast<std::uint32_t>(p[2])});
                    if (other == me) continue;
                    if (w.kind[n] != "fluid" || w.kind[m] != "fluid") ++r.wall_like;
                    if (w.kind[n] == "equilibrium" || w.kind[m] == "equilibrium") ++r.equilibrium;
                    if (w.kind[n] == "pressure" || w.kind[m] == "pressure") ++r.pressure;
                    if ((w.kind[n] == "equilibrium" && w.kind[m] == "fluid") || (w.kind[m] == "equilibrium" && w.kind[n] == "fluid")) ++r.equilibrium_fluid;
                    if ((w.kind[n] == "pressure" && w.kind[m] == "fluid") || (w.kind[m] == "pressure" && w.kind[n] == "fluid")) ++r.pressure_fluid;
                }
            }
    return r;
}

inline std::vector<std::size_t> outlet_cells(const World& w, const turbolbm::Lattice& lat) {
    std::vector<std::size_t> list;
    for (std::size_t n = 0; n < w.cells(); ++n) {
        if (w.kind[n] != "fluid") continue;
        for (int k = 0; k < lat.q; ++k) {
            const auto& c = lat.c[static_cast<std::size_t>(k)];
            if (c[0] == 0 && c[1] == 0 && c[2] == 0) continue;
            if (w.kind[turbolbm_m41::shifted(w.s, n, c, +1)] == "pressure") {
                list.push_back(n);
                break;
            }
        }
    }
    return list;
}

inline std::array<std::uint32_t, 3> coords_of(const World& w, std::size_t n) {
    const auto& b = w.s.box;
    return {static_cast<std::uint32_t>(n % b[0]), static_cast<std::uint32_t>((n / b[0]) % b[1]), static_cast<std::uint32_t>(n / (static_cast<std::size_t>(b[0]) * b[1]))};
}

inline std::vector<std::size_t> owned_entries(const World& w, const dm::Partition& part, std::uint32_t block, const std::vector<std::size_t>& list) {
    std::vector<std::size_t> out;
    for (const std::size_t n : list)
        if (part.owner(coords_of(w, n)) == block) out.push_back(n);
    return out;
}

inline std::size_t entries_with_halo_pressure(const World& w, const dm::Partition& part, const std::vector<std::size_t>& list, const turbolbm::Lattice& lat) {
    std::size_t count = 0;
    for (const std::size_t n : list) {
        const std::uint32_t me = part.owner(coords_of(w, n));
        for (int k = 1; k < lat.q; ++k) {
            const std::size_t m = turbolbm_m41::shifted(w.s, n, lat.c[static_cast<std::size_t>(k)], +1);
            if (w.kind[m] == "pressure" && part.owner(coords_of(w, m)) != me) {
                ++count;
                break;
            }
        }
    }
    return count;
}

struct Ref {
    sm::BuiltModel built;
    sm::Driver drv;
    Ref(be::Device& dev, const md::ModelConfig& cfg, sm::DriverOptions options = {})
        : built(sm::build_model(dev, turbolbm_m41::modules(), cfg)), drv(dev, built, turbolbm_m12b::computed_schedule(turbolbm_m41::modules(), built), options) {}
};

struct Diffs {
    std::size_t in_f = 0, in_g = 0, out_f = 0, out_g = 0, raw_f = 0, raw_g = 0;
    std::size_t total() const { return in_f + in_g + out_f + out_g + raw_f + raw_g; }
    std::size_t thermal() const { return in_g + out_g + raw_g; }
};

inline Diffs views_diff(Ref& ref, sm::BlockGroup& group) {
    Diffs d;
    d.in_f = m24::count_diff(ref.drv.incoming("f"), group.incoming("f"));
    d.in_g = m24::count_diff(ref.drv.incoming("g"), group.incoming("g"));
    d.out_f = m24::count_diff(ref.drv.outgoing("f"), group.outgoing("f"));
    d.out_g = m24::count_diff(ref.drv.outgoing("g"), group.outgoing("g"));
    const sm::RawState st = ref.drv.raw_state();
    std::vector<std::byte> ef, eg;
    for (const auto& f : st.fields) {
        if (f.first == "f") ef = f.second;
        if (f.first == "g") eg = f.second;
    }
    REQUIRE_FALSE(ef.empty());
    REQUIRE_FALSE(eg.empty());
    d.raw_f = m24::count_diff(ef, group.raw_owned("f"));
    d.raw_g = m24::count_diff(eg, group.raw_owned("g"));
    return d;
}

inline std::size_t outlet_payload_diff(const Geometry& geo, sm::Driver& ref, sm::BlockGroup& group) {
    const turbolbm::Lattice& lg = turbolbm::lattice(geo.w.s.d3 ? "d3q7" : "d2q5");
    const std::vector<std::size_t> list = outlet_cells(geo.w, lg);
    const std::vector<float> expected = turbolbm_m09b::floats_of(ref.read_field("thermal_outlet_T"));
    REQUIRE(expected.size() == list.size());
    std::size_t bad = 0;
    for (std::uint32_t b = 0; b < group.size(); ++b) {
        const std::vector<std::size_t> mine = owned_entries(geo.w, group.partition(), b, list);
        const std::vector<float> got = turbolbm_m09b::floats_of(group.driver(b).read_field("thermal_outlet_T"));
        if (got.size() != mine.size()) {
            bad += std::max(got.size(), mine.size());
            continue;
        }
        for (std::size_t j = 0; j < mine.size(); ++j) {
            const std::size_t at = static_cast<std::size_t>(std::lower_bound(list.begin(), list.end(), mine[j]) - list.begin());
            if (turbolbm_m09b::bits_of(got[j]) != turbolbm_m09b::bits_of(expected[at])) ++bad;
        }
    }
    return bad;
}

class Pair {
public:
    Geometry geo;
    Cuts cuts;
    md::ModelConfig cfg;
    std::unique_ptr<Ref> ref;
    std::unique_ptr<sm::BlockGroup> group;
    std::uint64_t t = 0;

    Pair(const Geometry& g, const Cuts& c, sm::ExchangeFault fault = sm::ExchangeFault::none) : geo(g), cuts(c), cfg(config_of(g.w.s, g.x)) {
        ref = std::make_unique<Ref>(be::test_device(), cfg);
        sm::BlockGroupConfig bc;
        bc.model = cfg;
        bc.partition = partition_of(geo.w, cuts);
        bc.fault = fault;
        be::Device* dev = &be::test_device();
        group = std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(&dev, 1), turbolbm_m41::modules(), bc);
    }

    void start() {
        const World& w = geo.w;
        const std::vector<std::byte> ct = celltype_words(ref->built.registry.celltypes, w);
        const std::vector<std::byte> rho = turbolbm_m09b::bytes_of(w.rho), u = turbolbm_m09b::bytes_of(w.u), T = turbolbm_m09b::bytes_of(w.T);
        const auto both = [&](const char* name, const std::vector<std::byte>& bytes) {
            ref->drv.write_field(name, bytes);
            group->write_field(name, bytes);
        };
        both("celltype", ct);
        both("rho", rho);
        both("u", u);
        both("T", T);
        CHECK(group->read_field("celltype") == ct);
        CHECK(group->read_field("rho") == rho);
        CHECK(group->read_field("u") == u);
        CHECK(group->read_field("T") == T);
        ref->drv.setup();
        group->setup();
        t = 0;
        std::size_t fluid = 0, other = 0;
        for (const std::string& k : w.kind) (k == "fluid" ? fluid : other) += 1;
        REQUIRE(fluid > 0);
        REQUIRE(other > 0);
        if (group->size() > 1) {
            REQUIRE(cut_links(w, group->partition(), turbolbm::lattice(w.s.d3 ? "d3q19" : "d2q9")).wall_like > 0);
            REQUIRE(cut_links(w, group->partition(), turbolbm::lattice(w.s.d3 ? "d3q7" : "d2q5")).wall_like > 0);
        }
    }
    void advance(std::uint64_t n) {
        if (n == 0) return;
        ref->drv.run(n, "lean");
        group->run(n, "lean");
        t += n;
        REQUIRE(ref->drv.step() == t);
        REQUIRE(group->step() == t);
    }
    void advance_to(std::uint64_t target) {
        REQUIRE(target >= t);
        advance(target - t);
    }
    void writing_step() {
        ref->drv.run(1, "writing");
        group->run(1, "writing");
        ++t;
        REQUIRE(ref->drv.step() == t);
        REQUIRE(group->step() == t);
    }
    Diffs diff() { return views_diff(*ref, *group); }
    std::size_t field_diff() {
        return m24::count_diff(ref->drv.read_field("rho"), group->read_field("rho")) + m24::count_diff(ref->drv.read_field("u"), group->read_field("u")) +
               m24::count_diff(ref->drv.read_field("T"), group->read_field("T"));
    }
    std::size_t outlet_diff() { return geo.x.outlet ? outlet_payload_diff(geo, ref->drv, *group) : 0; }
};

inline void check_equal(Pair& p, const std::vector<std::uint64_t>& times, bool writing = true) {
    const auto compare = [&](const char* what, bool fields) {
        const Diffs d = p.diff();
        INFO(p.geo.name << ", " << cuts_label(p.cuts) << ", " << what << ", t = " << p.t);
        CHECK(d.in_f == 0);
        CHECK(d.in_g == 0);
        CHECK(d.out_f == 0);
        CHECK(d.out_g == 0);
        CHECK(d.raw_f == 0);
        CHECK(d.raw_g == 0);
        if (fields) {
            CHECK(p.field_diff() == 0);
            CHECK(p.outlet_diff() == 0);
        }
    };
    compare("views at setup", false);
    for (const std::uint64_t t : times) {
        p.advance_to(t);
        compare("views", false);
    }
    if (writing) {
        p.writing_step();
        compare("views, fields and outlet payload after a writing step", true);
    }
}

inline std::size_t total_diff(const Geometry& g, const Cuts& cuts, const std::vector<std::uint64_t>& times, sm::ExchangeFault fault, bool thermal_only = false) {
    Pair p(g, cuts, fault);
    p.start();
    std::size_t total = 0;
    for (const std::uint64_t t : times) {
        p.advance_to(t);
        const Diffs d = p.diff();
        total += thermal_only ? d.thermal() : d.total();
    }
    return total;
}

inline std::filesystem::path fresh_dir(const std::string& name) {
    const std::filesystem::path dir = turbolbm_m08::output_dir("m4_4/" + name);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);
    return dir;
}

}
