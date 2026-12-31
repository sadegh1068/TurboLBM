#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <cctype>
#include <cstdint>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "model/lattice/lattice.hpp"
#include "sim/refine/coupler_text.hpp"
#include "sim/refine/tile_lists.hpp"

namespace rf = turbolbm::sim::refine;

namespace {

// The compiler of a fixed patch may also fuse a product of one statement into the sum of another one, if the product has no other use. The table of the coupler is made statement by statement, so
// the pairs of this kind that a finished text has are listed here, each with the reason why its form is right. A new pair needs a look at the code that the compiler makes of it.
struct AcrossStatements {
    std::string_view product, sum, why;
};
constexpr AcrossStatements kAcross[] = {
    {"B = 3.0f * FMA((float)CZ[k], uz, FMA((float)CX[k], ux, (float)CY[k] * uy));", "return FMA(W[k] * rho, FMA(0.5f, FMA(B, B, C), B), W[k] * (rho - 1.0f));", "B has more uses"},
    {"C = -3.0f * uu;", "return FMA(W[k] * rho, FMA(0.5f, FMA(B, B, C), B), W[k] * (rho - 1.0f));", "every direction uses C, and B * B is the product that is fused"},
    {"gk = g_avg[k] * inv_w;", "const float g_out = FMA(s_g, k == 0 ? gk - geq : FMA(g_avg[k], inv_w, -geq), geq);", "k > 0 is fused in the table; the product of k = 0 is also the start of sum_g"},
    {"sum_g = g_avg[0] * inv_w;", "++k) sum_g = FMA(g_avg[k], inv_w, sum_g);", "the other operand is the product that is fused"},
    {"sum_g = g_avg[0] * inv_w;", "const float Tl = sum_g + T_REF;", "the last term of sum_g is a fused operation, no product"},
    {"buoy_T = g_avg[0] * inv_w;", "++k) buoy_T = FMA(g_avg[k], inv_w, buoy_T);", "as sum_g"},
    {"buoy_T = g_avg[0] * inv_w;", "buoy_T += T_REF;", "as sum_g"},
    {"buoy_T = g_avg[0] * inv_w;", "fc_x = FMA(-(buoy_beta * (buoy_T - buoy_T0)), buoy_gc_x, fc_x);", "buoy_T is the sum with T_REF there"},
    {"buoy_T = g_avg[0] * inv_w;", "ff_x = FMA(-(buoy_beta * (buoy_T - buoy_T0)), buoy_gf_x, ff_x);", "buoy_T is the sum with T_REF there"},
    {"buoy_T = g_avg[0] * inv_w;", "fc_y = FMA(-(buoy_beta * (buoy_T - buoy_T0)), buoy_gc_y, fc_y);", "buoy_T is the sum with T_REF there"},
    {"buoy_T = g_avg[0] * inv_w;", "ff_y = FMA(-(buoy_beta * (buoy_T - buoy_T0)), buoy_gf_y, ff_y);", "buoy_T is the sum with T_REF there"},
    {"buoy_T = g_avg[0] * inv_w;", "fc_z = FMA(-(buoy_beta * (buoy_T - buoy_T0)), buoy_gc_z, fc_z);", "buoy_T is the sum with T_REF there"},
    {"buoy_T = g_avg[0] * inv_w;", "ff_z = FMA(-(buoy_beta * (buoy_T - buoy_T0)), buoy_gf_z, ff_z);", "buoy_T is the sum with T_REF there"},
    {"tau_eff_c = 0.5f * (tau_c + sqrt(FMA(tau_c, tau_c, 25.4558449f * LES_CS2 * pi_mag * inv_rho)));", "tau_eff_f = FMA(0.5f, tau_eff_c - tau_c, tau_f);", "neq_scale uses tau_eff_c too"},
    {"tau_eff_f = 0.5f * (tau_f + sqrt(FMA(tau_f, tau_f, 25.4558449f * LES_CS2 * pi_mag * inv_rho)));", "tau_eff_c = FMA(2.0f, tau_eff_f - tau_f, tau_c);", "neq_scale uses tau_eff_f too"},
    {"tau_eff_c = 0.5f * (tau_c + sqrt(FMA(tau_c, tau_c, 25.4558449f * LES_CS2 * pi_mag * inv_rho)));", "const float odd_scale = (0.5f + trt_lambda / (tau_eff_f - 0.5f)) / (2.0f * (0.5f + trt_lambda / (tau_eff_c - 0.5f)));", "neq_scale uses tau_eff_c too"},
    {"tau_eff_f = 0.5f * (tau_f + sqrt(FMA(tau_f, tau_f, 25.4558449f * LES_CS2 * pi_mag * inv_rho)));", "const float odd_scale = (2.0f * (0.5f + trt_lambda / (tau_eff_c - 0.5f))) / (0.5f + trt_lambda / (tau_eff_f - 0.5f));", "neq_scale uses tau_eff_f too"},
};

std::size_t closing(std::string_view s, std::size_t open) {   // the bracket that closes the one at `open`
    int depth = 0;
    for (std::size_t i = open; i < s.size(); ++i) {
        if (s[i] == '(') ++depth;
        if (s[i] == ')' && --depth == 0) return i;
    }
    return s.size();
}
char before(std::string_view s, std::size_t at) {   // the last character before `at` that is no blank, 0 at the start
    while (at > 0 && std::isspace(static_cast<unsigned char>(s[at - 1])) != 0) --at;
    return at == 0 ? '\0' : s[at - 1];
}
char after(std::string_view s, std::size_t at) {
    while (at < s.size() && std::isspace(static_cast<unsigned char>(s[at])) != 0) ++at;
    return at == s.size() ? '\0' : s[at];
}
bool one_of(char c, std::string_view set) { return c != '\0' && set.find(c) != std::string_view::npos; }
bool word(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; }

// The last operation of an expression is a product.
bool is_product(std::string_view e) {
    int depth = 0;
    bool product = false;
    for (std::size_t i = 0; i < e.size(); ++i) {
        const char c = e[i];
        if (one_of(c, "([")) ++depth;
        if (one_of(c, ")]")) --depth;
        if (depth != 0) continue;
        if (one_of(c, "?<>=&|")) return false;
        const bool exponent = i > 1 && e[i - 1] == 'e' && (std::isdigit(static_cast<unsigned char>(e[i - 2])) != 0 || e[i - 2] == '.');
        const char left = before(e, i);
        if (one_of(c, "+-") && !exponent && left != '\0' && !one_of(left, "*/(,")) return false;
        if (c == '*') product = true;
    }
    return product;
}
// The value [b, e) of the text is a term of a sum, or the last argument of FMA().
bool in_sum(std::string_view s, std::size_t b, std::size_t e) {
    const char l = before(s, b), r = after(s, e);
    if (one_of(r, "*/[")) return false;
    if (one_of(l, "+-") || (one_of(r, "+-") && !one_of(l, "*/"))) return true;
    if (l != ',' || r != ')') return false;
    int depth = 0;
    for (std::size_t i = b; i-- > 0;) {
        if (s[i] == ')') ++depth;
        if (s[i] == '(' && --depth < 0) return s.substr(0, i).ends_with("FMA");
    }
    return false;
}
std::string one_line(std::string_view s) {
    std::string out;
    for (const char c : s) {
        if (std::isspace(static_cast<unsigned char>(c)) == 0) out += c;
        else if (!out.empty() && out.back() != ' ') out += ' ';
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}
// The statement around `at`, on one line.
std::string statement(std::string_view s, std::size_t at) {
    const std::size_t b = s.find_last_of(";{}", at == 0 ? 0 : at - 1);
    const std::size_t from = b == std::string_view::npos ? 0 : b + 1;
    return one_line(s.substr(from, s.find(';', at) + 1 - from));
}
// Every pair (product with a name, sum of another statement that takes it) of a kernel text. A helper that returns a product counts as a product.
std::set<std::pair<std::string, std::string>> across_statements(const std::string& text) {
    std::string s;   // without comments and lines of the preprocessor
    for (std::size_t b = 0; b < text.size();) {
        const std::size_t end = std::min(text.find('\n', b), text.size());
        std::string_view line = std::string_view(text).substr(b, end - b);
        line = line.substr(0, line.find("//"));
        if (after(line, 0) != '#') s.append(line);
        s += '\n';
        b = end + 1;
    }
    std::set<std::pair<std::string, std::string>> found;
    std::set<std::string> helpers, integers;
    for (std::size_t b = 0; b < s.size();) {   // the names that a statement declares as integers
        const std::size_t end = std::min(s.find_first_of(";{}", b), s.size());
        const std::string line = one_line(std::string_view(s).substr(b, end - b)) + ",";
        b = end + 1;
        std::size_t at = line.find_first_not_of(' ');
        if (line.compare(at, 6, "const ") == 0) at += 6;
        const std::size_t type = line.find(' ', at);
        if (type == std::string::npos || !std::set<std::string>{"uint", "int", "ulong", "long", "uchar", "ushort", "bool"}.contains(line.substr(at, type - at))) continue;
        int depth = 0;
        for (std::size_t i = type, from = type + 1; i < line.size(); ++i) {
            if (one_of(line[i], "([")) ++depth;
            if (one_of(line[i], ")]")) --depth;
            if (depth != 0 || line[i] != ',') continue;
            std::size_t to = from;
            while (to < line.size() && word(line[to])) ++to;
            integers.insert(line.substr(from, to - from));
            from = line.find_first_not_of(' ', i + 1);
            if (from == std::string::npos) break;
        }
    }
    for (std::size_t at = s.find("float "); at != std::string::npos; at = s.find("float ", at + 1)) {
        const std::size_t name = at + 6, open = s.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_", name);
        if (open == std::string::npos || open == name || s[open] != '(') continue;
        const std::size_t body = closing(s, open), end = s.find("\n}", body);
        if (after(s, body + 1) != '{') continue;
        for (std::size_t r = s.find("return ", body); r < end; r = s.find("return ", r + 1))
            if (is_product(std::string_view(s).substr(r + 7, s.find(';', r) - r - 7))) helpers.insert(s.substr(name, open - name));
    }
    const auto uses = [&](const std::string& name, char bracket, std::size_t from, std::size_t to, const std::string& product) {
        for (std::size_t u = s.find(name, from); u < to; u = s.find(name, u + 1)) {
            std::size_t e = u + name.size();
            if ((u > 0 && (word(s[u - 1]) || s[u - 1] == '.')) || word(s[e])) continue;
            if (bracket != '\0') {
                if (s[e] != bracket) continue;
                e = (bracket == '(' ? closing(s, e) : s.find(']', e)) + 1;
            }
            if (in_sum(s, u, e)) found.emplace(product, statement(s, u));
        }
    };
    for (const std::string& h : helpers) uses(h, '(', 0, s.size(), h + "()");
    for (std::size_t eq = s.find(" = "); eq != std::string::npos; eq = s.find(" = ", eq + 1)) {
        std::size_t e = eq;
        const bool element = s[e - 1] == ']';
        if (element) e = s.rfind('[', e);
        std::size_t b = e;
        while (b > 0 && word(s[b - 1])) --b;
        const std::size_t stop = s.find(';', eq);
        if (b == e || integers.contains(s.substr(b, e - b)) || stop == std::string::npos) continue;
        const std::string value = s.substr(eq + 3, stop - eq - 3);
        const std::size_t open = value.find('(');
        const bool call = open != std::string::npos && helpers.contains(value.substr(0, open)) && closing(value, open) + 1 == value.size();
        if (!call && !is_product(value)) continue;
        uses(s.substr(b, e - b), element ? '[' : '\0', stop, std::min(s.find("\n}\n", stop), s.size()), one_line(s.substr(b, stop + 1 - b)));
    }
    return found;
}

}

TEST_CASE("The coupler text of a tile level, every collision, subgrid model, storage and set") {
    struct Lat {
        const char *f, *g;
    };
    std::set<std::string_view> fused;   // the statements of the table that a text has
    std::set<std::pair<std::string, std::string>> across;
    bool shared[2] = {false, false};
    for (const Lat l : {Lat{"d2q9", "d2q5"}, Lat{"d3q19", "d3q7"}, Lat{"d3q27", "d3q7"}})
        for (const rf::LesMode les : {rf::LesMode::none, rf::LesMode::smagorinsky, rf::LesMode::wale})
            for (const turbolbm::model::Elem e : {turbolbm::model::Elem::f32, turbolbm::model::Elem::f16s, turbolbm::model::Elem::f16c})
                for (int kind = 0; kind < 4; ++kind)       // srt, trt, mrt, cumulant
                    for (int more = 0; more < 5; ++more) {   // the scalar set, moving walls, and the scalar set with buoyancy
                        CAPTURE(l.f);
                        CAPTURE(kind);
                        CAPTURE(more);
                        rf::CouplerSpec sp;
                        sp.lat = &turbolbm::lattice(l.f);
                        const bool flat = sp.lat->dim == 2;
                        sp.tiles = 8;
                        sp.shape_c = {32, 32, flat ? 1u : 32u};
                        sp.shape_f = {20, flat ? 80u : 20u, flat ? 1u : 80u};
                        sp.pad_lo = sp.pad_hi = {2, 2, flat ? 0u : 2u};
                        sp.les_mode = les;
                        sp.les_cs = 0.17;
                        sp.storage_c = sp.storage_f = sp.storage_g_c = sp.storage_g_f = e;
                        sp.trt = kind == 1;
                        if (kind == 2) sp.mrt_neq_c2f = sp.mrt_neq_f2c = std::vector<double>(static_cast<std::size_t>(sp.lat->q) * static_cast<std::size_t>(sp.lat->q), 0.5);
                        sp.cumulant = kind == 3;
                        sp.buoyancy = more == 4;
                        if ((more & 1) != 0 || sp.buoyancy) sp.lat_g = &turbolbm::lattice(l.g);
                        sp.moving_wall = (more & 2) != 0;
                        std::string s;
                        REQUIRE_NOTHROW(s = rf::generate_coupler_source(sp, 100));
                        CHECK(s.find('@') == std::string::npos);
                        CHECK(s.starts_with("#pragma OPENCL FP_CONTRACT OFF\n"));
                        CHECK((s.find("buoy") != std::string::npos) == sp.buoyancy);   // a passive scalar keeps its text
                        for (const rf::FusedStatement& t : rf::fused_statements()) {
                            if (s.find(t.from) != std::string::npos) FAIL_CHECK(t.from);
                            if (s.find(t.to) != std::string::npos) fused.insert(t.to);
                        }
                        across.merge(across_statements(s));
                        // the shared sums of the prolongation are there exactly where they fit into the 32 KiB of local memory that every device of the full profile has
                        const rf::StencilGroup group = rf::StencilGroup::of(sp.lat->dim);
                        const std::uint32_t children = flat ? 4 : 8, sums = static_cast<std::uint32_t>(sp.lat->q + (sp.lat_g != nullptr ? sp.lat_g->q : 0)) + (les == rf::LesMode::wale ? 1u : 0u);
                        const bool fits = 4 * sums * (group.cells + group.parents * children) + group.cells + 4 * group.parents <= 32768;
                        CHECK((s.find("child_sums(") != std::string::npos) == fits);
                        shared[fits] = true;
                        if (!flat) CHECK(s.find("parent_stencil[") == std::string::npos);   // the kernels of a tile level read group_cells (2D: but for lines that the preprocessor drops)
                        // every population address of the snapshot and of the restriction is one call per line (coupler of linked tiles)
                        for (const char* k : {"refine_snap_coarse(", "refine_f2c("}) {
                            const std::size_t b = s.find(std::string("KERNEL void ") + k), end = s.find("\n}\n", b);
                            for (std::size_t at = s.find("slot_addr", b); at < end; at = s.find("slot_addr", at + 1)) {
                                const std::string line = s.substr(at, s.find('\n', at) - at);
                                const bool good = line.find("NX_C, NY_C, NZ_C, N_C, k, parity") != std::string::npos || line.find("NX_F, NY_F, NZ_F, N_F, k, parity") != std::string::npos;
                                if (!good || line.find("slot_addr", 1) != std::string::npos) FAIL_CHECK(line);
                            }
                        }
                    }
    // a statement that no text has: the kernels of a fixed patch were changed, and the multiply-add of a tile level is no longer theirs
    for (const rf::FusedStatement& t : rf::fused_statements())
        if (!fused.contains(t.to)) FAIL_CHECK(t.from);
    CHECK((shared[0] && shared[1]));   // both forms of the prolongation occur
    // products that a sum of another statement takes: exactly the known ones
    for (const AcrossStatements& k : kAcross)
        if (across.erase({std::string(k.product), std::string(k.sum)}) == 0) FAIL_CHECK("no text has this pair any more: ", k.product, " -> ", k.sum);
    for (const auto& [product, sum] : across) FAIL_CHECK("a product of one statement in the sum of another one: ", product, " -> ", sum);
}
