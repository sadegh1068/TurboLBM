#include "model/assembler/bricks.hpp"

#include "base/error.hpp"

namespace turbolbm::model {

namespace {

using U3 = std::array<std::uint32_t, 3>;

std::uint64_t inner_stride(const U3& e, int a) { return a == 0 ? 1u : a == 1 ? e[0] : static_cast<std::uint64_t>(e[0]) * e[1]; }
std::uint64_t outer_stride(const U3& n, const U3& e, int a) {
    const std::uint64_t cells = static_cast<std::uint64_t>(e[0]) * e[1] * e[2];
    return cells * (a == 0 ? 1u : a == 1 ? n[0] / e[0] : static_cast<std::uint64_t>(n[0] / e[0]) * (n[1] / e[1]));
}
std::string u(std::uint64_t v) { return std::to_string(v) + "u"; }
std::string step(std::uint64_t by, bool up) { return up ? u(by) : "0u - " + u(by); }

const char* const kWrap = "static inline uint brick_wrap(const uint c, const int d, const uint n) { const int v = (int)c + d; return v < 0 ? (uint)v + n : ((uint)v >= n ? (uint)v - n : (uint)v); }";

}

U3 tile_brick(int dim, std::uint32_t edge) { return {4, 2, dim == 2 ? 1u : edge % 8 == 0 ? 8u : 4u}; }

std::uint64_t brick_axis_index(const U3& n, const U3& e, int a, std::uint32_t c) {
    const std::size_t s = static_cast<std::size_t>(a);
    return c % e[s] * inner_stride(e, a) + c / e[s] * outer_stride(n, e, a);
}

U3 brick_coords(const U3& n, const U3& e, std::uint64_t index) {
    const std::uint64_t cells = static_cast<std::uint64_t>(e[0]) * e[1] * e[2], b = index / cells, r = index % cells, bx = n[0] / e[0], by = n[1] / e[1];
    return {static_cast<std::uint32_t>(b % bx * e[0] + r % e[0]), static_cast<std::uint32_t>(b / bx % by * e[1] + r / e[0] % e[1]), static_cast<std::uint32_t>(b / (bx * by) * e[2] + r / (static_cast<std::uint64_t>(e[0]) * e[1]))};
}

std::string brick_index_text(const std::string& name, const U3& n, const U3& e) {
    std::string t = "static inline uint " + name + "(const uint x, const uint y, const uint z) { return ";
    for (int a = 0; a < 3; ++a) {
        const std::string c(1, "xyz"[a]);
        const std::uint32_t edge = e[static_cast<std::size_t>(a)];
        t += (a ? " + " : "") + (edge == 1 ? "" : u(inner_stride(e, a)) + " * (" + c + " % " + u(edge) + ") + ") + u(outer_stride(n, e, a)) + " * (" + c + " / " + u(edge) + ")";
    }
    return t + "; }\n";
}

void emit_bricks(Emitter& e, const BlockGeometry& b) {
    const U3& n = b.owned;
    const U3& s = b.brick;
    const std::uint64_t cells = static_cast<std::uint64_t>(s[0]) * s[1] * s[2], bx = n[0] / s[0], by = n[1] / s[1];
    e.line("/* the cells are stored in bricks of " + std::to_string(s[0]) + " x " + std::to_string(s[1]) + " x " + std::to_string(s[2]) + " */");
    std::string at = brick_index_text("brick_at", n, s);
    at.pop_back();
    e.line(at);
    e.line("static inline uint4 brick_xyz(const uint n)");
    e.line("{");
    e.line("    const uint b = n / " + u(cells) + ", r = n % " + u(cells) + ";");
    e.line("    return (uint4)(b % " + u(bx) + " * " + u(s[0]) + " + r % " + u(s[0]) + ", (b / " + u(bx) + ") % " + u(by) + " * " + u(s[1]) + " + (r / " + u(s[0]) + ") % " + u(s[1]) + ", b / " + u(bx * by) + " * " + u(s[2]) + " + r / " +
           u(static_cast<std::uint64_t>(s[0]) * s[1]) + ", 0u);");
    e.line("}");
    e.line(kWrap);
    e.line("static inline uint brick_beside(const uint4 c, const int dx, const int dy, const int dz)");
    e.line("{");
    e.line("    const uint x = brick_wrap(c.x, dx, " + u(n[0]) + "), y = brick_wrap(c.y, dy, " + u(n[1]) + "), z = brick_wrap(c.z, dz, " + u(n[2]) + ");");
    e.line("    return c.w != 0u ? x + " + u(n[0]) + " * (y + " + u(n[1]) + " * z) : brick_at(x, y, z);");
    e.line("}");
    e.line("");
}

std::string brick_neighbour(const BlockGeometry& b, int dx, int dy, int dz) {
    const int d[3] = {dx, dy, dz};
    std::string out = "n";
    for (int a = 0; a < 3; ++a) {
        const std::size_t s = static_cast<std::size_t>(a);
        if (d[a] < -1 || d[a] > 1) throw Error(ErrorKind::InvalidArgument, "neighbour offset outside -1..1");
        if (d[a] == 0) continue;
        const std::uint32_t edge = b.brick[s], last = b.owned[s] - 1;
        const std::string v = std::string("xyz.") + "xyz"[a];
        const std::uint64_t in = inner_stride(b.brick, a), far = brick_axis_index(b.owned, b.brick, a, last), jump = outer_stride(b.owned, b.brick, a) - (edge - 1) * in;
        const bool up = d[a] > 0;
        const std::uint64_t plain = inner_stride(b.owned, a);
        const std::string at_end = v + " == " + u(up ? last : 0);
        out += " + (xyz.w != 0u ? ((" + at_end + ") ? " + step(last * plain, !up) + " : " + step(plain, up) + ") : (" + v + " % " + u(edge) + " == " + u(up ? edge - 1 : 0) + ") ? ((" + at_end + ") ? " + step(far, !up) + " : " +
               step(jump, up) + ") : " + step(in, up) + ")";
    }
    return out == "n" ? out : "(" + out + ")";
}

}
