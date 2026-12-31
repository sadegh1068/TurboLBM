#include "model/assembler/launch.hpp"

#include <string>

#include "base/error.hpp"
#include "base/util.hpp"
#include "model/assembler/bricks.hpp"
#include "model/assembler/cell_rows.hpp"
#include "model/assembler/tile_links.hpp"

namespace turbolbm::model {

namespace {

class BlockIndex final : public IndexEmitter {
public:
    BlockIndex(const BlockGeometry& b, LaunchShape shape) : shape_(shape) {
        padded_ = b.padded();
        pad_ = b.pad();
        owned_ = b.owned;
        split_ = b.split;
        halo_ = b.halo;
        suffix_ = b.index64() ? "ul" : "u";
        tile_ = b.tile;
        block_ = b;
    }

    void emit_cell(Emitter& e) const override {
        const std::uint64_t nx = owned_[0], ny = owned_[1];
        if (tile_ != 0) {
            if (shape_ != LaunchShape::linear) throw Error(ErrorKind::Internal, "tiles need a linear launch");
            e.line("const uint4 xyz = tile_launch_cell((uint)get_global_id(0), tile_nb);");
            e.line("if (xyz.w == 0xffffffffu) return;");
        } else if (block_.rows != 0) {
            if (shape_ != LaunchShape::linear) throw Error(ErrorKind::Internal, "a list of rows needs a linear launch");
            e.line("const uint cell = row_cell((uint)get_global_id(0), cell_rows);");
            e.line("if (cell == " + std::to_string(kNoCell) + "u) return;");
            if (has_bricks(block_.brick)) {
                e.line("const uint4 xyz = row_xyz(cell, cell_rows);");
                e.line("const index_t n = (index_t)cell;");
                return;
            }
            e.line("const uint4 xyz = (uint4)(cell % " + std::to_string(nx) + "u, (cell / " + std::to_string(nx) + "u) % " + std::to_string(ny) + "u, cell / " + std::to_string(nx * ny) + "u, 0u);");
        } else {
            emit_block_cell(e);
        }
        emit_index(e);
    }

    void emit_block_cell(Emitter& e) const {
        const std::uint64_t nx = owned_[0], ny = owned_[1], nz = owned_[2];
        if (shape_ == LaunchShape::linear) {
            e.line("if (get_global_id(0) >= " + lit(nx * ny * nz) + ") return;");
            e.line("const index_t id = (index_t)get_global_id(0);");
            e.line("if (id >= " + lit(nx * ny * nz) + ") return;");
            if (has_bricks(block_.brick)) {
                e.line("const uint4 xyz = brick_xyz(id);");
                return;
            }
            e.line("const uint4 xyz = (uint4)((uint)(id % " + lit(nx) + ")" + pad_term(0) + ", (uint)((id / " + lit(nx) + ") % " +
                   lit(ny) + ")" + pad_term(1) + ", (uint)(id / " + lit(nx * ny) + ")" + pad_term(2) + ", 0u);");
        } else {
            e.line("const uint ox = (uint)get_global_id(0);");
            e.line("if (ox >= " + std::to_string(nx) + "u) return;");
            e.line("const uint4 xyz = (uint4)(ox" + pad_term(0) + ", (uint)get_global_id(1)" + pad_term(1) +
                   ", (uint)get_global_id(2)" + pad_term(2) + ", 0u);");
        }
    }

    void emit_every_cell(Emitter& e) const override {
        if (tile_ == 0) {
            emit_block_cell(e);
        } else {
            e.line("const index_t id = (index_t)get_global_id(0);");
            e.line("const uint4 xyz = tile_every_cell(id);");
        }
        emit_index(e);
    }

    std::string neighbour(int dx, int dy, int dz) const override {
        if (tile_ != 0) return tile_neighbour(block_, dx, dy, dz);
        if (has_bricks(block_.brick)) return brick_neighbour(block_, dx, dy, dz);
        const int d[3] = {dx, dy, dz};
        const std::uint64_t stride[3] = {1, padded_[0], static_cast<std::uint64_t>(padded_[0]) * padded_[1]};
        const char axis[3] = {'x', 'y', 'z'};
        std::string out = "n";
        bool any = false;
        for (int a = 0; a < 3; ++a) {
            if (d[a] < -1 || d[a] > 1) throw Error(ErrorKind::InvalidArgument, "neighbour offset outside -1..1");
            if (d[a] == 0) continue;
            if (split_[a] && halo_ == 0)
                throw Error(ErrorKind::InvalidArgument, "neighbour across a split axis needs a halo (halo width 0)");
            any = true;
            const char* op = d[a] > 0 ? " + " : " - ";
            if (split_[a]) {
                out += op + lit(stride[a]);
            } else {
                const std::uint64_t last = padded_[a] - 1u;
                const std::uint64_t edge = d[a] > 0 ? last : 0u;
                out += std::string(op) + "((xyz." + axis[a] + " == " + std::to_string(edge) + "u) ? " + lit(0) + " - " +
                       lit(last * stride[a]) + " : " + lit(stride[a]) + ")";
            }
        }
        return any ? "(" + out + ")" : out;
    }

    std::string value_neighbour(int dx, int dy, int dz) const override {
        const std::string at = neighbour(dx, dy, dz);
        return tile_ == 0 || at == "n" ? at : "tile_value_at(n, " + at + ", tile_nb, xyz, " + std::to_string(dx) + ", " + std::to_string(dy) + ", " + std::to_string(dz) + ")";
    }
    std::string literal(std::uint64_t v) const override { return lit(v); }
    LaunchShape shape() const override { return shape_; }

private:
    void emit_index(Emitter& e) const {
        if (has_bricks(block_.brick)) {
            e.line("const index_t n = brick_at(xyz.x, xyz.y, xyz.z);");
            return;
        }
        e.line("const index_t n = (index_t)xyz.x + " + lit(padded_[0]) + " * ((index_t)xyz.y + " + lit(padded_[1]) +
               " * (index_t)xyz.z);");
        if (tile_ != 0) e.line("const tile_t tl = tile_links_of(xyz, tile_nb);");
    }

    std::string lit(std::uint64_t v) const { return std::to_string(v) + suffix_; }
    std::string pad_term(int a) const { return pad_[a] != 0 ? " + " + std::to_string(pad_[a]) + "u" : ""; }

    LaunchShape shape_;
    std::array<std::uint32_t, 3> padded_{}, pad_{}, owned_{};
    std::array<bool, 3> split_{};
    std::uint32_t halo_ = 0;
    const char* suffix_ = "u";
    std::uint32_t tile_ = 0;
    BlockGeometry block_;
};

}

std::unique_ptr<IndexEmitter> make_index_emitter(const BlockGeometry& b, LaunchShape shape) {
    return std::make_unique<BlockIndex>(b, shape);
}

backend::Launch launch_for(const KernelInfo& k, std::uint32_t work_group) {
    backend::Launch l;
    if (work_group == 0) throw Error(ErrorKind::InvalidArgument, "launch_for: work group size 0");
    const std::uint64_t nx = k.domain[0], ny = k.domain[1], nz = k.domain[2];
    if (k.shape == LaunchShape::linear) {
        l.dims = 1;
        l.global = {round_up(nx * ny * nz, work_group), 1, 1};
        l.local = {work_group, 1, 1};
    } else {
        l.dims = 3;
        l.global = {round_up(nx, work_group), ny, nz};
        l.local = {work_group, 1, 1};
    }
    return l;
}

}
