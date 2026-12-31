#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <random>
#include <string_view>
#include <vector>

#include "../../common/m17a_support.hpp"
#include "base/error.hpp"
#include "m17b_support.hpp"
#include "model/assembler/cell_rows.hpp"
#include "model/assembler/tile_links.hpp"
#include "model/program/host_finalise.hpp"
#include "model/registry/registry.hpp"

namespace md = turbolbm::model;
using U3 = std::array<std::uint32_t, 3>;

namespace {
md::BlockGeometry bricks(U3 owned, U3 brick, std::uint32_t rows) {
    md::BlockGeometry b{owned, {false, false, false}, 0};
    b.brick = brick;
    b.rows = rows;
    return b;
}
}

TEST_CASE("a block in bricks keeps every cell once, brick after brick, and coords() undoes index()") {
    for (const md::BlockGeometry& b : {bricks({24, 16, 8}, {8, 8, 8}, 8), bricks({12, 16, 8}, {4, 4, 4}, 4), bricks({32, 24, 1}, {8, 8, 1}, 8), bricks({8, 12, 6}, {2, 3, 2}, 2)}) {
        std::vector<char> seen(static_cast<std::size_t>(b.cells_padded()), 0);
        for (std::uint32_t z = 0; z < b.owned[2]; ++z)
            for (std::uint32_t y = 0; y < b.owned[1]; ++y)
                for (std::uint32_t x = 0; x < b.owned[0]; ++x) {
                    const std::uint64_t n = b.owned_index(x, y, z);
                    REQUIRE(n < seen.size());
                    CHECK(seen[static_cast<std::size_t>(n)]++ == 0);
                    CHECK(b.coords(n) == U3{x, y, z});
                    CHECK(n == b.axis_index(0, x) + b.axis_index(1, y) + b.axis_index(2, z));
                    const std::uint64_t cells = std::uint64_t{b.brick[0]} * b.brick[1] * b.brick[2], bx = b.owned[0] / b.brick[0], by = b.owned[1] / b.brick[1];
                    CHECK(n / cells == x / b.brick[0] + bx * (y / b.brick[1] + by * (z / b.brick[2])));
                }
    }
    const md::BlockGeometry plain{{24, 16, 8}, {false, false, false}, 0};
    CHECK(plain.axis_index(0, 5) == 5u);
    CHECK(plain.axis_index(1, 5) == 120u);
    CHECK(plain.axis_index(2, 5) == 1920u);
}

TEST_CASE("the places of cells in bricks, worked out by hand") {
    const md::BlockGeometry b = bricks({24, 16, 8}, {8, 8, 8}, 8);   // 3 x 2 x 1 bricks of 512 cells
    CHECK(b.owned_index(7, 0, 0) == 7u);
    CHECK(b.owned_index(0, 7, 0) == 56u);
    CHECK(b.owned_index(0, 0, 7) == 448u);
    CHECK(b.owned_index(8, 0, 0) == 512u);
    CHECK(b.owned_index(0, 8, 0) == 1536u);
    CHECK(b.owned_index(9, 10, 3) == 2257u);   // brick 1 + 3, cell 1 + 8 * 2 + 64 * 3 of it
    CHECK(b.owned_index(23, 15, 7) == 3071u);
    const md::BlockGeometry flat = bricks({32, 24, 1}, {8, 8, 1}, 8);
    CHECK(flat.owned_index(17, 9, 0) == 393u);   // brick 2 + 4, cell 1 + 8 of it
    const md::BlockGeometry small = bricks({8, 8, 8}, {4, 4, 4}, 4);
    CHECK(small.owned_index(5, 2, 6) == 361u);   // brick 1 + 4, cell 1 + 4 * 2 + 16 * 2 of it
}

TEST_CASE("the table of a list of rows holds the rows, the work items and the flags, and refuses what does not fit") {
    const md::BlockGeometry b = bricks({16, 16, 8}, {8, 8, 8}, 8);
    const md::CellRowsTable all = md::cell_rows_table(b, {{}, 0, 0, true}, 256);
    CHECK(all.words.size() == md::kRowsHeader);
    CHECK(all.words[md::kRowsAll] == 1u);
    CHECK(all.words[4] == 2048u);
    CHECK(all.all_items == 2048u);
    const md::CellRowsTable some = md::cell_rows_table(b, {{8, 64, 512, 1032}, 1, 3, false}, 64);
    CHECK(some.words[0] == 32u);
    CHECK(some.words[4] == 24u);
    CHECK(some.words[md::kRowsAll] == 0u);
    CHECK(std::vector<std::uint32_t>(some.words.begin() + md::kRowsHeader, some.words.end()) == std::vector<std::uint32_t>{8, 64, 512, 1032});
    CHECK(some.first_items == 64u);
    CHECK(some.all_items == 64u);
    CHECK(some.inside_items == 24u);
    CHECK(some.skip_items == 0u);   // whole work groups only
    CHECK_THROWS_AS((void)md::cell_rows_table(b, {{8}, 0, 2, false}, 64), turbolbm::Error);
    CHECK_THROWS_AS((void)md::cell_rows_table(b, {{8}, 2, 1, false}, 64), turbolbm::Error);
    CHECK_FALSE(md::takes_cell_rows(bricks({16, 12, 8}, {8, 8, 8}, 8)));
    CHECK_FALSE(md::takes_cell_rows(bricks({16, 16, 8}, {0, 0, 0}, 0)));
    CHECK_FALSE(md::takes_cell_rows(bricks({24, 16, 8}, {0, 0, 0}, 3)));   // a power of two, at least 2
    CHECK_FALSE(md::takes_cell_rows(bricks({24, 16, 8}, {0, 0, 0}, 1)));
    md::BlockGeometry split = b;
    split.split[0] = true;
    split.halo = 1;
    CHECK_THROWS_AS(md::check_cell_rows(split), turbolbm::Error);
}

TEST_CASE("the table of the tiles counts the links, and a block that is no stack of tiles is refused") {
    md::BlockGeometry b{{12, 12, 36}, {false, false, false}, 0};
    b.tile = 12;
    const md::TileTable t = md::tile_table(b);
    CHECK(t.inner == 81u);
    CHECK(t.rim == 83u);
    CHECK(t.entries == 83u + 3u * (144u - 64u));
    b.owned = {12, 36, 1};
    CHECK(md::tile_table(b).entries == 83u + 3u * 4u);
    b.owned = {12, 30, 1};
    CHECK_THROWS_AS((void)md::tile_table(b), turbolbm::Error);
    b.owned = {24, 24, 1};
    CHECK_THROWS_AS((void)md::tile_table(b), turbolbm::Error);
    b.owned = {5, 5, 5};
    b.tile = 5;   // one inner cell, first and last at once
    CHECK_THROWS_AS((void)md::tile_table(b), turbolbm::Error);
}

TEST_CASE("a program over a plain block mentions neither rows, bricks nor tiles; bricks need rows") {
    const md::ModuleRegistry reg = turbolbm_m17b::registry_with();
    md::ModelConfig cfg = turbolbm_m17b::config(turbolbm_m17b::kD3Q19, "streaming.inplace", md::WallMode::one_step, {"boundary.pressure"});
    cfg.block = md::BlockGeometry{{16, 16, 8}, {false, false, false}, 0};
    const std::string plain = md::assemble(reg, cfg).text;
    for (const char* word : {"cell_rows", "row_cell", "brick_", "tile_"}) CHECK_MESSAGE(plain.find(word) == std::string::npos, std::string(word));
    cfg.block.rows = 8;
    CHECK(md::assemble(reg, cfg).text.find("row_cell") != std::string::npos);
    cfg.block.brick = {8, 8, 8};
    CHECK(md::assemble(reg, cfg).text.find("brick_xyz") != std::string::npos);
    cfg.block.rows = 0;
    CHECK_THROWS_AS((void)md::assemble(reg, cfg), turbolbm::Error);
}

TEST_CASE("a module that knows the plain order only is refused by its name on a block of bricks or tiles") {
    const md::ModuleRegistry reg = turbolbm_m17b::registry_with();
    const auto refusal = [&](const std::string& module, bool tiles) {
        md::ModelConfig cfg = turbolbm_m17b::config(turbolbm_m17b::kD3Q19, "streaming.inplace", md::WallMode::one_step, {module});
        cfg.block = tiles ? md::BlockGeometry{{12, 12, 36}, {false, false, false}, 0} : bricks({16, 16, 8}, {8, 8, 8}, 8);
        if (tiles) cfg.block.tile = 12;
        try {
            (void)md::assemble(reg, cfg);
        } catch (const turbolbm::Error& e) {
            return std::string(e.what());
        }
        return std::string();
    };
    for (const char* module : {"particles", "boundary.sponge", "boundary.wet_face"})
        for (const bool tiles : {false, true}) {
            const std::string text = refusal(module, tiles);
            CHECK_MESSAGE(text.find("the module '" + std::string(module) + "' on a block of") != std::string::npos, text);
        }
    CHECK(refusal("boundary.pressure", false).empty());
    CHECK(refusal("boundary.pressure", true).find("the module 'boundary.pressure' on a block of tiles") != std::string::npos);
    CHECK(refusal("boundary.moving_wall", true).empty());
    CHECK(refusal("observe.reduce", false).empty());
    CHECK(refusal("observe.reduce", true).find("the module 'observe.reduce' on a block of tiles") != std::string::npos);
}

TEST_CASE("a module of a user whose text names a neighbour or a place itself is refused on a block of tiles, also under a name that is accepted") {
    const auto refusal = [](const std::string& text, bool tiles) {
        const turbolbm_m17b::ParsedModule own(turbolbm_m17b::observe_toml("subgrid.own", ""), {{"frag.clh", text}});
        const md::ModuleRegistry reg = turbolbm_m17b::registry_with({&own.module});
        md::ModelConfig cfg = turbolbm_m17b::config(turbolbm_m17b::kD3Q19, "streaming.inplace", md::WallMode::one_step, {"subgrid.own"});
        cfg.block = tiles ? md::BlockGeometry{{12, 12, 36}, {false, false, false}, 0} : bricks({16, 16, 8}, {8, 8, 8}, 8);
        if (tiles) cfg.block.tile = 12;
        try {
            (void)md::assemble(reg, cfg);
        } catch (const turbolbm::Error& e) {
            return std::string(e.what());
        }
        return std::string();
    };
    CHECK(refusal("const uint own = xyz.x;\n", true).find("'xyz' in frag.clh means a place in the stack") != std::string::npos);
    CHECK(refusal("const index_t own = nb_at(1, 0, 0);\n", true).find("'nb_at' in frag.clh means a place in the stack") != std::string::npos);
    CHECK_MESSAGE(refusal("const uint own_xyz = 1u;   /* no xyz */\n", true).empty(), refusal("const uint own_xyz = 1u;   /* no xyz */\n", true));
    CHECK_MESSAGE(refusal("const uint own = xyz.x;\n", false).empty(), refusal("const uint own = xyz.x;\n", false));
}

TEST_CASE("the list of the cells beside a pressure outlet is ascending and complete in a block of bricks, with the velocity of each cell") {
    for (const bool flat : {true, false})
        for (const bool in_bricks : {false, true}) {
            CAPTURE(flat);
            CAPTURE(in_bricks);
            const U3 n{16, 24, flat ? 1u : 16u};
            const md::ModuleRegistry reg = turbolbm_m17b::registry_with();
            md::ModelConfig cfg = turbolbm_m17b::config(flat ? turbolbm_m17b::kD2Q9 : turbolbm_m17b::kD3Q19, "streaming.inplace", md::WallMode::one_step, {"boundary.pressure"});
            cfg.block = in_bricks ? bricks(n, {8, 8, flat ? 1u : 8u}, 8) : md::BlockGeometry{n, {false, false, false}, 0};
            const md::ActiveSet active = md::resolve(reg, cfg);
            const md::ModelRegistry fields = md::build_registry(active, cfg);
            const md::BitGroup& kind = *fields.celltypes.find("kind");
            const std::size_t bytes = md::elem_bytes(fields.celltypes.elem()), N = static_cast<std::size_t>(cfg.block.cells_padded()), D = flat ? 2 : 3;
            const auto each = [&](const auto& f) {
                for (std::uint32_t z = 0; z < n[2]; ++z)
                    for (std::uint32_t y = 0; y < n[1]; ++y)
                        for (std::uint32_t x = 0; x < n[0]; ++x) f(x, y, z);
            };

            std::mt19937 rng(3);
            std::vector<char> pressure(N, 0);   // the outlet column and single cells
            std::vector<std::byte> words(N * bytes);
            each([&](std::uint32_t x, std::uint32_t y, std::uint32_t z) {
                const std::size_t i = static_cast<std::size_t>(cfg.block.owned_index(x, y, z));
                pressure[i] = x + 1 == n[0] || rng() % 97 == 0;
                const std::uint32_t w = kind.code(pressure[i] ? "pressure" : "fluid");
                std::memcpy(words.data() + i * bytes, &w, bytes);
            });
            std::vector<float> u(D * N);
            for (std::size_t i = 0; i < u.size(); ++i) u[i] = 1e-6f * static_cast<float>(i);
            const md::FieldBytes field = [&](std::string_view name) {
                REQUIRE(name == "u");
                std::vector<std::byte> b(u.size() * sizeof(float));
                std::memcpy(b.data(), u.data(), b.size());
                return b;
            };
            const md::FinaliseOutput out = md::host_finalise(md::FinaliseInput{reg, active, fields, cfg, words, field});

            std::vector<std::uint64_t> want;
            each([&](std::uint32_t x, std::uint32_t y, std::uint32_t z) {
                bool near = false;
                for (const auto& o : turbolbm_m17a::neighbour_offsets(flat ? "d2q9" : "d3q19"))
                    near = near || pressure[static_cast<std::size_t>(cfg.block.owned_index((x + n[0] + o[0]) % n[0], (y + n[1] + o[1]) % n[1], (z + n[2] + o[2]) % n[2]))];
                const std::uint64_t i = cfg.block.owned_index(x, y, z);
                if (near && !pressure[static_cast<std::size_t>(i)]) want.push_back(i);
            });
            CHECK(std::is_sorted(want.begin(), want.end()) == !in_bricks);
            std::sort(want.begin(), want.end());
            const auto it = std::find_if(out.sparse.begin(), out.sparse.end(), [](const md::SparseList& l) { return l.field == "outlet_u_prev"; });
            REQUIRE(it != out.sparse.end());
            CHECK(it->cells == want);
            REQUIRE(it->payload.size() == 3 * want.size() * sizeof(float));
            std::size_t wrong = 0;
            for (std::size_t c = 0; c < D; ++c)
                for (std::size_t e = 0; e < want.size(); ++e) wrong += std::memcmp(it->payload.data() + (c * want.size() + e) * sizeof(float), &u[c * N + static_cast<std::size_t>(want[e])], sizeof(float)) != 0;
            CHECK(wrong == 0u);
        }
}
