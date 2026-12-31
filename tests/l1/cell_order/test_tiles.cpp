#include "cell_order_rig.hpp"

#include "model/assembler/tile_links.hpp"

using namespace turbolbm_order;

namespace {

constexpr std::uint32_t kTile = 12, kIn = kTile - 2 * md::kTileGhost;

// A periodic grid of n tiles without ghost cells, and the same cells as a stack of tiles that are linked on every side.
struct Tiled {
    U3 n;
    bool flat;
    std::uint32_t slots() const { return n[0] * n[1] * n[2]; }
    std::uint64_t cell(std::uint32_t slot, U3 c) const {   // of the stack; c from 0 in the tile, ghost cells included
        return flat ? c[0] + std::uint64_t{kTile} * (c[1] + kTile * slot) : c[0] + std::uint64_t{kTile} * (c[1] + std::uint64_t{kTile} * (c[2] + kTile * slot));
    }
    std::uint64_t of_grid(std::uint32_t slot, U3 c) const {   // the cell of the grid that this one stands for
        const U3 t{slot % n[0], slot / n[0] % n[1], slot / (n[0] * n[1])};
        std::uint64_t at = 0, stride = 1;
        for (std::size_t a = 0; a < (flat ? 2u : 3u); ++a) {
            const std::uint32_t N = n[a] * kIn;
            at += stride * ((t[a] * kIn + c[a] + N - md::kTileGhost) % N);
            stride *= N;
        }
        return at;
    }
    template <class F>
    void each(bool ghosts, const F& f) const {
        const std::uint32_t g = ghosts ? 0 : md::kTileGhost;
        for (std::uint32_t s = 0; s < slots(); ++s)
            for (std::uint32_t z = flat ? 0 : g; z < (flat ? 1 : kTile - g); ++z)
                for (std::uint32_t y = g; y < kTile - g; ++y)
                    for (std::uint32_t x = g; x < kTile - g; ++x) f(cell(s, {x, y, z}), of_grid(s, {x, y, z}));
    }
    std::vector<std::uint32_t> neighbours() const {
        std::vector<std::uint32_t> out;
        for (std::uint32_t s = 0; s < slots(); ++s)
            for (int k = 0; k < 27; ++k) {
                const std::array<int, 3> d{k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1};
                const U3 t{s % n[0], s / n[0] % n[1], s / (n[0] * n[1])};
                U3 o{};
                for (std::size_t a = 0; a < 3; ++a) o[a] = (t[a] + n[a] + static_cast<std::uint32_t>(d[a])) % n[a];
                out.push_back(flat && d[2] != 0 ? md::kNoLink : o[0] + n[0] * (o[1] + n[1] * o[2]));
            }
        return out;
    }
};

// The launches of a stack: the rows of the inner cells, and with `rim` also every other row.
void set_rows(Run& r, bool rim) {
    const md::BlockGeometry& b = r.block();
    const bool flat = b.owned[2] == 1;
    const std::uint32_t slots = b.owned[flat ? 1 : 2] / kTile;
    const auto ghost = [](std::uint32_t v) { return v % kTile < md::kTileGhost || v % kTile >= kTile - md::kTileGhost; };
    std::vector<std::uint32_t> words = {slots * kIn * (flat ? 1u : kIn), 0u};
    if (rim)
        for (std::uint32_t row = 0; row < b.owned[1] * b.owned[2]; ++row)
            if (ghost(row % b.owned[1]) || (!flat && ghost(row / b.owned[1]))) words.push_back(row);
    words[1] = static_cast<std::uint32_t>(words.size() - 2);
    (void)r.drv->queue().write(*r.drv->tile_links(), 4ull * md::tile_table(b).inner, words.size() * 4, words.data());
    r.drv->set_step_items((std::uint64_t{words[0]} + words[1]) * kTile);
}

}

TEST_CASE("a single tile without links makes the steps of a periodic grid of its size, and the health check leaves out its ghost cells") {
    for (const char* lattice : {"D2Q9", "D3Q19"})
        for (const char* model : {"TRT", "HRR", "wall", "wale", "wale and wall"}) {
            CAPTURE(std::string(lattice));
            CAPTURE(std::string(model));
            const std::string m = model;
            const bool flat = std::string(lattice) == "D2Q9";
            const Case c{"", options(lattice, m == "HRR" ? "HRR" : "TRT", "f32", {kTile, kTile, flat ? 1u : kTile}), [&](ol::Simulation& s) {
                             if (m.find("wale") != std::string::npos) s.add_subgrid("wale", 0.5);
                             if (m.find("wall") != std::string::npos) s.boundary("y-", face("Wall"));
                             if (flat) waves2(s);
                             else waves(s);
                         }};
            Setup s = setup_of(c);
            Run grid = start(s, {0, 0, 0}, 0);
            s.cfg.block.tile = s.cfg.tile_edge = kTile;
            Run tile = start(s, {0, 0, 0}, 0);
            const std::vector<std::uint32_t> links(27, md::kNoLink);
            (void)tile.drv->queue().write(*tile.drv->tile_links(), 0, links.size() * 4, links.data());
            set_rows(tile, true);
            for (Run* r : {&grid, &tile}) {
                r->drv->run(7);
                r->drv->finish();
            }
            same(grid, tile, "after 7 steps");
            for (const bool ghost : {true, false}) {
                std::vector<std::byte> f = tile.drv->read_field("f");
                const float bad = std::numeric_limits<float>::quiet_NaN();
                const std::uint64_t cell = (ghost ? 1 : 5) + kTile * (5 + std::uint64_t{kTile} * (flat ? 0 : 6));
                std::memcpy(&f[cell * 4], &bad, 4);
                (void)tile.drv->queue().write(tile.drv->buffer("f"), 0, f.size(), f.data());
                if (ghost) CHECK_NOTHROW((void)tile.drv->require_healthy());
                else CHECK_THROWS_AS((void)tile.drv->require_healthy(), turbolbm::Error);
            }
        }
}

TEST_CASE("tiles that are linked on every side make the steps of a uniform grid, bit for bit") {
    for (const char* lattice : {"D2Q9", "D3Q19"})
        for (const char* model : {"TRT", "RR", "wale", "f16s"}) {
            CAPTURE(std::string(lattice));
            CAPTURE(std::string(model));
            const bool flat = std::string(lattice) == "D2Q9", wale = std::string(model) == "wale", half = std::string(model) == "f16s";
            const Tiled t{{3, 2, flat ? 1u : 2u}, flat};
            const Case c{"", options(lattice, wale || half ? "TRT" : model, half ? "f16s" : "f32", {t.n[0] * kIn, t.n[1] * kIn, flat ? 1u : t.n[2] * kIn}), [&](ol::Simulation& s) {
                             if (wale) s.add_subgrid("wale", 0.5);
                             s.add_body_force({1e-5, 2e-5, 0});
                             if (flat) waves2(s);
                             else waves(s);
                         }};
            Setup s = setup_of(c);
            Run grid = start(s, {0, 0, 0}, 0);
            const std::uint64_t N = grid.cells();
            s.cfg.block.owned = flat ? U3{kTile, kTile * t.slots(), 1} : U3{kTile, kTile, kTile * t.slots()};
            s.cfg.block.tile = kTile;
            s.cfg.tile_edge = kTile;
            s.opt.periodic = std::nullopt;
            const std::uint64_t M = std::uint64_t{s.cfg.block.owned[0]} * s.cfg.block.owned[1] * s.cfg.block.owned[2];
            for (sm::HostArray& f : s.fields) {
                const std::size_t w = md::elem_bytes(f.elem);
                std::vector<std::byte> v(f.components * M * w);
                for (std::uint32_t p = 0; p < f.components; ++p)
                    t.each(true, [&](std::uint64_t to, std::uint64_t from) { std::memcpy(&v[(p * M + to) * w], &f.bytes[(p * N + from) * w], w); });
                f.bytes = std::move(v);
                f.shape = s.cfg.block.owned;
            }
            Run tiles = start(s, {0, 0, 0}, 0);
            REQUIRE(tiles.cells() == M);
            REQUIRE(tiles.drv->tile_links() != nullptr);
            CHECK(grid.drv->tile_links() == nullptr);
            // The start puts every population into the slot from which its own cell loads it. Linked cells load from the memory of the tile beside them, so that is filled from the grid.
            const auto same_inside = [&](const std::string& where, bool give) {
                const sm::RawState a = grid.drv->raw_state(), b = tiles.drv->raw_state();
                REQUIRE(a.parity == b.parity);
                for (std::size_t i = 0; i < a.fields.size(); ++i) {
                    const md::FieldSpec& f = *grid.built->registry.fields.find(a.fields[i].first);
                    const std::size_t w = md::elem_bytes(f.elem), parts = a.fields[i].second.size() / (N * w);
                    std::vector<std::byte> v = b.fields[i].second;
                    REQUIRE(v.size() == parts * M * w);
                    std::size_t differ = 0;
                    for (std::size_t p = 0; p < parts; ++p)
                        t.each(give, [&](std::uint64_t to, std::uint64_t from) {
                            std::byte* at = &v[(p * M + to) * w];
                            differ += std::memcmp(at, &a.fields[i].second[(p * N + from) * w], w) != 0;
                            std::memcpy(at, &a.fields[i].second[(p * N + from) * w], w);
                        });
                    if (give) (void)tiles.drv->queue().write(tiles.drv->buffer(f.name), 0, v.size(), v.data());
                    else CHECK_MESSAGE(differ == 0u, where, ", ", f.name, ": ", differ, " values differ");
                }
            };
            same_inside("", true);
            const std::vector<std::uint32_t> links = t.neighbours();
            (void)tiles.drv->queue().write(*tiles.drv->tile_links(), 0, links.size() * 4, links.data());
            // From here on the rows of the inner cells make the steps; the ghost cells stand for cells of other tiles and rest.
            // For two models the launch also names the rows of ghost cells: a ghost cell with a link rests all the same.
            const bool rim = wale || half;
            set_rows(tiles, rim);
            const std::vector<std::byte> before = tiles.drv->read_field("f");
            for (const std::uint64_t n : {1u, 1u, 9u}) {
                for (Run* r : {&grid, &tiles}) {
                    r->drv->run(n);
                    r->drv->finish();
                }
                same_inside("after step " + std::to_string(grid.drv->step()), false);
            }
            const std::vector<std::byte> after = tiles.drv->read_field("f");
            const std::size_t w = half ? 2 : 4;
            std::vector<char> inside(M, 0);
            t.each(false, [&](std::uint64_t to, std::uint64_t) { inside[to] = 1; });
            std::size_t changed = 0;
            for (std::uint64_t n = 0; n < M; ++n) changed += inside[n] == 0 && std::memcmp(&after[n * w], &before[n * w], w) != 0;   // the population at rest
            CHECK(changed == 0u);
        }
}
