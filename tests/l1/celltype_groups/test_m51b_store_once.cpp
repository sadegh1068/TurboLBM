#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include <filesystem>
#include <fstream>

#include "m51b_rig.hpp"

using namespace turbolbm_m51b_l1;

namespace {

constexpr std::array<std::uint32_t, 3> kOwned{12, 10, 8};

bool in_d3q19(int dx, int dy, int dz) {
    const int s = std::abs(dx) + std::abs(dy) + std::abs(dz);
    return s >= 1 && s <= 2;
}

struct Groups {
    const md::BitGroup* kind = nullptr;
    const md::BitGroup* phase = nullptr;
    const md::BitGroup* mark = nullptr;
    const md::BitGroup* user = nullptr;
    std::size_t width = 1;
    explicit Groups(const Rig& r) {
        const md::CelltypeLayout& l = r.built.registry.celltypes;
        kind = l.find("kind");
        phase = l.find("phase");
        mark = l.find("mark");
        user = l.find("user");
        width = md::elem_bytes(l.elem());
        REQUIRE(kind != nullptr);
        REQUIRE(phase != nullptr);
        REQUIRE(mark != nullptr);
    }
    std::uint32_t get(const md::BitGroup& g, std::uint32_t word) const { return word & g.mask(); }
};

std::vector<std::uint32_t> host_expected(const Groups& gr, const std::vector<std::uint32_t>& before, const std::vector<bool>& updated, int drop,
                                         const md::BitGroup& wall_adjacent) {
    const std::uint32_t nx = kOwned[0], ny = kOwned[1], nz = kOwned[2];
    std::vector<std::uint32_t> out = before;
    const std::uint32_t kG = gr.phase->code("G"), kI = gr.phase->code("I"), kWall = gr.kind->code("wall");
    const std::uint32_t up = gr.mark->code("up"), down = gr.mark->code("down"), neu = gr.mark->code("new"), none = gr.mark->code("none");
    for (std::uint32_t z = 0; z < nz; ++z)
        for (std::uint32_t y = 0; y < ny; ++y)
            for (std::uint32_t x = 0; x < nx; ++x) {
                const std::size_t n = x + static_cast<std::size_t>(nx) * (y + static_cast<std::size_t>(ny) * z);
                if (!updated[n] || gr.get(*gr.phase, before[n]) != kI) continue;
                std::uint32_t g = 0, w = 0, c = 0;
                for (int dz = -1; dz <= 1; ++dz)
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (!in_d3q19(dx, dy, dz)) continue;
                            const std::size_t m = static_cast<std::size_t>((x + nx + static_cast<std::uint32_t>(dx)) % nx) +
                                                  static_cast<std::size_t>(nx) * (static_cast<std::size_t>((y + ny + static_cast<std::uint32_t>(dy)) % ny) +
                                                                                   static_cast<std::size_t>(ny) * static_cast<std::size_t>((z + nz + static_cast<std::uint32_t>(dz)) % nz));
                            if (gr.get(*gr.phase, before[m]) == kG) ++g;
                            if (gr.get(wall_adjacent, before[m]) != 0u) ++w;
                            if (gr.get(*gr.kind, before[m]) == kWall) ++c;
                        }
                if (drop == 1) g = 0;
                if (drop == 2) w = 0;
                if (drop == 3) c = 0;
                const std::uint32_t mk = (g & 1u) ? ((c & 1u) ? neu : up) : (((w + c) & 1u) ? down : none);
                out[n] = (before[n] & ~gr.mark->mask()) | mk;
            }
    return out;
}

std::size_t differences(const std::vector<std::uint32_t>& a, const std::vector<std::uint32_t>& b) {
    REQUIRE(a.size() == b.size());
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d += a[i] != b[i] ? 1u : 0u;
    return d;
}

}

TEST_CASE("store once: the mock fragment sets mark from the neighbours' phase, kind and wall_adjacent; the device words equal the host, every other bit is unchanged; negative controls fail") {
    const md::Module mock = parse_mock();
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    reg.add(mock);

    struct Case {
        md::WallMode wall;
        const char* step_class;
    };
    for (const Case cs : {Case{md::WallMode::one_step, "lean"}, Case{md::WallMode::one_step, "writing"}, Case{md::WallMode::implicit, "lean"}}) {
        INFO((cs.wall == md::WallMode::one_step ? "one_step " : "implicit ") << cs.step_class);
        Rig r(reg, core_config(kOwned, cs.wall, {"m51b.mark"}));
        const Groups gr(r);
        const md::BitGroup* wa = r.built.registry.celltypes.find("wall_adjacent");
        REQUIRE(wa != nullptr);
        const std::size_t n_cells = static_cast<std::size_t>(kOwned[0]) * kOwned[1] * kOwned[2];

        std::mt19937 g(20261119);
        const char* kinds[3] = {"fluid", "wall", "equilibrium"};
        const char* phases[4] = {"none", "F", "I", "G"};
        const char* marks[4] = {"none", "up", "down", "new"};
        std::vector<std::uint32_t> words(n_cells, 0u);
        std::vector<bool> updated(n_cells, true);
        for (std::size_t n = 0; n < n_cells; ++n) {
            const double u = static_cast<double>(g() % 1000u) / 1000.0;
            const int k = u < 0.7 ? 0 : u < 0.9 ? 1 : 2;
            updated[n] = k != 1;
            words[n] = gr.kind->code(kinds[k]) | gr.phase->code(phases[g() % 4u]) | gr.mark->code(marks[g() % 4u]);
            if (gr.user != nullptr) words[n] |= (g() % 4u) << gr.user->offset;
        }
        r.drv.write_field("celltype", bytes_of_words(words, gr.width));
        r.drv.write_field("rho", bytes_of_floats(std::vector<float>(n_cells, 1.0f)));
        const md::FieldSpec* u = r.built.registry.fields.find("u");
        REQUIRE(u != nullptr);
        r.drv.write_field("u", bytes_of_floats(std::vector<float>(static_cast<std::size_t>(u->components) * n_cells, 0.0f)));
        r.drv.setup();
        const std::vector<std::uint32_t> before = words_of(r.drv.read_field("celltype"), gr.width);
        r.drv.run(1, cs.step_class);
        const std::vector<std::uint32_t> after = words_of(r.drv.read_field("celltype"), gr.width);
        REQUIRE(before.size() == n_cells);
        REQUIRE(after.size() == n_cells);

        std::size_t other_bits_changed = 0, mark_changed = 0;
        std::size_t by_value[4] = {0, 0, 0, 0};
        for (std::size_t n = 0; n < n_cells; ++n) {
            other_bits_changed += (after[n] & ~gr.mark->mask()) != (before[n] & ~gr.mark->mask()) ? 1u : 0u;
            mark_changed += after[n] != before[n] ? 1u : 0u;
            if (updated[n] && (before[n] & gr.phase->mask()) == gr.phase->code("I"))
                for (int v = 0; v < 4; ++v) by_value[v] += (after[n] & gr.mark->mask()) == gr.mark->code(marks[v]) ? 1u : 0u;
        }
        CHECK(other_bits_changed == 0u);

        const std::vector<std::uint32_t> want = host_expected(gr, before, updated, 0, *wa);
        const std::size_t bad = differences(after, want);
        CHECK_MESSAGE(bad == 0u, bad << " of " << n_cells << " words differ from the host");

        CHECK(mark_changed > n_cells / 20);
        for (int v = 0; v < 4; ++v) CHECK(by_value[v] > 0u);
        std::size_t kept_checked = 0;
        for (std::size_t n = 0; n < n_cells; ++n)
            if (!updated[n] || (before[n] & gr.phase->mask()) != gr.phase->code("I")) {
                CHECK(after[n] == before[n]);
                ++kept_checked;
            }
        CHECK(kept_checked > 0u);

        for (int drop = 1; drop <= 3; ++drop) {
            const std::vector<std::uint32_t> wrong = host_expected(gr, before, updated, drop, *wa);
            CHECK_MESSAGE(differences(after, wrong) > 0u, "control " << drop << " (a count left out) agrees with the device");
        }
    }
}

TEST_CASE("each per-group macro alone builds on the device") {
    struct Form {
        const char* name;
        const char* text;
        const char* reads;
        const char* writes;
        std::vector<std::string> uses;
    };
    const std::vector<Form> forms = {
        {"CELL_GROUP", "if (CELL_GROUP(celltype, phase) == PHASE_I) { }\n", "\"celltype:phase\"", "", {}},
        {"CELL_GROUP_AT", "if (CELL_GROUP_AT(celltype, nb[1], phase) == PHASE_G) { }\n", "\"celltype:phase\", \"nb\"", "", {"phase"}},
        {"CELL_HAS_AT", "if (CELL_HAS_AT(celltype, nb[1], wall_adjacent)) { }\n", "\"celltype:wall_adjacent\", \"nb\"", "", {"wall_adjacent"}},
        {"CELL_SET", "CELL_SET(celltype_out, mark, MARK_UP);\n", "", "\"celltype_out:mark\"", {}},
    };
    for (const Form& f : forms) {
        INFO(f.name);
        std::string toml = "[module]\nname = \"m51b.alone\"\n\n[[celltype]]\nname = \"phase\"\nwidth = 2\nvalues = [\"none\", \"F\", \"I\", \"G\"]\n\n"
                           "[[celltype]]\nname = \"mark\"\nwidth = 2\nvalues = [\"none\", \"up\", \"down\", \"new\"]\n\n"
                           "[[fragment]]\nstage = \"outgoing\"\nset = \"f\"\nfile = \"alone.clh\"\nreads = [" + std::string(f.reads) + "]\n";
        if (std::string(f.writes) != "") toml += "writes = [" + std::string(f.writes) + "]\n";
        for (const std::string& u : f.uses) toml += "\n[[uses]]\nfield = \"celltype\"\npart = \"" + u + "\"\nwhere = \"lattice(f)\"\n";
        const fs::path dir = fs::temp_directory_path() / ("turbolbm-m51b-l1-alone-" + std::string(f.name));
        fs::create_directories(dir);
        std::ofstream(dir / "module.toml", std::ios::binary) << toml;
        std::ofstream(dir / "alone.clh", std::ios::binary) << f.text;
        const md::Module m = md::parse_manifest(dir / "module.toml");
        std::error_code ec;
        fs::remove_all(dir, ec);
        md::ModuleRegistry reg;
        reg.load_tree(turbolbm_m08::modules_root());
        reg.add(m);
        CHECK_NOTHROW(Rig(reg, core_config({8, 6, 4}, md::WallMode::one_step, {"m51b.alone"})));
    }
}
