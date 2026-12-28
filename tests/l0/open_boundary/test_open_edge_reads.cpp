#include <ostream>

#include <doctest/doctest.h>

#include <cstring>
#include <span>
#include <string>
#include <vector>

#include "assembler/m17b_support.hpp"
#include "model/program/host_finalise.hpp"
#include "model/program/open_checks.hpp"
#include "model/registry/registry.hpp"
#include "obc_1_rig.hpp"

using namespace turbolbm_obc1;

namespace {

namespace md = turbolbm::model;

std::string triple(int i, int j, int k) { return "(" + std::to_string(i) + ", " + std::to_string(j) + ", " + std::to_string(k) + ")"; }

}

TEST_CASE("edge read set: a non-open cell that an edge cell reads is refused naming its requirement code, the cell and the edge cell; a wall outside every read set is accepted") {
    ol::Simulation sim(options({24, 16, 8}));
    for (const char* f : {"x-", "x+", "y-", "y+"}) sim.boundary(f, open_face());
    const Cells cells = read_cells(sim);
    REQUIRE(cells.has_open);
    REQUIRE(cells.open(0, 0, 4));
    REQUIRE(cells.open(2, 0, 4));
    const md::ModelConfig cfg = ol::SimulationTestAccess::impl(sim).build_config();
    const md::ModuleRegistry reg = turbolbm_m17b::registry_with();
    const md::ActiveSet active = md::resolve(reg, cfg);
    const md::ModelRegistry mreg = md::build_registry(active, cfg);
    const md::BlockGeometry& block = mreg.fields.block();
    const std::size_t width = md::elem_bytes(mreg.celltypes.elem());
    REQUIRE(block.owned[0] == 24u);
    REQUIRE(block.owned[1] == 16u);
    REQUIRE(block.owned[2] == 8u);
    const auto words_with = [&](int wi, int wj, int wk) {
        std::vector<std::byte> w(static_cast<std::size_t>(block.cells_padded()) * width);
        for (std::uint32_t k = 0; k < 8; ++k)
            for (std::uint32_t j = 0; j < 16; ++j)
                for (std::uint32_t i = 0; i < 24; ++i) {
                    std::uint32_t v = cells.word[cells.index(i, j, k)];
                    if (static_cast<int>(i) == wi && static_cast<int>(j) == wj && static_cast<int>(k) == wk) v = cells.kind_wall;
                    std::memcpy(w.data() + block.owned_index(i, j, k) * width, &v, width);
                }
        return w;
    };
    const auto check = [&](int wi, int wj, int wk) {
        const std::vector<std::byte> w = words_with(wi, wj, wk);
        const md::FieldBytes no_field = [](std::string_view name) -> std::vector<std::byte> {
            FAIL("check_open_geometry asked for the field " << std::string(name));
            return {};
        };
        const md::FinaliseInput in{reg, active, mreg, cfg, std::span<const std::byte>(w.data(), w.size()), no_field};
        return attempt([&] { md::check_open_geometry(in, std::span<const std::byte>(w.data(), w.size())); });
    };
    check_accepted(check(-1, -1, -1), "the unedited words of the box");
    check_accepted(check(3, 3, 4), "a wall at (3, 3, 4), outside every read set");
    struct Bad {
        int i, j, k;
        const char* what;
    };
    for (const Bad& b : {Bad{2, 0, 4, "layer 2 of the edge cell (0, 0, 4) for the face x-"}, Bad{0, 0, 5, "the neighbour of the edge cell (0, 0, 4) along the wrapped z axis"}}) {
        INFO(b.what);
        const Outcome r = check(b.i, b.j, b.k);
        check_refused(r, "OPEN-11", b.what);
        if (r.thrown) {
            CHECK_MESSAGE(contains(r.message, triple(b.i, b.j, b.k)), "the message does not name the read cell: " << r.message);
            CHECK_MESSAGE(contains(r.message, "edge or corner"), "the message does not name the edge role: " << r.message);
            CHECK_MESSAGE(contains(r.message, triple(0, 0, 4)), "the message does not name the edge cell (0, 0, 4), the first in scan order that reads the cell: " << r.message);
        }
    }
}
