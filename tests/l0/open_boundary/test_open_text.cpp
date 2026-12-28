#include <ostream>

#include <doctest/doctest.h>

#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "assembler/m17b_support.hpp"
#include "model/registry/registry.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm_m17b;

namespace {

struct Row {
    const Lat* lat;
    std::vector<std::string> extra;
};

const std::vector<Row>& rows() {
    static const std::vector<Row> v = {
        {&kD3Q19, {"boundary.pressure"}},
        {&kD2Q9, {"boundary.pressure"}},
        {&kD3Q19, {"boundary.moving_wall", "boundary.equilibrium", "boundary.pressure"}},
    };
    return v;
}

constexpr std::size_t kRows = 3;

const std::uint64_t kFrozen[kRows] = {0x59b0e6c3b7e66ec6ull, 0x4e98548ea7a14b00ull, 0x870b70c316b5cfc7ull};

using turbolbm::test::hex;

}

TEST_CASE("configuration without the module: program text byte for byte as before the package") {
    const md::ModuleRegistry reg = registry_with();
    for (std::size_t i = 0; i < rows().size(); ++i) {
        const Row& r = rows()[i];
        INFO("row " << i << ": " << std::string(r.lat->module) << " + " << r.extra.size() << " boundary modules");
        const md::ProgramSource ps = md::assemble(reg, config(*r.lat, "streaming.inplace", md::WallMode::one_step, r.extra));
        const std::uint64_t h = fnv1a64(ps.text);
        INFO("hash " << hex(h));
        CHECK(h == kFrozen[i]);
    }
}

TEST_CASE("the module adds the cell-type group `open` of width 1 and nothing else changes in the bit map") {
    const md::ModuleRegistry reg = registry_with();
    for (const Lat* lat : {&kD3Q19, &kD2Q9}) {
        INFO(std::string(lat->module));
        const md::ModelConfig without = config(*lat, "streaming.inplace", md::WallMode::one_step, {});
        md::ModelConfig with = config(*lat, "streaming.inplace", md::WallMode::one_step, {"boundary.open"});
        const md::ModelRegistry a = md::build_registry(md::resolve(reg, without.modules), without);
        const md::ModelRegistry b = md::build_registry(md::resolve(reg, with.modules), with);
        const md::BitGroup* open = b.celltypes.find("open");
        REQUIRE(open != nullptr);
        CHECK(open->width == 1u);
        CHECK(open->module == "boundary.open");
        CHECK(a.celltypes.find("open") == nullptr);
        CHECK(b.celltypes.bits_used() == a.celltypes.bits_used() + 1u);
        CHECK(b.celltypes.elem() == md::Elem::u8);
        for (const md::BitGroup& g : a.celltypes.groups()) {
            const md::BitGroup* h = b.celltypes.find(g.name);
            REQUIRE(h != nullptr);
            CHECK(h->width == g.width);
            CHECK(h->values == g.values);
        }
        const md::BitGroup* kind = b.celltypes.find("kind");
        REQUIRE(kind != nullptr);
        CHECK(kind->values == a.celltypes.find("kind")->values);
    }
}
