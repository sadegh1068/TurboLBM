#include <doctest/doctest.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "bodies/bodies_rig.hpp"
#include "sim/core/fields.hpp"

namespace {

using namespace turbolbm_m311a;

constexpr U3 kGlobal{24, 16, 1};

float float_at(const std::vector<std::byte>& b, std::size_t index) {
    float f;
    std::memcpy(&f, b.data() + index * sizeof(float), sizeof(float));
    return f;
}
void set_float(std::vector<std::byte>& b, std::size_t index, float f) { std::memcpy(b.data() + index * sizeof(float), &f, sizeof(float)); }

template <class F>
bool invalid_argument(F&& fn, std::string& what) {
    try {
        fn();
    } catch (const turbolbm::Error& e) {
        what = e.what();
        return e.kind() == turbolbm::ErrorKind::InvalidArgument;
    }
    return false;
}

bool has(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

struct Rig {
    m24::Case c;
    md::ModelConfig cfg;
    std::unique_ptr<m24::Single> s;
    std::vector<std::uint64_t> list;
    std::size_t N = 0, body_cell = 0, stationary_cell = 0, fluid_cell = 0;

    explicit Rig(bool with_body) {
        c.lattice = "d2q9";
        c.global = kGlobal;
        c.periodic = {true, true, true};
        N = c.cells();
        cfg = body_config("d2q9", kGlobal);
        if (!with_body) cfg.modules.erase(std::find(cfg.modules.begin(), cfg.modules.end(), "body.moving"));
        s = std::make_unique<m24::Single>(cfg);
        const Codes codes = codes_of(s->built.registry);

        const std::vector<std::uint8_t> ball = ball_mask(c, 12.0, 8.0, 0.0, 3.5);
        list = body_cell_list(c, ball);
        REQUIRE(list.size() >= 8);
        body_cell = static_cast<std::size_t>(list.front());
        stationary_cell = c.index(3, 3, 0);
        fluid_cell = c.index(20, 12, 0);
        REQUIRE(ball[stationary_cell] == 0);
        REQUIRE(ball[fluid_cell] == 0);
        std::vector<std::uint8_t> mask = ball;
        mask[stationary_cell] = 1;

        s->drv.write_field("celltype", celltype_bytes(codes, mask));
        s->drv.write_field("rho", turbolbm_m09b::bytes_of(std::vector<float>(N, 1.0f)));
        s->drv.write_field("u", turbolbm_m09b::bytes_of(std::vector<float>(2 * N, 0.0f)));
        if (with_body) s->drv.set_sparse_list("body_cells", list, id_payload(list.size()));
        s->drv.setup();
        s->drv.run(3, "lean");
    }
};

}

TEST_CASE("edit refused: u at a cell of a moving body is refused naming body_velocity; stationary moving-wall cell and a model without the pass accept") {
    SUBCASE("a body cell: refused, nothing written") {
        Rig r(true);
        sm::FieldAccess fa(r.s->drv, r.s->built);
        const sm::HostArray base = fa.host("u");
        CHECK(fa.edit_kind("u", true) == sm::EditKind::input_cells);
        const std::vector<std::byte> before = r.s->drv.read_field("u");

        sm::HostArray edited = base;
        set_float(edited.bytes, 0 * r.N + r.body_cell, 0.02f);
        CHECK(edited.bytes != base.bytes);
        std::string what;
        CHECK(invalid_argument([&] { fa.upload("u", base, edited, true); }, what));
        CHECK_MESSAGE(has(what, "body_velocity"), what);
        CHECK_MESSAGE(has(what, "ARCH-35"), what);
        CHECK_MESSAGE(has(what, "IO-6"), what);
        CHECK(r.s->drv.read_field("u") == before);

        sm::HostArray both = edited;
        set_float(both.bytes, 0 * r.N + r.stationary_cell, 0.03f);
        what.clear();
        CHECK(invalid_argument([&] { fa.upload("u", base, both, true); }, what));
        CHECK_MESSAGE(has(what, "body_velocity"), what);
        CHECK(r.s->drv.read_field("u") == before);

        for (const std::uint64_t n : r.list) {
            sm::HostArray one = base;
            set_float(one.bytes, 1 * r.N + static_cast<std::size_t>(n), 0.02f);
            what.clear();
            CHECK(invalid_argument([&] { fa.upload("u", base, one, true); }, what));
        }
        CHECK(r.s->drv.read_field("u") == before);

        CHECK_NOTHROW(fa.upload("u", base, base, true));
        CHECK(r.s->drv.read_field("u") == before);
    }
    SUBCASE("a stationary moving-wall cell that is not in body_cells: accepted, the value is read back") {
        Rig r(true);
        sm::FieldAccess fa(r.s->drv, r.s->built);
        const sm::HostArray base = fa.host("u");
        sm::HostArray edited = base;
        set_float(edited.bytes, 0 * r.N + r.stationary_cell, 0.02f);
        CHECK_NOTHROW(fa.upload("u", base, edited, true));
        const sm::HostArray back = fa.host("u");
        CHECK(float_at(back.bytes, 0 * r.N + r.stationary_cell) == 0.02f);
        CHECK(float_at(back.bytes, 0 * r.N + r.body_cell) == float_at(base.bytes, 0 * r.N + r.body_cell));
    }
    SUBCASE("a fluid cell: refused as before (u is an output there), without the body pass in the message") {
        Rig r(true);
        sm::FieldAccess fa(r.s->drv, r.s->built);
        const sm::HostArray base = fa.host("u");
        const std::vector<std::byte> before = r.s->drv.read_field("u");
        sm::HostArray edited = base;
        set_float(edited.bytes, 0 * r.N + r.fluid_cell, 0.01f);
        std::string what;
        CHECK(invalid_argument([&] { fa.upload("u", base, edited, true); }, what));
        CHECK_MESSAGE(has(what, "ARCH-25"), what);
        CHECK_MESSAGE(!has(what, "body_velocity"), what);
        CHECK_MESSAGE(!has(what, "IO-6"), what);
        CHECK(r.s->drv.read_field("u") == before);
    }
    SUBCASE("negative control: without body.moving the same cell, a moving-wall cell, is accepted") {
        Rig r(false);
        sm::FieldAccess fa(r.s->drv, r.s->built);
        const sm::HostArray base = fa.host("u");
        sm::HostArray edited = base;
        set_float(edited.bytes, 0 * r.N + r.body_cell, 0.02f);
        CHECK_NOTHROW(fa.upload("u", base, edited, true));
        CHECK(float_at(fa.host("u").bytes, 0 * r.N + r.body_cell) == 0.02f);
    }
}
