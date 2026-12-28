#include <doctest/doctest.h>

#include "support.hpp"

using namespace turbolbm::model;
using namespace turbolbm_test;

namespace {

FieldSpec spec(const std::string& name, Elem e, FieldKind k, std::uint32_t comps = 1, std::uint32_t copies = 1,
               const std::string& module = "m") {
    FieldSpec s;
    s.name = name;
    s.elem = e;
    s.kind = k;
    s.components = comps;
    s.copies = copies;
    s.module = module;
    return s;
}

FieldRegistry plain_flow(const BlockGeometry& g, std::uint32_t q, std::uint32_t d, Elem storage,
                         std::uint32_t copies) {
    FieldRegistry r(g);
    r.add(spec("celltype", Elem::u8, FieldKind::scalar));
    r.add(spec("f", storage, FieldKind::ddf, q, copies));
    r.add(spec("rho", Elem::f32, FieldKind::scalar));
    r.add(spec("u", Elem::f32, FieldKind::vector, d));
    return r;
}

const BlockGeometry k16{{16, 16, 16}, {false, false, false}, 0};

struct Model {
    ModuleRegistry modules;
    ModelConfig cfg;
    ActiveSet active;

    Model(Elem storage, const std::string& generator, const BlockGeometry& block = k16) {
        Module lat;
        lat.name = "lattice.d3q19";
        lat.provides = {"velocity:f", "moments:f", "equilibrium:f"};
        SetDecl s;
        s.name = "f";
        s.lattice = "d3q19";
        s.elem = Elem::f32;
        lat.sets.push_back(s);
        modules.add(std::move(lat));

        Module str;
        str.name = "streaming.inplace";
        BitGroupDecl wa;
        wa.name = "wall_adjacent";
        wa.width = 1;
        wa.values = {"clear", "set"};
        str.celltypes.push_back(wa);
        modules.add(std::move(str));

        Module bw;
        bw.name = "boundary.wall";
        BitGroupDecl kind;
        kind.name = "kind";
        kind.width = 3;
        kind.values = {"fluid", "wall", "moving_wall", "equilibrium", "pressure"};
        kind.wall_like = kind.not_updated = {"wall", "moving_wall", "pressure"};
        bw.celltypes.push_back(kind);
        modules.add(std::move(bw));

        cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall"};
        cfg.storage["f"] = storage;
        cfg.streaming["f"] = generator;
        cfg.block = block;
        active = resolve(modules, cfg.modules);
    }
};

}

TEST_CASE("elem_bytes") {
    CHECK(elem_bytes(Elem::f32) == 4);
    CHECK(elem_bytes(Elem::f16s) == 2);
    CHECK(elem_bytes(Elem::f16c) == 2);
    CHECK(elem_bytes(Elem::f64) == 8);
    CHECK(elem_bytes(Elem::u8) == 1);
    CHECK(elem_bytes(Elem::u16) == 2);
    CHECK(elem_bytes(Elem::u32) == 4);
    CHECK(elem_bytes(Elem::i32) == 4);
    CHECK(elem_bytes(Elem::i64) == 8);
}

TEST_CASE("buffer sizes and field kinds") {
    FieldRegistry r(BlockGeometry{{6, 5, 4}, {true, false, false}, 1});
    r.add(spec("f", Elem::f16s, FieldKind::ddf, 19, 2));
    r.add(spec("u", Elem::f32, FieldKind::vector, 3));
    CHECK(r.buffer_bytes("f") == 2ull * 19 * 160);
    CHECK(r.buffer_bytes("u") == 4ull * 3 * 160);
    CHECK(r.bytes_per_cell() == 2ull * 19 * 2 + 12);
    CHECK(r.footprint_bytes() == r.bytes_per_cell() * 160);
    CHECK(r.block().cells_padded() == 160);
    REQUIRE(r.find("u") != nullptr);
    CHECK(r.find("u")->components == 3);
    CHECK(r.find("nope") == nullptr);
    REQUIRE(r.fields().size() == 2);
    CHECK(r.fields()[0].name == "f");
    CHECK(r.fields()[1].name == "u");

    SUBCASE("lagrangian is accepted (records particles:<attr> built from a [[lagrangian]] entry: tests/l0/particles_storage); it has no per-cell bytes") {
        const std::uint64_t per_cell = r.bytes_per_cell();
        CHECK_NOTHROW(r.add(spec("p", Elem::f32, FieldKind::lagrangian)));
        REQUIRE(r.find("p") != nullptr);
        CHECK(r.find("p")->kind == FieldKind::lagrangian);
        CHECK(r.bytes_per_cell() == per_cell);
    }
}

TEST_CASE("bytes per cell") {
    CHECK(plain_flow(k16, 19, 3, Elem::f16s, 1).bytes_per_cell() == 55);
    CHECK(plain_flow(k16, 19, 3, Elem::f32, 1).bytes_per_cell() == 93);
    CHECK(plain_flow(k16, 19, 3, Elem::f32, 2).bytes_per_cell() == 169);
    CHECK(plain_flow(k16, 19, 3, Elem::f16s, 2).bytes_per_cell() == 93);

    struct Case { Elem storage; const char* generator; std::uint64_t bytes; };
    const Case cases[] = {{Elem::f16s, "streaming.inplace", 55},
                          {Elem::f32, "streaming.inplace", 93},
                          {Elem::f32, "streaming.two_array", 169},
                          {Elem::f16s, "streaming.two_array", 93}};
    for (const Case& c : cases) {
        Model m(c.storage, c.generator);
        const ModelRegistry reg = build_registry(m.active, m.cfg);
        CHECK(reg.fields.bytes_per_cell() == c.bytes);
        CHECK(reg.fields.footprint_bytes() == c.bytes * 4096);
    }
}

TEST_CASE("copies from the enabled streaming module without an override") {
    Model m(Elem::f32, "streaming.inplace");
    m.cfg.streaming.clear();
    Module ta;
    ta.name = "streaming.two_array";
    ta.generator = "streaming.two_array";
    ta.provides = {"store:f"};
    m.modules.add(std::move(ta));
    m.cfg.modules = {"lattice.d3q19", "streaming.two_array", "boundary.wall"};
    m.active = resolve(m.modules, m.cfg.modules);
    const ModelRegistry reg = build_registry(m.active, m.cfg);
    CHECK(reg.fields.find("f")->copies == 2);
    CHECK(reg.fields.bytes_per_cell() == 169);
    m.cfg.streaming["f"] = "streaming.inplace";
    CHECK(build_registry(m.active, m.cfg).fields.find("f")->copies == 1);
}

TEST_CASE("build_registry copies the field attributes of FieldDecl") {
    Model m(Elem::f32, "streaming.inplace");
    Module th;
    th.name = "thermal.extra";
    FieldDecl fd;
    fd.name = "T";
    fd.mirror = Mirror::mirrored;
    fd.halo = HaloMode::sum;
    fd.halo_width = 2;
    fd.halo_shape = HaloShape::full;
    fd.persistence = Persistence::scratch;
    th.fields.push_back(fd);
    m.modules.add(std::move(th));
    m.cfg.modules.push_back("thermal.extra");
    m.active = resolve(m.modules, m.cfg.modules);
    const ModelRegistry reg = build_registry(m.active, m.cfg);
    const FieldSpec* T = reg.fields.find("T");
    REQUIRE(T != nullptr);
    CHECK(T->mirror == Mirror::mirrored);
    CHECK(T->halo == HaloMode::sum);
    CHECK(T->halo_width == 2);
    CHECK(T->halo_shape == HaloShape::full);
    CHECK(T->persistence == Persistence::scratch);
}

TEST_CASE("sizes on another block") {
    FieldRegistry r = plain_flow(k16, 19, 3, Elem::f32, 1);
    const BlockGeometry other{{6, 5, 4}, {true, false, false}, 1};
    CHECK(r.buffer_bytes("f", other) == 4ull * 19 * 160);
    CHECK(r.buffer_bytes("f", k16) == r.buffer_bytes("f"));
    CHECK(r.footprint_bytes(other) == 93ull * 160);
    CHECK(r.footprint_bytes(k16) == r.footprint_bytes());
}

TEST_CASE("footprint equals formula") {
    struct Lat { std::uint32_t q, d; };
    for (const Lat l : {Lat{9, 2}, Lat{15, 3}, Lat{19, 3}, Lat{27, 3}}) {
        const BlockGeometry g = (l.d == 2) ? BlockGeometry{{32, 32, 1}, {false, false, false}, 0} : k16;
        const std::uint64_t cells = g.cells_padded();
        CHECK(plain_flow(g, l.q, l.d, Elem::f16s, 1).bytes_per_cell() == 2ull * l.q + 4ull * l.d + 5);
        CHECK(plain_flow(g, l.q, l.d, Elem::f32, 1).bytes_per_cell() == 4ull * l.q + 4ull * l.d + 5);
        CHECK(plain_flow(g, l.q, l.d, Elem::f16s, 1).footprint_bytes() == (2ull * l.q + 4ull * l.d + 5) * cells);
        CHECK(plain_flow(g, l.q, l.d, Elem::f32, 1).footprint_bytes() == (4ull * l.q + 4ull * l.d + 5) * cells);
    }
}

TEST_CASE("refused before allocation") {
    const BlockGeometry g{{256, 256, 256}, {false, false, false}, 0};
    const FieldRegistry r = plain_flow(g, 19, 3, Elem::f32, 1);
    CHECK(r.footprint_bytes() == 1560281088ull);

    CHECK_NOTHROW(r.check_fits(1560281088ull));
    CHECK_NOTHROW(r.check_fits(8ull << 30));
    try {
        r.check_fits(1560281087ull);
        FAIL("expected turbolbm::Error");
    } catch (const turbolbm::Error& e) {
        CHECK(e.kind() == turbolbm::ErrorKind::Configuration);
        CHECK(contains(e.what(), "1560281088"));
        CHECK(contains(e.what(), "1560281087"));
    }

    SUBCASE("a single buffer above max_alloc is refused, naming the field") {
        CHECK(r.buffer_bytes("f") == 1275068416ull);
        CHECK_NOTHROW(r.check_fits(8ull << 30, 1275068416ull));
        CHECK_NOTHROW(r.check_fits(8ull << 30, 0));
        try {
            r.check_fits(8ull << 30, 1275068415ull);
            FAIL("expected turbolbm::Error");
        } catch (const turbolbm::Error& e) {
            CHECK(e.kind() == turbolbm::ErrorKind::Configuration);
            CHECK(contains(e.what(), "'f'"));
            CHECK(contains(e.what(), "1275068416"));
        }
    }
    SUBCASE("the offending field is named when it is not called f") {
        FieldRegistry named(g);
        named.add(spec("celltype", Elem::u8, FieldKind::scalar));
        named.add(spec("population_main", Elem::f32, FieldKind::ddf, 19));
        try {
            named.check_fits(8ull << 30, 1275068415ull);
            FAIL("expected turbolbm::Error");
        } catch (const turbolbm::Error& e) {
            CHECK(contains(e.what(), "population_main"));
        }
    }
}

TEST_CASE("memory report") {
    FieldRegistry r = plain_flow(k16, 19, 3, Elem::f32, 1);
    const CelltypeLayout lay = allocate(plain_flow_requests());
    const MemoryReport rep = r.report(lay);

    REQUIRE(rep.rows.size() == 4);
    CHECK(rep.rows[0].name == "celltype");
    CHECK(rep.rows[1].name == "f");
    CHECK(rep.rows[1].components == 19);
    CHECK(rep.rows[1].elem == Elem::f32);
    CHECK(rep.rows[1].bytes_per_cell == 76);
    CHECK(rep.rows[1].bytes == 76ull * 4096);
    CHECK(rep.rows[3].components == 3);
    CHECK(rep.rows[3].bytes_per_cell == 12);

    std::uint64_t sum = 0;
    for (const FieldRow& row : rep.rows) sum += row.bytes;
    CHECK(rep.bytes == sum);
    CHECK(rep.bytes == r.footprint_bytes());
    CHECK(rep.bytes_per_cell == 93);
    CHECK(rep.cells_padded == 4096);
    CHECK_FALSE(rep.index64);
    CHECK(rep.celltype_bits == 7);
    CHECK(rep.celltype_field_bits == 8);

    const std::string text = rep.text();
    for (const char* name : {"celltype", "f", "rho", "u"}) CHECK(contains("\n" + text, "\n" + std::string(name) + " "));
    CHECK(contains(text, std::to_string(rep.bytes)));

    SUBCASE("a 64-bit index is reported") {
        const FieldRegistry big = plain_flow(BlockGeometry{{65536, 65536, 1}, {false, false, false}, 0}, 9, 2,
                                             Elem::f16s, 1);
        CHECK(big.report(lay).index64);
    }
    SUBCASE("duplicate field name is E_CONFLICT") {
        const AssemblyError e = expect_assembly_error([&] { r.add(spec("rho", Elem::f32, FieldKind::scalar, 1, 1, "other")); });
        CHECK(e.code() == ErrorCode::E_CONFLICT);
        CHECK(contains(e.what(), "rho"));
        CHECK(r.fields().size() == 4);
    }
}

TEST_CASE("build_registry: fields, bit map and kinds of the A.1 model") {
    Model m(Elem::f32, "streaming.inplace");
    const ModelRegistry reg = build_registry(m.active, m.cfg);

    REQUIRE(reg.fields.fields().size() == 4);
    CHECK(reg.fields.fields()[0].name == "celltype");
    CHECK(reg.fields.fields()[1].name == "f");
    CHECK(reg.fields.fields()[2].name == "rho");
    CHECK(reg.fields.fields()[3].name == "u");
    CHECK(reg.fields.fields()[0].elem == Elem::u8);
    CHECK(reg.fields.fields()[1].kind == FieldKind::ddf);
    CHECK(reg.fields.fields()[1].components == 19);
    CHECK(reg.fields.fields()[1].copies == 1);
    CHECK(reg.fields.fields()[3].kind == FieldKind::vector);
    CHECK(reg.fields.fields()[3].components == 3);

    CHECK(reg.celltypes.bits_used() == 6);
    CHECK(reg.celltypes.elem() == Elem::u8);
    REQUIRE(reg.celltypes.find("user") != nullptr);
    CHECK(reg.celltypes.find("user")->width == 2);
    CHECK(reg.celltypes.find("moving_adjacent") == nullptr);

    REQUIRE(reg.kinds.size() == 1);
    CHECK(reg.kinds[0].set == "f");
    REQUIRE(reg.kinds[0].wall_like.size() == 3);
    REQUIRE(reg.kinds[0].skipped.size() == 3);
    for (const CellCondition& c : reg.kinds[0].wall_like) CHECK(c.group == "kind");
    const CelltypeLayout& lay = reg.celltypes;
    const std::uint32_t kind = lay.find("kind")->mask();
    for (std::uint32_t word = 0; word < 64; ++word) {
        const std::uint32_t code = word & kind;
        const bool wall = (code == 1 || code == 2 || code == 4);
        CHECK(is_wall_like(reg.kinds[0], lay, word) == wall);
        CHECK(is_updated(reg.kinds[0], lay, word) == !wall);
    }

    SUBCASE("two_array doubles the copies") {
        Model m2(Elem::f32, "streaming.two_array");
        const ModelRegistry r2 = build_registry(m2.active, m2.cfg);
        CHECK(r2.fields.find("f")->copies == 2);
    }
    SUBCASE("storage f16s sets the population element") {
        Model m3(Elem::f16s, "streaming.inplace");
        const ModelRegistry r3 = build_registry(m3.active, m3.cfg);
        CHECK(r3.fields.find("f")->elem == Elem::f16s);
        CHECK(r3.fields.find("rho")->elem == Elem::f32);
    }
    SUBCASE("a module [[field]] is added after the built-ins") {
        Module th;
        th.name = "thermal.extra";
        FieldDecl fd;
        fd.name = "T";
        fd.element = Elem::f32;
        fd.kind = FieldKind::scalar;
        th.fields.push_back(fd);
        m.modules.add(std::move(th));
        m.cfg.modules.push_back("thermal.extra");
        m.active = resolve(m.modules, m.cfg.modules);
        const ModelRegistry r4 = build_registry(m.active, m.cfg);
        REQUIRE(r4.fields.fields().size() == 5);
        CHECK(r4.fields.fields()[4].name == "T");
        CHECK(r4.fields.fields()[4].module == "thermal.extra");
        CHECK(r4.fields.bytes_per_cell() == 93 + 4);
    }
}

TEST_CASE("build_registry: wall-like and not-updated lists are checked") {
    SUBCASE("a wall-like value missing from not_updated is E_MANIFEST") {
        Model m(Elem::f32, "streaming.inplace");
        Module bad;
        bad.name = "boundary.bad";
        BitGroupDecl g;
        g.name = "kind2";
        g.width = 2;
        g.values = {"fluid", "wall", "slip"};
        g.wall_like = {"wall", "slip"};
        g.not_updated = {"wall"};
        bad.celltypes.push_back(g);
        m.modules.add(std::move(bad));
        m.cfg.modules.push_back("boundary.bad");
        m.active = resolve(m.modules, m.cfg.modules);
        const AssemblyError e = expect_assembly_error([&] { build_registry(m.active, m.cfg); });
        CHECK(e.code() == ErrorCode::E_MANIFEST);
        CHECK(e.module() == "boundary.bad");
    }
    SUBCASE("a list entry that is not a value of the group is E_MANIFEST") {
        Model m(Elem::f32, "streaming.inplace");
        Module bad;
        bad.name = "boundary.bad";
        BitGroupDecl g;
        g.name = "kind2";
        g.width = 2;
        g.values = {"fluid", "wall"};
        g.wall_like = {"wall"};
        g.not_updated = {"wall", "missing"};
        bad.celltypes.push_back(g);
        m.modules.add(std::move(bad));
        m.cfg.modules.push_back("boundary.bad");
        m.active = resolve(m.modules, m.cfg.modules);
        const AssemblyError e = expect_assembly_error([&] { build_registry(m.active, m.cfg); });
        CHECK(e.code() == ErrorCode::E_MANIFEST);
        CHECK(e.module() == "boundary.bad");
    }
}
