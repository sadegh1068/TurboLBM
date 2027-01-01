#include <algorithm>
#include <regex>
#include <set>

#include "case_rig.hpp"

using namespace turbolbm_case;
using turbolbm_api::bytes;
using turbolbm_api::floats;
using turbolbm_api::H5;
using turbolbm_api::out_dir;
using turbolbm_api::same_bytes;
using turbolbm_api::vtkhdf_files;

namespace {

ol::Options api_options(std::array<std::uint32_t, 3> shape, const char* lattice, double nu) {
    ol::Options o = turbolbm_api::opts(shape, lattice, nu);
    return o;
}

bool same_floats(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0; }

bool same_rows(const std::vector<std::array<double, 7>>& a, const std::vector<std::array<double, 7>>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(a[i].data(), b[i].data(), sizeof(double) * 7) != 0) return false;
    return true;
}

struct ApiCase {
    ol::Simulation sim;
    ol::Body ball;
    explicit ApiCase(const fs::path& root, double nu = 0.1, bool with_init = true) : sim(api_options({16, 12, 10}, "D3Q19", nu)) {
        sim.add_body_force({2e-5, 0.0, 0.0});
        sim.boundary("y-", turbolbm_api::fc_wall());
        sim.boundary("y+", turbolbm_api::fc_wall());
        sim.boundary("z-", turbolbm_api::fc_wall());
        ball = sim.geometry_add(turbolbm_api::sphere({6.0, 6.0, 5.0}, 2.5), "wall", {}, true);
        if (with_init) sim.init("u", "U*(1-(y/H)**2)*0.1, 0, 0", {{"U", 0.2}, {"H", 12.0}}, false);
        sim.boundary("x-", turbolbm_api::fc_vel("VelocityInlet", {0.02, 0.0, 0.0}));
        sim.boundary("z+", turbolbm_api::fc_vel("MovingWall", {0.05, 0.0, 0.0}));
        sim.boundary("x+", turbolbm_api::fc_pressure(1.0));
        sim.diagnostic_force("drag", ball, 5);
        sim.output_fields(u8(root / "out"), {"rho", "u"}, 20);
        sim.checkpoint(root / "ckpt", 40, 2);
    }
};

}

TEST_CASE("case equals API (cavity32)" * doctest::skip(turbolbm_test::no_cpu())) {
    const fs::path d = out_dir("arch26_cavity32");
    fs::copy_file(data_dir() / "cavity32.toml", d / "cavity32.toml");
    auto loaded = cs::load_case(d / "cavity32.toml");
    CHECK(loaded.second.steps == 200);
    CHECK(loaded.second.case_file == fs::absolute(d / "cavity32.toml"));
    loaded.first.run(loaded.second.steps);

    ol::Simulation api(api_options({34, 34, 1}, "D2Q9", 0.032));
    for (const char* f : {"x-", "x+", "y-"}) api.boundary(f, turbolbm_api::fc_wall());
    api.boundary("y+", turbolbm_api::fc_vel("MovingWall", {0.1, 0.0, 0.0}));
    api.run(200);

    const std::vector<std::byte> a = loaded.first.field_host("u").bytes, b = api.field_host("u").bytes;
    CHECK(loaded.first.time() == 200);
    CHECK_MESSAGE(same_bytes(a, b), "u differs: " << turbolbm_api::count_diff(a, b) << " bytes, first " << turbolbm_api::first_diff(a, b));
    const std::vector<float> uf = floats(a);
    CHECK(std::any_of(uf.begin(), uf.end(), [](float x) { return x != 0.0f; }));

    ol::Simulation other(api_options({34, 34, 1}, "D2Q9", 0.032));
    for (const char* f : {"x-", "x+", "y-"}) other.boundary(f, turbolbm_api::fc_wall());
    other.boundary("y+", turbolbm_api::fc_vel("MovingWall", {0.09, 0.0, 0.0}));
    other.run(200);
    CHECK_FALSE(same_bytes(a, other.field_host("u").bytes));
}

TEST_CASE("case equals API" * doctest::skip(turbolbm_test::no_cpu())) {
    const fs::path d = out_dir("arch26_case_equals_api");
    fs::create_directories(d / "A");
    fs::copy_file(data_dir() / "case_vs_api.toml", d / "A" / "case.toml");
    auto loaded = cs::load_case(d / "A" / "case.toml");
    REQUIRE(loaded.second.steps == 40);
    ol::Simulation& A = loaded.first;
    A.run(loaded.second.steps);

    ApiCase b(d / "B");
    b.sim.run(40);
    ol::Simulation& B = b.sim;

    const std::map<std::uint64_t, fs::path> fa = vtkhdf_files(d / "A" / "out"), fb = vtkhdf_files(d / "B" / "out");
    REQUIRE(fa.size() == 2);
    REQUIRE(fb.size() == 2);
    CHECK(turbolbm_api::ckpt_steps(d / "A" / "ckpt") == std::vector<std::uint64_t>{40});
    CHECK(turbolbm_api::ckpt_steps(d / "B" / "ckpt") == std::vector<std::uint64_t>{40});

    for (const char* f : {"u", "rho"}) {
        const std::vector<std::byte> x = A.field_host(f).bytes, y = B.field_host(f).bytes;
        CHECK_MESSAGE(same_bytes(x, y), "field " << f << " differs: " << turbolbm_api::count_diff(x, y) << " bytes, first " << turbolbm_api::first_diff(x, y));
    }
    const std::vector<float> u = floats(A.field_host("u").bytes);
    CHECK(std::any_of(u.begin(), u.end(), [](float x) { return x != 0.0f; }));

    const auto rows_a = A.diagnostic_values("drag"), rows_b = B.diagnostic_values("drag");
    CHECK(rows_a.size() == 8);
    CHECK_MESSAGE(same_rows(rows_a, rows_b), "the force series differ");
    CHECK(std::any_of(rows_a.begin(), rows_a.end(), [](const std::array<double, 7>& r) { return r[1] != 0.0; }));

    for (const auto& [step, pa] : fa) {
        REQUIRE_MESSAGE(fb.count(step) == 1, "no output of step " << step << " in the API run");
        const H5 ha(pa), hb(fb.at(step));
        for (const char* f : {"rho", "u"}) {
            const std::string ds = std::string("/VTKHDF/PointData/") + f;
            CHECK_MESSAGE(same_floats(ha.floats(ds), hb.floats(ds)), "output " << f << " of step " << step << " differs");
        }
    }

    ol::Simulation ra = ol::Simulation::restart(d / "A" / "ckpt"), rb = ol::Simulation::restart(d / "B" / "ckpt");
    CHECK(ra.time() == 40);
    CHECK(same_bytes(ra.field_host("u").bytes, rb.field_host("u").bytes));
    CHECK(same_bytes(ra.field_host("u").bytes, A.field_host("u").bytes));

    {
        ApiCase c(d / "C", 0.1, false);
        c.sim.run(40);
        CHECK_FALSE(same_bytes(c.sim.field_host("u").bytes, A.field_host("u").bytes));
    }
    {
        ApiCase c(d / "D", 0.11, true);
        c.sim.run(40);
        CHECK_FALSE(same_bytes(c.sim.field_host("u").bytes, A.field_host("u").bytes));
    }
}

TEST_CASE("device override and unreadable file") {
    const fs::path d = out_dir("arch26_device_override");
    std::string text = read_text(data_dir() / "cavity32.toml");
    text = replace_all(text, "devices = \"cpu\"", "devices = \"nonexistent_device\"");
    write_text(d / "case.toml", text);
    const Thrown refused = catch_error([&] { auto l = cs::load_case(d / "case.toml"); l.first.run(1); });
    CHECK(refused.thrown);
    auto l = cs::load_case(d / "case.toml", turbolbm_test::test_devices());
    l.first.run(1);
    CHECK(l.first.time() == 1);

    const Thrown missing = catch_error([&] { (void)cs::load_case(d / "no_such_file.toml"); });
    REQUIRE(missing.thrown);
    CHECK(missing.kind == turbolbm::ErrorKind::Io);
    CHECK(has(missing.message, "no_such_file.toml"));
}

namespace {

struct KeyLine {
    std::size_t line = 0;
    bool header = false;
    std::string schema_key;
    std::string ctx;
    std::string key;
    std::string value;
};

std::string normalise(const std::string& p) { return std::regex_replace(p, std::regex(R"(^(geometry|fill)(\.with)+$)"), "$1.with"); }

std::vector<KeyLine> walk(const std::vector<std::string>& lines, std::vector<std::pair<std::size_t, std::string>>* tops = nullptr) {
    static const std::regex head(R"(^\s*\[\[?([A-Za-z0-9_.]+)\]\]?\s*$)");
    static const std::regex keyl(R"(^\s*([A-Za-z0-9_]+)\s*=\s*(.*?)\s*$)");
    std::vector<KeyLine> v;
    std::string ctx;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const std::string& l = lines[i];
        std::smatch m;
        if (std::regex_match(l, m, head)) {
            const std::string full = m[1].str();
            const std::size_t dot = full.rfind('.');
            if (dot == std::string::npos) {
                if (tops) tops->push_back({i, full});
                ctx = full;
                continue;
            }
            KeyLine k;
            k.line = i;
            k.header = true;
            k.ctx = normalise(full.substr(0, dot));
            k.key = full.substr(dot + 1);
            k.schema_key = k.ctx + "." + k.key;
            v.push_back(k);
            ctx = normalise(full);
            if (full.rfind("geometry.with", 0) == 0) ctx = "geometry.with";
            if (full.rfind("fill.with", 0) == 0) ctx = "fill.with";
            continue;
        }
        if (std::regex_match(l, m, keyl)) {
            if (ctx == "init.constants") continue;
            KeyLine k;
            k.line = i;
            k.ctx = ctx;
            k.key = m[1].str();
            k.value = m[2].str();
            k.schema_key = ctx + "." + k.key;
            v.push_back(k);
        }
    }
    return v;
}

std::string all_keys_text() {
    std::string t = read_text(data_dir() / "all_keys.toml");
    t = replace_all(t, "\r", "");
    const std::string mod = (fs::path(TURBOLBM_SOURCE_DIR) / "modules").generic_string();
#if !TURBOLBM_GRAPHICS
    {
        const std::size_t a = t.find("[[output]]\nkind = \"Images\"");
        const std::size_t b = t.find("[[output]]\npath = \"out2\"");
        if (a != std::string::npos && b != std::string::npos && a < b) t.erase(a, b - a);
    }
#endif
    return replace_all(t, "@MODULES@", mod);
}

[[maybe_unused]] bool image_only_key(const std::string& k) {
    static const std::set<std::string> s = {"output.name", "output.size", "output.mode", "output.scalar", "output.iso", "output.walls", "output.tracers", "output.colour_by", "output.range", "output.depth",
                                            "output.refractive_index", "output.surface_colour", "output.wall_colour", "output.tracer_colour", "output.terminal_colour", "output.sky", "output.cameras",
                                            "output.cameras.name", "output.cameras.position", "output.cameras.look_at", "output.cameras.up", "output.cameras.fov", "output.cameras.near"};
    return s.count(k) != 0;
}
bool reserved_key(const std::string& k) { return k == "output.outline" || k == "output.slices"; }

bool mesh_only_in_schema(const std::string& k) {
    static const std::regex transform_key(R"(^geometry(\.with)?\.transforms\..+$)");
    return std::regex_match(k, transform_key);
}

std::string unit_cube_obj() {
    return "# unit cube of the case tests\n"
           "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n"
           "f 1 4 3\nf 1 3 2\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\nf 4 8 7\nf 4 7 3\nf 1 5 8\nf 1 8 4\nf 2 3 7\nf 2 7 6\n";
}
void write_body(const fs::path& dir) { write_text(dir / "body.obj", unit_cube_obj()); }

Thrown load_text(const fs::path& dir, const std::string& text) {
    write_body(dir);
    write_text(dir / "mut.toml", text);
    return catch_error([&] { (void)cs::load_case(dir / "mut.toml"); });
}

void check_refusal(const Thrown& t, const std::string& what, const std::string& path, std::size_t line = 0, const std::string& extra = {}) {
    INFO(what);
    REQUIRE_MESSAGE(t.thrown, "accepted: " << what);
    CHECK(t.kind == turbolbm::ErrorKind::Configuration);
    CHECK_MESSAGE(has(t.message, "mut.toml"), "message without the file name: " << t.message);
    CHECK_MESSAGE(has(t.message, path), "message without the key path '" << path << "': " << t.message);
    if (line > 0) CHECK_MESSAGE(has(t.message, "line " + std::to_string(line)), "message without 'line " << line << "': " << t.message);
    else CHECK_MESSAGE(has(t.message, "line "), "message without a line: " << t.message);
    if (!extra.empty()) CHECK_MESSAGE(has(t.message, extra), "message without '" << extra << "': " << t.message);
}

}

TEST_CASE("every key") {
    const fs::path d = out_dir("arch26_every_key");
    const std::vector<std::string> lines = split_lines(all_keys_text());
    std::vector<std::pair<std::size_t, std::string>> tops;
    const std::vector<KeyLine> keys = walk(lines, &tops);

    {
        std::set<std::string> in_file, in_schema(cs::schema_keys().begin(), cs::schema_keys().end());
        for (const KeyLine& k : keys) in_file.insert(k.schema_key);
        CHECK(in_schema.size() == cs::schema_keys().size());
        std::string only_file, only_schema;
        for (const std::string& s : in_file)
            if (!in_schema.count(s)) only_file += " " + s;
        for (const std::string& s : in_schema) {
            if (reserved_key(s)) continue;
            if (mesh_only_in_schema(s)) continue;
#if !TURBOLBM_GRAPHICS
            if (image_only_key(s)) continue;
#endif
            if (!in_file.count(s)) only_schema += " " + s;
        }
        CHECK_MESSAGE(only_file.empty(), "keys in the file that the schema does not list:" << only_file);
        CHECK_MESSAGE(only_schema.empty(), "keys of the schema that the file does not set:" << only_schema);
    }
    {
        write_body(d);
        write_text(d / "ok.toml", join_lines(lines));
        auto l = cs::load_case(d / "ok.toml");
        CHECK(l.second.steps == 10);
        CHECK(l.second.case_file == fs::absolute(d / "ok.toml"));
        const cs::CaseRun only = cs::read_case(d / "ok.toml");
        CHECK(only.steps == 10);
    }
    CHECK(keys.size() > 70);

    std::size_t misspelt = 0, mistyped = 0;
    for (const KeyLine& k : keys) {
        {
            std::vector<std::string> m = lines;
            std::string& l = m[k.line];
            l.insert(l.rfind(k.key) + k.key.size(), "x");
            check_refusal(load_text(d, join_lines(m)), "misspelt " + k.schema_key, k.ctx + "." + k.key + "x", k.line + 1);
            ++misspelt;
        }
        if (k.header) continue;
        {
            std::vector<std::string> m = lines;
            m[k.line] = k.key + " = " + (k.value.front() == '"' ? std::string("{ zzz = 1 }") : std::string("\"zzz\""));
            check_refusal(load_text(d, join_lines(m)), "mistyped " + k.schema_key, k.ctx + "." + k.key, k.line + 1);
            ++mistyped;
        }
    }
    CHECK(misspelt == keys.size());
    CHECK(mistyped + static_cast<std::size_t>(std::count_if(keys.begin(), keys.end(), [](const KeyLine& k) { return k.header; })) == keys.size());

    REQUIRE(tops.size() > 5);
    for (const auto& [line, name] : tops) {
        std::vector<std::string> m = lines;
        std::string& l = m[line];
        l.insert(l.rfind(name) + name.size(), "x");
        check_refusal(load_text(d, join_lines(m)), "misspelt table " + name, name + "x", line + 1);
    }
}

TEST_CASE("case file refusals") {
    const fs::path d = out_dir("arch26_refusals");
    const std::string base = join_lines(split_lines(all_keys_text()));
    const auto edit = [&](const std::string& from, const std::string& to) {
        const std::size_t at = base.find(from);
        REQUIRE_MESSAGE(at != std::string::npos, "the data file has no text '" << from << "'");
        std::string t = base;
        t.replace(at, from.size(), to);
        return t;
    };

    struct Missing {
        const char* text;
        const char* path;
        bool optional = false;
        bool last = false;
    };
    const Missing missing[] = {{"shape = [16, 12, 10]\n", "simulation.shape"},
                               {"kind = \"MRT\"\n", "simulation.collision.kind"},
                               {"density = [4.0, 1.0]\n", "simulation.units.density"},
                               {"vector = [1e-5, 0.0, 0.0]\n", "simulation.modules.vector"},
                               {"radius = 2.5\n", "geometry.radius"},
                               {"shape = \"Sphere\"\n", "geometry.shape"},
                               {"field = \"u\"\n", "init.field"},
                               {"expression = \"U*(1-(y/H)**2), 0, 0\"\n", "init.expression"},
                               {"face = \"y-\"\n", "boundary.face"},
                               {"condition = \"Wall\"\n", "boundary.condition"},
                               {"velocity = [0.05, 0.0, 0.0]\n", "boundary.velocity"},
                               {"density = 1.0\n", "boundary.density"},
                               {"body = \"ball\"\n", "diagnostic.body"},
                               {"path = \"out\"\n", "output.path"},
                               {"fields = [\"rho\", \"u\"]\n", "output.fields"},
                               {"path = \"ckpt\"\n", "checkpoint.path"},
                               {"every = 10\n", "checkpoint.every", false, true},
                               {"box = [[0, 0, 0], [8, 8, 4]]\n", "output.box", true},
                               {"stride = 2\n", "output.stride", true},
                               {"keep = 2\n", "checkpoint.keep", true},
                               {"flush = 100\n", "diagnostic.flush", true}};
    for (const Missing& m : missing) {
        std::string t = base;
        const std::string needle(m.text);
        const std::size_t at = m.last ? t.rfind(needle) : t.find(needle);
        REQUIRE_MESSAGE(at != std::string::npos, "the data file has no text '" << needle << "'");
        t.erase(at, needle.size());
        const Thrown r = load_text(d, t);
        if (m.optional) CHECK_MESSAGE(!r.thrown, "the optional key " << m.path << " is required: " << r.message);
        else check_refusal(r, std::string("without ") + m.path, m.path);
    }
    check_refusal(load_text(d, base + "\n[extra]\nx = 1\n"), "unknown table", "extra");
    check_refusal(load_text(d, base + "\n[simulation]\nsteps = 3\n"), "duplicated table simulation", "simulation");
    check_refusal(load_text(d, base + "\n[checkpoint]\npath = \"x\"\nevery = 1\n"), "duplicated table checkpoint", "checkpoint");
    check_refusal(load_text(d, edit("steps = 10\n", "steps = 10\nsteps = 11\n")), "duplicated key", "steps");
    check_refusal(load_text(d, "[[simulation]]\nshape = [4, 4]\n"), "simulation as an array of tables", "simulation");
}

TEST_CASE("value refusals") {
    const fs::path d = out_dir("arch26_value_refusals");
    const std::string base = join_lines(split_lines(all_keys_text()));
    struct Edit {
        const char* name;
        const char* from;
        const char* to;
        const char* path;
        const char* extra;
    };
    const Edit edits[] = {
        {"unknown shape", "shape = \"Torus\"\ncenter = [8.0", "shape = \"Blob\"\ncenter = [8.0", "geometry.shape", "Blob"},
        {"subtract without with", "radius = 2.5", "radius = 2.5\nop = \"subtract\"", "geometry.op", "[[geometry.with]]"},
        {"intersect without with", "radius = 2.5", "radius = 2.5\nop = \"intersect\"", "geometry.op", "[[geometry.with]]"},
        {"subtract without with in a with shape", "hi = [3.0, 3.0, 3.0]", "hi = [3.0, 3.0, 3.0]\nop = \"subtract\"", "geometry.with.op", "[[geometry.with.with]]"},
        {"radius on a box", "lo = [1.0, 1.0, 1.0]", "lo = [1.0, 1.0, 1.0]\nradius = 1.0", "geometry.radius", "Box"},
        {"velocity on a wall", "condition = \"Wall\"", "condition = \"Wall\"\nvelocity = [0.0, 0.0, 0.0]", "boundary.velocity", "Wall"},
        {"unknown condition", "condition = \"Periodic\"", "condition = \"Teleport\"", "boundary.condition", "Teleport"},
        {"unknown collision", "kind = \"MRT\"", "kind = \"XRT\"", "simulation.collision.kind", "XRT"},
        {"Probes", "kind = \"BodyForce\"\nname = \"drag\"", "kind = \"Probes\"\nname = \"drag\"", "diagnostic.kind", "not supported yet"},
        {"PlaneSample", "kind = \"BodyForce\"\nname = \"drag\"", "kind = \"PlaneSample\"\nname = \"drag\"", "diagnostic.kind", "not supported yet"},
        {"Reduce", "kind = \"BodyForce\"\nname = \"drag\"", "kind = \"Reduce\"\nname = \"drag\"", "diagnostic.kind", "not supported yet"},
        {"RunningStatistics", "kind = \"BodyForce\"\nname = \"drag\"", "kind = \"RunningStatistics\"\nname = \"drag\"", "diagnostic.kind", "not supported yet"},
        {"Mesh", "path = \"out2\"", "kind = \"Mesh\"\npath = \"out2\"", "output.kind", "Mesh"},
        {"unknown body", "body = \"ball\"", "body = \"nobody\"", "diagnostic.body", "nobody"},
        {"four entries in shape", "shape = [16, 12, 10]", "shape = [16, 12, 10, 4]", "simulation.shape", ""},
        {"fractional shape", "shape = [16, 12, 10]", "shape = [16.5, 12, 10]", "simulation.shape", ""},
        {"unknown face", "face = \"z+\"", "face = \"w+\"", "boundary.face", "w+"},
        {"text as a constant", "U = 0.02", "U = \"x\"", "init.constants", ""},
        {"unknown axis", "axis = \"z\"", "axis = \"w\"", "geometry.axis", "w"},
        {"one corner of a box", "box = [[0, 0, 0], [8, 8, 4]]", "box = [[0, 0, 0]]", "output.box", ""},
        {"unknown format", "format = \"vtkhdf\"", "format = \"png\"", "output.format", "png"},
        {"negative steps", "steps = 10", "steps = -1", "simulation.steps", ""},
        {"unit pair of three", "length = [0.5, 1.0]", "length = [0.5, 1.0, 2.0]", "simulation.units.length", ""},
        {"unknown module", "kind = \"Subgrid\"", "kind = \"Heating\"", "simulation.modules.kind", "Heating"},
        {"shape above 32 bits", "shape = [16, 12, 10]", "shape = [4294967330, 12, 10]", "simulation.shape", "4294967330"},
        {"negative shape", "shape = [16, 12, 10]", "shape = [16, -1, 10]", "simulation.shape", "-1"},
        {"blocks above 32 bits", "blocks = [1, 1, 1]", "blocks = [1, 1, 4294967296]", "simulation.blocks", "4294967296"},
        {"box above 32 bits", "box = [[0, 0, 0], [8, 8, 4]]", "box = [[0, 0, 0], [4294967296, 8, 4]]", "output.box", "4294967296"},
        {"flush above 32 bits", "flush = 100", "flush = 4294968296", "diagnostic.flush", "4294968296"},
        {"stride above 32 bits", "stride = 2", "stride = 4294967296", "output.stride", "4294967296"},
        {"keep above 32 bits", "keep = 2", "keep = 4294967296", "checkpoint.keep", "4294967296"},
        {"largest 32-bit value is not special for keep", "keep = 2", "keep = -1", "checkpoint.keep", "-1"},
        {"nan viscosity", "viscosity = 0.1", "viscosity = nan", "simulation.collision.viscosity", "nan"},
        {"inf in a vector", "vector = [1e-5, 0.0, 0.0]", "vector = [inf, 0.0, 0.0]", "simulation.modules.vector", "inf"},
        {"inf in a unit pair", "length = [0.5, 1.0]", "length = [0.5, inf]", "simulation.units.length", "inf"},
        {"nan constant", "U = 0.02", "U = nan", "init.constants", "nan"},
        {"integer that doubles cannot hold", "radius = 2.5", "radius = 9007199254740993", "geometry.radius", "9007199254740993"},
        {"integer that doubles cannot hold in a vector", "lo = [1.0, 1.0, 1.0]", "lo = [1.0, 9007199254740993, 1.0]", "geometry.lo", "9007199254740993"},
    };
    for (const Edit& e : edits) {
        const std::size_t at = base.find(e.from);
        REQUIRE_MESSAGE(at != std::string::npos, "the data file has no text '" << e.from << "'");
        std::string t = base;
        t.replace(at, std::string(e.from).size(), e.to);
        check_refusal(load_text(d, t), e.name, e.path, 0, e.extra);
    }
}

TEST_CASE("32-bit limits") {
    const fs::path d = out_dir("arch26_u32_limits");
    const std::string base = join_lines(split_lines(all_keys_text()));
    for (const char* edit : {"flush = 4294967295", "keep = 4294967295", "stride = 4294967295"}) {
        const std::string key = std::string(edit).substr(0, std::string(edit).find(' '));
        const std::size_t at = base.find(key + " = ");
        REQUIRE(at != std::string::npos);
        std::string t = base;
        t.replace(at, base.find('\n', at) - at, edit);
        const Thrown r = load_text(d, t);
        CHECK_MESSAGE(!r.thrown, edit << ": " << r.message);
    }
}

TEST_CASE("long values are cut") {
    const fs::path d = out_dir("arch26_long_values");
    const std::string base = join_lines(split_lines(all_keys_text()));
    const std::string big(100000, 'A');
    const auto replaced = [&](const std::string& from, const std::string& to) {
        const std::size_t at = base.find(from);
        REQUIRE(at != std::string::npos);
        std::string t = base;
        t.replace(at, from.size(), to);
        return t;
    };
    const Thrown shape = load_text(d, replaced("shape = \"Torus\"\ncenter = [8.0", "shape = \"" + big + "\"\ncenter = [8.0"));
    check_refusal(shape, "long shape name", "geometry.shape");
    CHECK(shape.message.size() < 1000);
    CHECK(has(shape.message, std::string(80, 'A') + "..."));
    const Thrown key = load_text(d, replaced("steps = 10", big + " = 10"));
    check_refusal(key, "long key name", "simulation.");
    CHECK(key.message.size() < 1000);
    const Thrown typed = load_text(d, replaced("lattice = \"D3Q19\"", "lattice = [\"" + big + "\"]"));
    check_refusal(typed, "long value of the wrong type", "simulation.lattice");
    CHECK(typed.message.size() < 1000);
}

TEST_CASE("si on a geometry entry converts its velocity" * doctest::skip(turbolbm_test::no_cpu())) {
    const fs::path d = out_dir("arch26_si_velocity");
    const auto text = [&](bool si, const char* velocity) {
        return std::string("[simulation]\nshape = [12, 10, 8]\nlattice = \"D3Q19\"\ndevices = \"cpu\"\nsteps = 10\n[simulation.collision]\nkind = \"TRT\"\nviscosity = 0.1\n"
                           "[simulation.units]\nlength = [0.5, 1.0]\nvelocity = [2.0, 0.1]\ndensity = [1.0, 1.0]\n"
                           "[[geometry]]\nshape = \"Sphere\"\ncenter = ") + (si ? "[3.0, 2.5, 2.0]" : "[6.0, 5.0, 4.0]") + "\nradius = " + (si ? "1.0" : "2.0") + "\nkind = \"moving_wall\"\nvelocity = " + velocity + "\nsi = " + (si ? "true" : "false") + "\n";
    };
    const auto run = [&](const std::string& name, const std::string& t) {
        write_text(d / name / "case.toml", t);
        auto l = cs::load_case(d / name / "case.toml");
        l.first.run(l.second.steps);
        return l.first.field_host("u").bytes;
    };
    const std::vector<std::byte> si = run("si", text(true, "[0.4, 0.0, 0.0]"));
    const std::vector<std::byte> lat = run("lattice", text(false, "[0.02, 0.0, 0.0]"));
    const std::vector<std::byte> unconverted = run("unconverted", text(false, "[0.4, 0.0, 0.0]"));
    CHECK_MESSAGE(turbolbm_api::same_bytes(si, lat), "si = true did not convert the shape and its velocity the way the lattice values do: " << turbolbm_api::count_diff(si, lat) << " bytes");
    CHECK_FALSE(turbolbm_api::same_bytes(si, unconverted));
    const std::vector<float> f = turbolbm_api::floats(lat);
    CHECK(std::any_of(f.begin(), f.end(), [](float x) { return x != 0.0f; }));
}
TEST_CASE("case with a mesh equals API" * doctest::skip(turbolbm_test::no_cpu())) {
    const fs::path d = out_dir("io4_case_mesh");
    write_body(d / "A");
    write_text(d / "A" / "case.toml",
               "[simulation]\nshape = [16, 12, 10]\nlattice = \"D3Q19\"\nstorage = \"f32\"\ndevices = \"cpu\"\nsteps = 10\n"
               "[simulation.collision]\nkind = \"TRT\"\nviscosity = 0.1\n"
               "[[geometry]]\nshape = \"Mesh\"\npath = \"body.obj\"\n"
               "transforms = [ { fit = 5.0, axis = \"z\" }, { scale = 0.8 }, { rotate = [0.0, 0.0, 1.0], angle = 0.5 }, { at = [8.0, 6.0, 5.0] } ]\nkind = \"wall\"\n"
               "[[geometry]]\nshape = \"Box\"\nlo = [1.5, 1.5, 1.5]\nhi = [6.5, 6.5, 6.5]\nop = \"subtract\"\nkind = \"wall\"\n"
               "[[geometry.with]]\nshape = \"Mesh\"\npath = \"body.obj\"\nrepair = true\ntransforms = [ { scale = 1.6 }, { at = [4.0, 4.0, 4.0] } ]\n"
               "[[init]]\nfield = \"u\"\nexpression = \"0.02, 0.01, 0\"\n");
    auto loaded = cs::load_case(d / "A" / "case.toml");
    REQUIRE(loaded.second.steps == 10);
    ol::Simulation& A = loaded.first;

    const auto api = [&](bool with_operand) {
        ol::Options o = api_options({16, 12, 10}, "D3Q19", 0.1);
        o.storage = "f32";
        ol::Simulation s(o);
        ol::ShapeSpec m;
        m.type = "Mesh";
        m.path = u8(fs::absolute(d / "A" / "body.obj"));
        m.transforms = {{"fit", {2.0, 5.0}}, {"scale", {0.8}}, {"rotate", {0.0, 0.0, 1.0, 0.5}}, {"at", {8.0, 6.0, 5.0}}};
        s.geometry_add(m, "wall");
        ol::ShapeSpec b;
        b.type = "Box";
        b.args["lo"] = {1.5, 1.5, 1.5};
        b.args["hi"] = {6.5, 6.5, 6.5};
        b.op = "subtract";
        if (with_operand) {
            ol::ShapeSpec w = m;
            w.repair = true;
            w.transforms = {{"scale", {1.6}}, {"at", {4.0, 4.0, 4.0}}};
            b.with = {w};
        }
        s.geometry_add(b, "wall");
        s.init("u", "0.02, 0.01, 0");
        return s;
    };
    ol::Simulation B = api(true);
    const std::vector<std::byte> ca = A.field_host("celltype").bytes, cb = B.field_host("celltype").bytes;
    CHECK_MESSAGE(same_bytes(ca, cb), "celltype differs: " << turbolbm_api::count_diff(ca, cb) << " bytes, first " << turbolbm_api::first_diff(ca, cb));
    A.run(10);
    B.run(10);
    const std::vector<std::byte> ua = A.field_host("u").bytes, ub = B.field_host("u").bytes;
    CHECK_MESSAGE(same_bytes(ua, ub), "u differs: " << turbolbm_api::count_diff(ua, ub) << " bytes");
    ol::Simulation C = api(false);
    CHECK_FALSE(same_bytes(ca, C.field_host("celltype").bytes));
}

TEST_CASE("case-file mesh keys") {
    const fs::path d = out_dir("io4_case_mesh_keys");
    const std::string base = join_lines(split_lines(all_keys_text()));
    const auto edited = [&](const std::string& from, const std::string& to) {
        const std::size_t at = base.find(from);
        REQUIRE_MESSAGE(at != std::string::npos, "the data file has no text '" << from << "'");
        std::string t = base;
        t.replace(at, from.size(), to);
        return t;
    };
    struct Edit {
        const char* name;
        const char* from;
        const char* to;
        const char* path;
        const char* extra;
    };
    const Edit edits[] = {
        {"misspelt scale", "{ scale = 2.0 }", "{ scalex = 2.0 }", "geometry.transforms", "scalex"},
        {"misspelt angle", "angle = 0.5 }", "anglex = 0.5 }", "geometry.transforms", "anglex"},
        {"scale as text", "{ scale = 2.0 }", "{ scale = \"big\" }", "geometry.transforms", "scale"},
        {"fit as text", "{ fit = 3.0, axis = \"x\" }", "{ fit = \"x\", axis = \"x\" }", "geometry.transforms", "fit"},
        {"unknown fit axis", "{ fit = 3.0, axis = \"x\" }", "{ fit = 3.0, axis = \"w\" }", "geometry.transforms", "w"},
        {"rotate with four numbers", "rotate = [0.0, 0.0, 1.0]", "rotate = [0.0, 0.0, 1.0, 1.0]", "geometry.transforms", "rotate"},
        {"angle as text", "angle = 0.5 }", "angle = \"half\" }", "geometry.transforms", "angle"},
        {"rotate without angle", "{ rotate = [0.0, 0.0, 1.0], angle = 0.5 }", "{ rotate = [0.0, 0.0, 1.0] }", "geometry.transforms", "angle"},
        {"at with four numbers", "{ at = [8.0, 6.0, 5.0] }", "{ at = [8.0, 6.0, 5.0, 1.0] }", "geometry.transforms", "at"},
        {"two operations in one table", "{ scale = 2.0 }", "{ scale = 2.0, at = [1.0, 1.0, 1.0] }", "geometry.transforms", ""},
        {"no operation in a table", "{ scale = 2.0 }", "{ }", "geometry.transforms", ""},
        {"angle on scale", "{ scale = 2.0 }", "{ scale = 2.0, angle = 0.5 }", "geometry.transforms", "angle"},
        {"axis on at", "{ at = [8.0, 6.0, 5.0] }", "{ at = [8.0, 6.0, 5.0], axis = \"x\" }", "geometry.transforms", "axis"},
        {"transforms entry not a table", "transforms = [ { at = [4.0, 4.0, 4.0] } ]", "transforms = [ 4.0 ]", "geometry.with.transforms", ""},
        {"misspelt key in a transforms table of with", "transforms = [ { at = [4.0, 4.0, 4.0] } ]", "transforms = [ { atx = [4.0, 4.0, 4.0] } ]", "geometry.with.transforms", "atx"},
        {"path on a Sphere", "radius = 2.5\n", "radius = 2.5\npath = \"body.obj\"\n", "geometry.path", "Sphere"},
        {"repair on a Box", "lo = [1.0, 1.0, 1.0]", "lo = [1.0, 1.0, 1.0]\nrepair = true", "geometry.repair", "Box"},
        {"transforms on a Sphere", "radius = 2.5\n", "radius = 2.5\ntransforms = [ { scale = 2.0 } ]\n", "geometry.transforms", "Sphere"},
        {"Mesh without path", "shape = \"Mesh\"\npath = \"body.obj\"\nrepair = false\n", "shape = \"Mesh\"\nrepair = false\n", "geometry.path", ""},
        {"radius on a Mesh", "shape = \"Mesh\"\npath = \"body.obj\"\nrepair = false\n", "shape = \"Mesh\"\npath = \"body.obj\"\nrepair = false\nradius = 1.0\n", "geometry.radius", "Mesh"},
    };
    for (const Edit& e : edits) check_refusal(load_text(d, edited(e.from, e.to)), e.name, e.path, 0, e.extra);

    for (const auto& [from, to] : std::vector<std::pair<std::string, std::string>>{{"{ fit = 3.0, axis = \"x\" }", "{ fit = 3.0 }"},
                                                                                  {"transforms = [ { at = [4.0, 4.0, 4.0] } ]", "transforms = []"}}) {
        const Thrown r = load_text(d, edited(from, to));
        CHECK_MESSAGE(!r.thrown, to << ": " << r.message);
    }
}
