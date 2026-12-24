#include <ostream>

#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "assembler/m17b_support.hpp"
#include "jet_box.hpp"
#include "model/modules/manifest.hpp"
#include "model/modules/registry.hpp"

TEST_SUITE_BEGIN("open boundaries on the CPU runtime" * doctest::skip(turbolbm_test::no_cpu()));

using namespace turbolbm_obc2;

namespace {

std::vector<std::string> lines_of(const std::string& d) {
    std::vector<std::string> v;
    std::string cur;
    for (const char ch : d) {
        if (ch == '\n') {
            v.push_back(cur);
            cur.clear();
        } else if (ch != '\r') {
            cur += ch;
        }
    }
    if (!cur.empty()) v.push_back(cur);
    return v;
}
bool txt_has(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

std::vector<std::string> section(const std::vector<std::string>& lines, const std::string& header) {
    std::vector<std::string> out;
    bool in = false;
    for (const std::string& l : lines) {
        const bool indented = !l.empty() && l[0] == ' ';
        if (!indented) in = l.rfind(header, 0) == 0;
        else if (in) out.push_back(l);
    }
    return out;
}

}

TEST_CASE("passes in the schedule: fused, open_target, open_rebuild in that order in both step classes, none in finalisation or on demand") {
    Box b;
    b.shape = {24, 16, 8};
    b.faces = twin_jet_faces(open_face(0.25, 24.0));
    ol::Simulation sim = make(b);
    const std::string d = sim.describe();
    INFO(d);
    const std::vector<std::string> lines = lines_of(d);
    for (const char* cls : {"step class lean", "step class writing"}) {
        const std::vector<std::string> sec = section(lines, cls);
        REQUIRE_MESSAGE(!sec.empty(), "no section " << cls);
        int fused = -1, target = -1, rebuild = -1;
        for (std::size_t i = 0; i < sec.size(); ++i) {
            if (txt_has(sec[i], "fused main") && fused < 0) fused = static_cast<int>(i);
            if (txt_has(sec[i], "open_target") && target < 0) target = static_cast<int>(i);
            if (txt_has(sec[i], "open_rebuild") && rebuild < 0) rebuild = static_cast<int>(i);
        }
        INFO(cls);
        if (target >= 0) CHECK_MESSAGE(txt_has(sec[static_cast<std::size_t>(target)], "domain entries(open_cells)"), sec[static_cast<std::size_t>(target)]);
        if (rebuild >= 0) CHECK_MESSAGE(txt_has(sec[static_cast<std::size_t>(rebuild)], "domain entries(open_cells)"), sec[static_cast<std::size_t>(rebuild)]);
        CHECK_MESSAGE((fused >= 0 && target > fused && rebuild > target), "order fused " << fused << ", open_target " << target << ", open_rebuild " << rebuild);
        int records = 0;
        if (fused >= 0 && rebuild > fused)
            for (int i = fused; i <= rebuild; ++i) {
                const std::string& l = sec[static_cast<std::size_t>(i)];
                if (!txt_has(l, "exchange")) continue;
                ++records;
                CHECK_MESSAGE((txt_has(l, "exchange:") && txt_has(l, "(ddf)")), "an exchange point between the passes that is not a population record: " << l);
                CHECK_MESSAGE((i < rebuild && i > fused), "the record falls outside the passes: " << l);
            }
        CHECK_MESSAGE(records <= 1, records << " exchange records between fused and open_rebuild (one recorded, non-executed record is accepted, ARCH-20)");
    }
    CHECK_MESSAGE(txt_has(d, "exchange transport: none (one block)"), "an exchange is executed on the one block");
    for (const char* name : {"finalisation:", "on demand:"})
        for (const std::string& l : section(lines, name)) {
            CHECK_MESSAGE(!txt_has(l, "open_target"), name << " " << l);
            CHECK_MESSAGE(!txt_has(l, "open_rebuild"), name << " " << l);
        }
}

TEST_CASE("without boundary.open the program text and the cell-type bit map are those before the package") {
    using namespace turbolbm_m17b;
    const std::uint64_t frozen[3] = {0x59b0e6c3b7e66ec6ull, 0x4e98548ea7a14b00ull, 0x870b70c316b5cfc7ull};
    const md::ModuleRegistry reg = registry_with();
    const struct {
        const Lat* lat;
        std::vector<std::string> extra;
    } rows[] = {{&kD3Q19, {"boundary.pressure"}}, {&kD2Q9, {"boundary.pressure"}}, {&kD3Q19, {"boundary.moving_wall", "boundary.equilibrium", "boundary.pressure"}}};
    for (std::size_t i = 0; i < 3; ++i) {
        INFO("row " << i);
        const md::ProgramSource ps = md::assemble(reg, config(*rows[i].lat, "streaming.inplace", md::WallMode::one_step, rows[i].extra));
        CHECK(fnv1a64(ps.text) == frozen[i]);
    }
    Box plain;
    plain.shape = {16, 12, 4};
    plain.faces = {{"y-", cond("Wall")}, {"y+", cond("Wall")}};
    ol::Simulation sim = make(plain);
    const std::string d = sim.describe();
    CHECK_FALSE(txt_has(d, "open_target"));
    CHECK_FALSE(txt_has(d, "boundary.open"));
    CHECK_MESSAGE(txt_has(d, "cell types: u8, 6 bits: kind 0-2, user 3-4, wall_adjacent 5"), d);
}

TEST_CASE("describe pass lines: open_target and open_rebuild after the fused pass with domain, reads and bytes per open cell, the fragment open_moments, no pinned writing flavour") {
    for (const char* storage : {"f32", "f16s"}) {
        INFO(storage);
        ol::Simulation sim = make(jet_box(storage));
        const std::string d = sim.describe();
        INFO(d);
        const std::vector<std::string> lines = lines_of(d);
        const auto find = [&](const std::vector<std::string>& needles) -> std::string {
            for (const std::string& l : lines) {
                bool all = true;
                for (const std::string& n : needles) all = all && txt_has(l, n);
                if (all) return l;
            }
            return "";
        };
        const std::string t = find({"boundary.open", "pass open_target"});
        const std::string r = find({"boundary.open", "pass open_rebuild"});
        const std::string f = find({"boundary.open", "open_moments"});
        CHECK_MESSAGE(!t.empty(), "no boundary.open line for the pass open_target");
        CHECK_MESSAGE(!r.empty(), "no boundary.open line for the pass open_rebuild");
        CHECK_MESSAGE(!f.empty(), "no boundary.open line for the fragment open_moments");
        CHECK(txt_has(t, "after fused"));
        CHECK(txt_has(t, "entries(open_cells)"));
        CHECK(txt_has(t, "reads"));
        CHECK(txt_has(t, "writes"));
        CHECK(txt_has(r, "after open_target"));
        CHECK(txt_has(r, "entries(open_cells)"));
        CHECK(txt_has(r, "reads"));
        CHECK(txt_has(r, "writes"));
        CHECK_MESSAGE((txt_has(r, " B per open cell") || txt_has(r, "bytes per open cell")), "the bytes per open cell are not stated: " << r);
        CHECK(txt_has(d, "writing pinned by: none"));
    }
}

namespace {

std::string line_of(const std::string& describe_text, const std::string& pass) {
    for (const std::string& l : lines_of(describe_text))
        if (txt_has(l, "boundary.open") && txt_has(l, "pass " + pass)) return l;
    return "";
}

std::string texts_of(const std::vector<md::Access>& v) {
    std::string r;
    for (const md::Access& a : v) r += (r.empty() ? "" : ", ") + a.text;
    return r;
}

bool reads_array_of(const std::string& toml, const std::string& pass, std::size_t& open_bracket) {
    const std::size_t name_at = toml.find("\"" + pass + "\"");
    if (name_at == std::string::npos) return false;
    const std::size_t reads_at = toml.find("reads", name_at);
    if (reads_at == std::string::npos) return false;
    const std::size_t b = toml.find('[', reads_at);
    if (b == std::string::npos) return false;
    open_bracket = b;
    return true;
}

}

TEST_CASE("pass lines are derived from the pass declarations: every declared domain, read and write of the manifest is in the line, and an edited declaration changes the line") {
    md::ModuleRegistry reg;
    reg.load_tree(fs::path(TURBOLBM_SOURCE_DIR) / "modules");
    const md::Module* mod = reg.find("boundary.open");
    REQUIRE(mod != nullptr);
    const md::PassDecl* target = nullptr;
    const md::PassDecl* rebuild = nullptr;
    for (const md::PassDecl& p : mod->passes) {
        if (p.name == "open_target") target = &p;
        if (p.name == "open_rebuild" && p.when && *p.when == "subgrid_local:f") rebuild = &p;
    }
    REQUIRE(target != nullptr);
    REQUIRE(rebuild != nullptr);
    const auto check_derived = [&](const std::string& d, const md::PassDecl& p) {
        const std::string l = line_of(d, p.name);
        REQUIRE_MESSAGE(!l.empty(), "no boundary.open line for " << p.name);
        INFO(l);
        CHECK_MESSAGE(txt_has(l, p.domain), "the domain " << p.domain << " of the declaration is not in the line");
        for (const md::Access& a : p.reads) CHECK_MESSAGE(txt_has(l, a.text), "declared read " << a.text << " is not in the line of " << p.name);
        for (const md::Access& a : p.writes) CHECK_MESSAGE(txt_has(l, a.text), "declared write " << a.text << " is not in the line of " << p.name);
        CHECK_MESSAGE(txt_has(l, "entries(open_cells)"), "the list domain open_cells is not in the line of " << p.name);
    };
    {
        ol::Simulation sim = make(jet_box("f32"));
        const std::string d = sim.describe();
        INFO("declared reads of open_target: " << texts_of(target->reads) << "; writes: " << texts_of(target->writes));
        check_derived(d, *target);
        check_derived(d, *rebuild);
    }
    const fs::path tree = out_dir("obc2_describe_tree") / "modules";
    std::error_code ec;
    fs::remove_all(tree, ec);
    fs::create_directories(tree.parent_path());
    fs::copy(fs::path(TURBOLBM_SOURCE_DIR) / "modules", tree, fs::copy_options::recursive);
    const fs::path manifest = tree / "boundary" / "open" / "module.toml";
    std::string toml;
    {
        std::ifstream in(manifest, std::ios::binary);
        REQUIRE(in.good());
        toml.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    REQUIRE(!txt_has(texts_of(target->reads), "P.omega"));
    std::size_t at = 0;
    REQUIRE(reads_array_of(toml, "open_target", at));
    toml.insert(at + 1, "\"P.omega\", ");
    {
        std::ofstream out(manifest, std::ios::binary);
        out << toml;
    }
    Box edited = jet_box("f32");
    ol::Options o = options_of(edited);
    o.modules_dir = tree;
    ol::Simulation sim2(o);
    if (edited.smagorinsky > 0.0) sim2.add_subgrid("smagorinsky", edited.smagorinsky);
    for (const auto& f : edited.faces) sim2.boundary(f.first, f.second);
    edited.extra(sim2);
    const std::string d2 = sim2.describe();
    const std::string l2 = line_of(d2, "open_target");
    CHECK_MESSAGE(txt_has(l2, "P.omega"), "the edited declaration (P.omega added to the reads of open_target) is not in the line: " << l2);
    ol::Simulation sim1 = make(jet_box("f32"));
    CHECK_FALSE(txt_has(line_of(sim1.describe(), "open_target"), "P.omega"));
}

TEST_SUITE_END();
