#include <algorithm>

#include "m56_support.hpp"

using namespace turbolbm_m56l0;

namespace {

const md::PassDecl& pass(const char* name) {
    const md::PassDecl* p = find_pass(fs_module(), name);
    REQUIRE_MESSAGE(p != nullptr, "the module free_surface has no pass " << std::string(name));
    return *p;
}

bool any_has(const std::set<std::string>& s, const char* prefix) {
    for (const std::string& x : s)
        if (x.rfind(prefix, 0) == 0) return true;
    return false;
}

void common_row(const md::PassDecl& p, const char* file) {
    REQUIRE(p.file.has_value());
    CHECK(*p.file == file);
    REQUIRE(p.phases.size() == 1);
    CHECK((p.phases[0] == md::PassPhase::step));
    CHECK_FALSE(p.generator.has_value());
    CHECK_FALSE(p.when.has_value());
    CHECK_MESSAGE(!p.write_in_from.has_value(), "write_in_from is allowed only on a pass that writes f:incoming (ARCH-32)");
    CHECK(fs_module().fragment_text.count(file) == 1);
}

}

TEST_CASE("P2' manifest row: reads phase, mark; writes mark; order_independent; domain the cells (I, down) and (G, none)") {
    const md::PassDecl& p = pass("p2");
    common_row(p, "fs_p2.clh");
    CHECK_MESSAGE(p.order_independent, "P2' reads mark at neighbours and writes mark: order_independent with the proof of section 4.3 and the test of FS-12 / VAL-22");
    const std::set<std::string> reads = texts(p.reads), writes = texts(p.writes);
    CHECK_MESSAGE(contains_all(reads, {"celltype:phase", "celltype:mark"}), "reads: " << join(reads));
    CHECK_MESSAGE(writes == (std::set<std::string>{"celltype:mark"}), "writes: " << join(writes));
    for (const char* never : {"rho", "u", "mass", "fill_level", "excess_mass", "celltype", "f", "f:incoming", "f:outgoing"}) CHECK_MESSAGE(reads.count(never) == 0, "P2' must not declare a read of " << never);
    const std::string dom = squeeze(p.domain);
    CHECK_MESSAGE((has(dom, "phase:I") && has(dom, "phase:G")), "domain " << p.domain << " (the candidates are (I, down) and (G, none))");
    CHECK_MESSAGE(!has(dom, "phase:F"), "domain " << p.domain << ": an F cell is never written by P2'");
    const std::vector<const md::UseDecl*> u = uses_by(fs_module(), "p2");
    const md::UseDecl* mk = use_of(u, "celltype", "mark");
    REQUIRE_MESSAGE(mk != nullptr, "no [[uses]] row of celltype:mark by p2");
    CHECK(mk->where == "full");
    CHECK(u.size() == 1);
}

TEST_CASE("P3' manifest row: reads phase, mark, core bits, rho, u (neighbours by group and class); writes rho, u and f:outgoing; no population read; NOT order_independent (rule per cell class)") {
    const md::PassDecl& p = pass("p3");
    common_row(p, "fs_p3.clh");
    CHECK_MESSAGE(!p.order_independent, "P3' satisfies the rule per cell class; order_independent only if the architecture cannot check the class (see the header of this file)");
    const std::set<std::string> reads = texts(p.reads), writes = texts(p.writes);
    CHECK_MESSAGE(contains_all(reads, {"celltype:phase", "celltype:mark", "celltype:kind", "rho", "u"}), "reads: " << join(reads));
    CHECK_MESSAGE(writes == (std::set<std::string>{"rho", "u", "f:outgoing"}), "writes: " << join(writes) << " (the table: rho, u in class GI, populations through store_out; the part spelled so that the reverse clause of ARCH-32 sees only the outgoing view)");
    for (const char* never : {"f", "f:incoming", "f:outgoing", "mass", "fill_level", "excess_mass", "celltype", "celltype:mark_out"}) CHECK_MESSAGE(reads.count(never) == 0, "P3' must not declare a read of " << never << " (it loads no population: no race with its own store_out)");
    CHECK_MESSAGE(!any_has(writes, "celltype"), "P3' writes no cell-type bit (the classes are fixed during the pass)");
    const std::string dom = squeeze(p.domain);
    CHECK_MESSAGE(has(dom, "phase:G"), "domain " << p.domain);
    CHECK_MESSAGE((!has(dom, "phase:F") && !has(dom, "phase:I")), "domain " << p.domain << " (the class GI = (G, new) only)");
    const std::vector<const md::UseDecl*> u = uses_by(fs_module(), "p3");
    for (const char* part : {"phase", "mark", "kind"}) {
        const md::UseDecl* x = use_of(u, "celltype", part);
        REQUIRE_MESSAGE(x != nullptr, "no [[uses]] row of celltype:" << part << " by p3");
        CHECK(x->where == "full");
    }
    for (const char* f : {"rho", "u"}) {
        const md::UseDecl* x = use_of(u, f, "");
        REQUIRE_MESSAGE(x != nullptr, "no [[uses]] row of " << f << " by p3");
        CHECK(x->where == "full");
        CHECK_MESSAGE(!x->classes.empty(), "the [[uses]] row of " << f << " carries no classes: the read is then in every class, including the class GI that P3' writes");
        for (const std::string& c : x->classes) CHECK_MESSAGE(!has(squeeze(c), "phase:G"), "class " << c << " of " << f << " names gas");
    }
    CHECK(use_of(u, "mass", "") == nullptr);
}

TEST_CASE("P4' manifest row: reads phase, mark, m, rho (own), phase, mark, core bits at N_q; writes phase, mark, m, phi, m_ex, u; order_independent; managed cells only") {
    const md::PassDecl& p = pass("p4");
    common_row(p, "fs_p4.clh");
    CHECK_MESSAGE(p.order_independent, "P4' reads phase and mark at neighbours (through ft) and writes them: order_independent with the proof of section 4.3 and the test of FS-12 / VAL-22");
    const std::set<std::string> reads = texts(p.reads), writes = texts(p.writes);
    CHECK_MESSAGE(contains_all(reads, {"celltype:phase", "celltype:mark", "celltype:kind", "mass", "rho"}), "reads: " << join(reads));
    CHECK_MESSAGE(writes == (std::set<std::string>{"celltype:phase", "celltype:mark", "mass", "fill_level", "excess_mass", "u"}), "writes: " << join(writes));
    for (const char* never : {"f", "f:incoming", "f:outgoing", "celltype", "fill_level", "excess_mass", "u"}) CHECK_MESSAGE(reads.count(never) == 0, "P4' must not declare a read of " << never << " (not in the table)");
    CHECK_MESSAGE(writes.count("rho") == 0, "P4' never writes rho: a former GI cell keeps the average stored by P3'");
    const std::string dom = squeeze(p.domain);
    CHECK_MESSAGE((has(dom, "phase:F") && has(dom, "phase:I") && has(dom, "phase:G")), "domain " << p.domain << " (managed cells: phase F, I or G; walls and prescribed cells return)");
    CHECK_MESSAGE(!has(dom, "phase:none"), "domain " << p.domain);
    const std::vector<const md::UseDecl*> u = uses_by(fs_module(), "p4");
    for (const char* part : {"phase", "mark", "kind"}) {
        const md::UseDecl* x = use_of(u, "celltype", part);
        REQUIRE_MESSAGE(x != nullptr, "no [[uses]] row of celltype:" << part << " by p4");
        CHECK(x->where == "full");
    }
    CHECK(u.size() == 3);
}

TEST_CASE("the order of the passes in the manifest: p2 after the fused pass, p3 after p2, p4 after p3 (asks for a declared order between writers of the same part; mark is written by the fused pass, p2 and p4; u by the fused pass, p3 and p4)") {
    const auto ordered = [](const md::PassDecl& later, const char* earlier_name, const md::PassDecl* earlier) {
        const std::string e = earlier_name;
        const bool a = std::find(later.after.begin(), later.after.end(), e) != later.after.end();
        const bool b = earlier != nullptr && std::find(earlier->before.begin(), earlier->before.end(), later.name) != earlier->before.end();
        return a || b;
    };
    const md::PassDecl &p0 = pass("p0"), &p2 = pass("p2"), &p3 = pass("p3"), &p4 = pass("p4");
    (void)p0;
    CHECK_MESSAGE((std::find(p2.after.begin(), p2.after.end(), "fused") != p2.after.end()), "p2 has no `after` entry naming the token fused");
    CHECK_MESSAGE(ordered(p3, "p2", &p2), "p3 is not ordered after p2");
    CHECK_MESSAGE(ordered(p4, "p3", &p3), "p4 is not ordered after p3 (the two writers of u in gas cells, and the rule 'P3' and P4' shall not be fused')");
    for (const md::PassDecl* x : {&p3, &p4}) CHECK_MESSAGE((std::find(x->before.begin(), x->before.end(), "fused") == x->before.end()), x->name << " is ordered before the fused pass");
}

TEST_CASE("the model with p0, p2, p3, p4 and the fused pass assembles: declared access equals the text and the race check accepts; the kernels exist") {
    const Outcome o = assemble_reg(real_registry(), fs_config());
    CHECK_MESSAGE(o.accepted, what_of(o));
    if (!o.accepted) return;
    for (const char* k : {"mp_free_surface_p0", "mp_free_surface_p2", "mp_free_surface_p3", "mp_free_surface_p4"}) CHECK_MESSAGE(turbolbm_m51c::find_kernel(o.ps, k) != nullptr, std::string(k) << " is not a kernel of the program");
}

TEST_CASE("the module declares exactly the passes p0, p2, p3, p4 and the generated pass kappa (no fused P3'/P4', no other pass) and the libraries unchanged") {
    const md::Module& m = fs_module();
    std::set<std::string> names;
    for (const md::PassDecl& p : m.passes) names.insert(p.name);
    CHECK_MESSAGE(names == (std::set<std::string>{"kappa", "p0", "p2", "p3", "p4"}), "passes: " << join(names));
    std::vector<std::string> files;
    for (const md::LibraryDecl& l : m.libraries) files.push_back(l.file);
    CHECK(files == (std::vector<std::string>{"fs_plic.clh", "fs_curv.clh", "fs_recon.clh"}));
    CHECK_MESSAGE(m.passes.size() == 6, "p0 has two rows (when = force.static and its negation), kappa, p2, p3, p4 one each: " << m.passes.size());
}

namespace {
template <class P>
bool initialises_of(const P& pd, std::set<std::string>& out) {
    if constexpr (requires { pd.initialises; }) {
        for (const auto& x : pd.initialises) out.insert(x);
        return true;
    } else {
        return false;
    }
}
}

TEST_CASE("R3 the manifest key `initialises`: P3' initialises rho and u, P4' initialises u (their writes leave valid_time unchanged); no other pass has the key") {
    std::set<std::string> k0, k2, k3, k4;
    const bool member = initialises_of(pass("p0"), k0);
    REQUIRE_MESSAGE(member, "PassDecl has no member `initialises` (key `initialises` of [[pass]])");
    initialises_of(pass("p2"), k2);
    initialises_of(pass("p3"), k3);
    initialises_of(pass("p4"), k4);
    CHECK_MESSAGE(k3 == (std::set<std::string>{"rho", "u"}), "p3 initialises: " << join(k3));
    CHECK_MESSAGE(k4 == (std::set<std::string>{"u"}), "p4 initialises: " << join(k4));
    CHECK(k0.empty());
    CHECK(k2.empty());
    const std::set<std::string> w3 = texts(pass("p3").writes), w4 = texts(pass("p4").writes);
    for (const std::string& f : k3) CHECK_MESSAGE(w3.count(f) == 1, "p3 declares `initialises` for " << f << " but does not write it");
    for (const std::string& f : k4) CHECK_MESSAGE(w4.count(f) == 1, "p4 declares `initialises` for " << f << " but does not write it");
}
