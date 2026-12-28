#include "m56_support.hpp"

using namespace turbolbm_m56l0;

namespace {

Outcome assemble_tree(const Tree& t) { return assemble_reg(t.registry(), fs_config()); }

void expect_refused(const Outcome& o, std::initializer_list<md::ErrorCode> codes, const char* what) {
    REQUIRE_MESSAGE(!o.accepted, what << ": the perturbed module was accepted");
    REQUIRE_MESSAGE(o.error.has_value(), what << ": not an AssemblyError: " << o.other);
    bool ok = false;
    for (const md::ErrorCode c : codes) ok = ok || o.error->code() == c;
    CHECK_MESSAGE(ok, what << ": code " << static_cast<int>(o.error->code()) << ": " << o.error->what());
    CHECK(o.error->module() == "free_surface");
}

const char* kTable = "free_surface/module.toml";

}

TEST_CASE("twin: the unperturbed copy of the module tree with p2, p3, p4 is accepted") {
    const Tree t;
    const Outcome o = assemble_tree(t);
    CHECK_MESSAGE(o.accepted, what_of(o));
}

TEST_CASE("P2' without order_independent: it reads mark at neighbours and writes mark, refused as a race") {
    const Tree t;
    remove_key(t, kTable, "name=\"p2\"", "order_independent");
    expect_refused(assemble_tree(t), {md::ErrorCode::E_RACE}, "p2 without order_independent");
}

TEST_CASE("P4' without order_independent: it reads phase and mark at neighbours and writes both groups, refused as a race") {
    const Tree t;
    remove_key(t, kTable, "name=\"p4\"", "order_independent");
    expect_refused(assemble_tree(t), {md::ErrorCode::E_RACE}, "p4 without order_independent");
}

TEST_CASE("reverse clause: P3' writes f:outgoing; a P3' that also loads f:incoming is refused unless order_independent") {
    SUBCASE("refused: read of f:incoming added in text and manifest") {
        const Tree t;
        t.append("free_surface/fs_p3.clh", "float zz_pop[19];\nf_LOAD_IN(n, parity_f, zz_pop);\n");
        t.toml_add(kTable, "name=\"p3\"", "reads", "\"f:incoming\"");
        expect_refused(assemble_tree(t), {md::ErrorCode::E_RACE}, "p3 reads f:incoming while it stores f:outgoing");
    }
    SUBCASE("accepted with the remedy: the same text and manifest with order_independent = true (remedy (c))") {
        const Tree t;
        t.append("free_surface/fs_p3.clh", "float zz_pop[19];\nf_LOAD_IN(n, parity_f, zz_pop);\n");
        t.toml_add(kTable, "name=\"p3\"", "reads", "\"f:incoming\"");
        insert_after(t, kTable, "name=\"p3\"", "order_independent = true");
        const Outcome o = assemble_tree(t);
        CHECK_MESSAGE(o.accepted, what_of(o));
    }
}

TEST_CASE("P3' also writes the group mark that defines its classes: refused as a race (it reads mark at neighbours)") {
    const Tree t;
    t.append("free_surface/fs_p3.clh", "CELL_SET(celltype_out, mark, 0u);\n");
    t.toml_add(kTable, "name=\"p3\"", "writes", "\"celltype:mark\"");
    expect_refused(assemble_tree(t), {md::ErrorCode::E_RACE}, "p3 writes mark");
}

TEST_CASE("MARKED READING: P3' reads rho at a neighbour in every class (no classes on the row) while it writes rho in the class GI: refused as a race") {
    const Tree t;
    std::vector<std::string> lines = split_lines(t.read(kTable));
    std::size_t row = lines.size();
    for (std::size_t i = 0; i + 1 < lines.size(); ++i)
        if (squeeze(lines[i]) == "[[uses]]" && squeeze(lines[i + 1]) == "field=\"rho\"") {
            std::size_t j = i + 1;
            bool by_p3 = false;
            for (; j < lines.size() && squeeze(lines[j]).rfind("[", 0) != 0; ++j) by_p3 = by_p3 || (squeeze(lines[j]).rfind("by=", 0) == 0 && has(lines[j], "\"p3\""));
            if (by_p3) {
                row = i;
                break;
            }
        }
    REQUIRE_MESSAGE(row < lines.size(), "the module has no [[uses]] row of rho by p3 (a case of test_m56_manifest.cpp reports it)");
    std::string out;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const bool in_row = i >= row && (i == row || squeeze(lines[i]).rfind("[", 0) != 0) && i < row + 8;
        if (in_row && squeeze(lines[i]).rfind("classes=", 0) == 0) continue;
        out += lines[i] + "\n";
    }
    t.write(kTable, out);
    expect_refused(assemble_tree(t), {md::ErrorCode::E_RACE}, "p3 reads rho in every class");
}

TEST_CASE("P3': an undeclared read of mass is refused; a write of rho at a neighbour cell is refused (a thread writes only the state of its own cell)") {
    SUBCASE("undeclared read") {
        const Tree t;
        t.append("free_surface/fs_p3.clh", "float zz_mass = FIELD_READ(mass, n);\n");
        expect_refused(assemble_tree(t), {md::ErrorCode::E_ACCESS_UNDECLARED}, "p3 reads mass");
    }
    SUBCASE("neighbour write") {
        const Tree t;
        t.append("free_surface/fs_p3.clh", "FIELD_WRITE(rho, nb_at(1, 0, 0), 0.0f);\n");
        expect_refused(assemble_tree(t), {md::ErrorCode::E_ACCESS_FORM}, "p3 writes rho at a neighbour");
    }
}

TEST_CASE("P4': storing populations is refused (the pass declares none)") {
    SUBCASE("p4 stores populations") {
        const Tree t;
        t.append("free_surface/fs_p4.clh", "float zz_pop[19];\nf_STORE_OUT(n, parity_f, zz_pop);\n");
        expect_refused(assemble_tree(t), {md::ErrorCode::E_ACCESS_UNDECLARED, md::ErrorCode::E_ACCESS_READONLY}, "p4 stores populations");
    }
}

TEST_CASE("item 9: P3' classes of the rho and u reads that include phase:G (the class it writes) are refused as a race") {
    for (const char* field : {"rho", "u"}) {
        INFO(std::string(field));
        const Tree t;
        std::string m = t.read(kTable);
        const std::string from = "classes = [\"phase:F | phase:I | phase:none\"]";
        std::size_t at = std::string::npos;
        std::size_t pos = 0;
        while ((pos = m.find("field   = \"" + std::string(field) + "\"", pos)) != std::string::npos) {
            const std::size_t end = m.find("\n[", pos);
            const std::size_t c = m.find(from, pos);
            if (c != std::string::npos && c < end && m.substr(pos, end - pos).find("\"p3\"") != std::string::npos) {
                at = c;
                break;
            }
            pos += 4;
        }
        REQUIRE_MESSAGE(at != std::string::npos, "no [[uses]] row of " << field << " by p3 with the classes of the module (spelling `classes = [\"phase:F | phase:I | phase:none\"]`)");
        m.replace(at, from.size(), "classes = [\"phase:F | phase:I | phase:G | phase:none\"]");
        t.write(kTable, m);
        expect_refused(assemble_tree(t), {md::ErrorCode::E_RACE}, "p3 reads rho or u in a class that holds gas cells");
    }
}
