#include "m55_support.hpp"

using namespace turbolbm_m55l0;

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

}

TEST_CASE("twin: the unperturbed copy of the module tree is accepted") {
    const Tree t;
    const Outcome o = assemble_tree(t);
    CHECK_MESSAGE(o.accepted, what_of(o));
}

TEST_CASE("P0 writes fill_level, which it reads at N_26: refused as a race") {
    const Tree t;
    t.append("free_surface/fs_p0.clh", "FIELD_WRITE(fill_level, n, FIELD_READ(fill_level, nb_at(1, 1, 1)));\n");
    t.toml_add("free_surface/module.toml", "name=\"p0\"", "writes", "\"fill_level\"");
    expect_refused(assemble_tree(t), {md::ErrorCode::E_RACE}, "p0 writes fill_level");
}

TEST_CASE("P0 reads mass at a neighbour while it writes mass: refused as a race") {
    const Tree t;
    t.append("free_surface/fs_p0.clh", "float zz_race = FIELD_READ(mass, nb_at(1, 0, 0));\n");
    t.append("free_surface/module.toml", "\n[[uses]]\nfield = \"mass\"\nwhere = \"full\"\nby    = [\"p0\"]\n");
    expect_refused(assemble_tree(t), {md::ErrorCode::E_RACE}, "p0 reads mass at a neighbour");
}

TEST_CASE("P0 writes excess_mass, which it reads at N_q: refused as a race") {
    const Tree t;
    t.append("free_surface/fs_p0.clh", "FIELD_WRITE(excess_mass, n, FIELD_READ(excess_mass, nb_at(1, 0, 0)));\n");
    t.toml_add("free_surface/module.toml", "name=\"p0\"", "writes", "\"excess_mass\"");
    expect_refused(assemble_tree(t), {md::ErrorCode::E_RACE}, "p0 writes excess_mass");
}

TEST_CASE("P0 writes mass at a neighbour cell: refused (a thread writes only the state of its own cell)") {
    const Tree t;
    t.append("free_surface/fs_p0.clh", "FIELD_WRITE(mass, nb_at(1, 0, 0), 0.0f);\n");
    expect_refused(assemble_tree(t), {md::ErrorCode::E_ACCESS_FORM}, "p0 writes mass at a neighbour");
}

TEST_CASE("P0 reads the density field it does not declare: refused") {
    const Tree t;
    t.append("free_surface/fs_p0.clh", "float zz_rho = FIELD_READ(rho, n);\n");
    expect_refused(assemble_tree(t), {md::ErrorCode::E_ACCESS_UNDECLARED}, "p0 reads rho");
}

TEST_CASE("P0 stores outgoing populations (f_STORE_OUT) although it declares only f:incoming as written: refused") {
    const Tree t;
    t.append("free_surface/fs_p0.clh", "float zz_pop[19];\nf_LOAD_OUT(n, parity_f, zz_pop);\nf_STORE_OUT(n, parity_f, zz_pop);\n");
    expect_refused(assemble_tree(t), {md::ErrorCode::E_ACCESS_UNDECLARED, md::ErrorCode::E_ACCESS_READONLY}, "p0 stores outgoing populations");
}

TEST_CASE("fs_mark also writes the group phase, which it reads at N_q: refused as a race, per group") {
    const Tree t;
    t.append("free_surface/fs_mark.clh", "CELL_SET(celltype_out, phase, 1u);\n");
    t.toml_add("free_surface/module.toml", "file=\"fs_mark.clh\"", "writes", "\"celltype_out:phase\"");
    expect_refused(assemble_tree(t), {md::ErrorCode::E_RACE}, "fs_mark writes phase");
}

TEST_CASE("fs_mark reads the group mark at a neighbour while it writes mark: refused as a race (a read of the written group differs between orders)") {
    const Tree t;
    t.append("free_surface/fs_mark.clh", "uint zz_mark = CELL_GROUP_AT(celltype, nb_at(1, 0, 0), mark);\n");
    t.toml_add("free_surface/module.toml", "file=\"fs_mark.clh\"", "reads", "\"celltype:mark\"");
    t.append("free_surface/module.toml", "\n[[uses]]\nfield = \"celltype\"\npart  = \"mark\"\nwhere = \"full\"\nby    = [\"free_surface/fs_mark\"]\n");
    expect_refused(assemble_tree(t), {md::ErrorCode::E_RACE}, "fs_mark reads mark at a neighbour");
}
