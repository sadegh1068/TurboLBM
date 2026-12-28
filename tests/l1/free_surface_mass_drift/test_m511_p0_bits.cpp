#include <doctest/doctest.h>

#include <fstream>

#include "m511_rig.hpp"

using namespace turbolbm_m511;

namespace {

void a1(const std::string& lattice, md::Elem elem) {
    turbolbm_m54::Single& s = rig_a1(lattice, elem, true);
    const P0Counts r = run_p0_check(s, lattice);
    CHECK_MESSAGE(r.dev_vs_replica == 0, lattice << " " << elem_name(elem) << ": cells whose mass after P0 differs from the replica: " << r.dev_vs_replica << " of " << r.updated);
    CHECK_MESSAGE(r.others_changed == 0, lattice << " " << elem_name(elem) << ": cells that P0 does not update changed their mass: " << r.others_changed);
    CHECK_MESSAGE(r.rho_bad == 0, lattice << " " << elem_name(elem) << ": fluid cells whose density of the fused pass differs from rho_t of the replica: " << r.rho_bad << " of " << r.fluid);
    CHECK_MESSAGE(r.f_a_vs_d * 10 >= r.fluid * 9, "control: the fix-A fluid row differs from the fix-D row in only " << r.f_a_vs_d << " of " << r.fluid << " fluid cells");
    CHECK_MESSAGE(r.f_ord_vs_d * 5 >= r.fluid, "control: the order ((m - rho_t) + sum_mex) + sum_ex differs from the fix-D row in only " << r.f_ord_vs_d << " of " << r.fluid << " fluid cells");
    CHECK_MESSAGE(r.i_old_vs_new * 10 >= r.interface, "control: the earlier interface order differs from the fix-A row in only " << r.i_old_vs_new << " of " << r.interface << " interface cells");
    CHECK_MESSAGE(r.rho_rev_vs_dev >= 20, "control (sum order): rho_t formed in REVERSE order differs from the device density in only " << r.rho_rev_vs_dev << " of " << r.fluid << " fluid cells (at least 20 needed: the state must separate a wrong term order)");
    CHECK_MESSAGE(r.rho_one_first_vs_dev >= 20, "control (sum order): rho_t formed with the 1 added first differs from the device density in only " << r.rho_one_first_vs_dev << " of " << r.fluid << " fluid cells (at least 20 needed)");
    if (!is_16bit(elem)) CHECK_MESSAGE(r.rho_pre_vs_dev == 0, "positive control (f32): the replica from the injected values differs from the device density in " << r.rho_pre_vs_dev << " fluid cells (must be 0: nothing is encoded)");
    if (is_16bit(elem)) CHECK_MESSAGE(r.rho_pre_vs_dev * 10 >= r.fluid, "control (16 bit): the replica from the values before the encoding differs from the device density in only " << r.rho_pre_vs_dev << " of " << r.fluid << " fluid cells");
    const std::filesystem::path p = results_dir() / "m5_11_a1_counts.csv";
    std::ofstream out = open_run_csv(p, "lattice,storage,updated,fluid,interface,dev_vs_replica,others_changed,rho_bad,fixA_vs_D,order_vs_D,old_iface_vs_new,pre_encoding_vs_device,reverse_order_rho_vs_device,one_first_rho_vs_device");
    out << lattice << ',' << elem_name(elem) << ',' << r.updated << ',' << r.fluid << ',' << r.interface << ',' << r.dev_vs_replica << ',' << r.others_changed << ',' << r.rho_bad << ',' << r.f_a_vs_d << ',' << r.f_ord_vs_d << ',' << r.i_old_vs_new << ',' << r.rho_pre_vs_dev << ',' << r.rho_rev_vs_dev << '\n';
    MESSAGE("A1 " << lattice << " " << elem_name(elem) << ": " << r.fluid << " fluid, " << r.interface << " interface cells; device vs replica " << r.dev_vs_replica << ", rho mismatches " << r.rho_bad << ", controls " << r.f_a_vs_d << " / " << r.f_ord_vs_d << " / " << r.i_old_vs_new << ", pre-encoding " << r.rho_pre_vs_dev << ", reverse-order rho " << r.rho_rev_vs_dev << ", one-first rho " << r.rho_one_first_vs_dev);
}

}

TEST_CASE("fix D on d3q15, f32: P0 rows and rho_t equal to f.rho bit for bit") { a1("d3q15", md::Elem::f32); }
TEST_CASE("fix D on d3q15, f16s: P0 rows and rho_t equal to f.rho bit for bit") { a1("d3q15", md::Elem::f16s); }
TEST_CASE("fix D on d3q15, f16c: P0 rows and rho_t equal to f.rho bit for bit") { a1("d3q15", md::Elem::f16c); }
TEST_CASE("fix D on d3q27, f32: P0 rows and rho_t equal to f.rho bit for bit") { a1("d3q27", md::Elem::f32); }
TEST_CASE("fix D on d3q27, f16s: P0 rows and rho_t equal to f.rho bit for bit") { a1("d3q27", md::Elem::f16s); }
TEST_CASE("fix D on d3q27, f16c: P0 rows and rho_t equal to f.rho bit for bit") { a1("d3q27", md::Elem::f16c); }
TEST_CASE("fix D on d3q19, f32: P0 rows and rho_t equal to f.rho bit for bit") { a1("d3q19", md::Elem::f32); }
TEST_CASE("fix D on d3q19, f16s: P0 rows and rho_t equal to f.rho bit for bit") { a1("d3q19", md::Elem::f16s); }
TEST_CASE("fix D on d3q19, f16c: P0 rows and rho_t equal to f.rho bit for bit") { a1("d3q19", md::Elem::f16c); }
