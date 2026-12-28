#include <hdf5.h>

#include "m59_rig.hpp"

using namespace turbolbm_m59;

namespace {

struct DsInfo {
    std::vector<std::string> names;
    std::map<std::string, std::vector<std::byte>> data;
};

herr_t collect_cb(hid_t obj, const char* name, const H5O_info2_t* info, void* op) {
    auto* di = static_cast<DsInfo*>(op);
    if (info->type != H5O_TYPE_DATASET) return 0;
    const hid_t d = H5Dopen2(obj, name, H5P_DEFAULT);
    const hid_t sp = H5Dget_space(d), ty = H5Dget_type(d);
    const hssize_t n = H5Sget_simple_extent_npoints(sp);
    const std::size_t es = H5Tget_size(ty);
    std::vector<std::byte> b(static_cast<std::size_t>(n) * es);
    if (!b.empty()) H5Dread(d, ty, H5S_ALL, H5S_ALL, H5P_DEFAULT, b.data());
    di->names.push_back(name);
    di->data[name] = std::move(b);
    H5Tclose(ty);
    H5Sclose(sp);
    H5Dclose(d);
    return 0;
}

DsInfo datasets(const fs::path& p) {
    DsInfo di;
    const hid_t f = H5Fopen(p.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE_MESSAGE(f >= 0, p.string());
    H5Ovisit3(f, H5_INDEX_NAME, H5_ITER_NATIVE, collect_cb, &di, H5O_INFO_BASIC);
    H5Fclose(f);
    return di;
}

struct Full {
    Snap s;
    std::vector<std::byte> u, rho;
    Mass m;
    std::uint64_t t = 0;
};
Full full(ol::Simulation& sim) {
    Full f;
    f.s = snap(sim);
    f.u = sim.field_host("u").bytes;
    f.rho = sim.field_host("rho").bytes;
    f.m = mass_of(sim);
    f.t = sim.time();
    return f;
}
void check_equal(const Full& a, const Full& b, const std::string& what) {
    CHECK_MESSAGE(a.t == b.t, what << ": step");
    CHECK_MESSAGE(turbolbm_api::same_bytes(a.s.fill, b.s.fill), what << ": fill_level");
    CHECK_MESSAGE(turbolbm_api::same_bytes(a.s.mass, b.s.mass), what << ": mass");
    CHECK_MESSAGE(turbolbm_api::same_bytes(a.s.excess, b.s.excess), what << ": excess_mass");
    CHECK_MESSAGE(turbolbm_api::same_bytes(a.u, b.u), what << ": u (after the bring-up)");
    CHECK_MESSAGE(turbolbm_api::same_bytes(a.rho, b.rho), what << ": rho (after the bring-up)");
    CHECK_MESSAGE(bits(a.m.mass) == bits(b.m.mass), what << ": M_tot " << a.m.mass << " vs " << b.m.mass);
    CHECK_MESSAGE(bits(a.m.fluid_mass) == bits(b.m.fluid_mass), what << ": fluid mass");
    CHECK(a.m.n_f == b.m.n_f);
    CHECK(a.m.n_i == b.m.n_i);
    CHECK(a.m.n_g == b.m.n_g);
}

void copy_root(const fs::path& from, const fs::path& to) {
    fs::remove_all(to);
    fs::copy(from, to, fs::copy_options::recursive);
}

}

TEST_CASE("H5 restart on the same partition continues bit-identically") {
    for (const Shape blocks : {Shape{1, 1, 1}, Shape{2, 1, 1}}) {
        CAPTURE(blocks[0]);
        World w;
        w.blocks = blocks;
        const fs::path rootU = out_dir(std::string("m59_h5_same_u") + std::to_string(blocks[0])), rootA = out_dir(std::string("m59_h5_same_a") + std::to_string(blocks[0])), rootR = rootA.parent_path() / (rootA.filename().string() + "_restart");
        ol::Simulation u = make(w);
        u.checkpoint(rootU.string(), 1000000);
        u.run(24);
        u.write_checkpoint();
        const Full fu = full(u);

        ol::Simulation a = make(w);
        a.checkpoint(rootA.string(), 1000000);
        a.run(12);
        a.write_checkpoint();
        CHECK_MESSAGE(max_abs(snap(a).excess) > 0.0, "excess mass is parked at the checkpoint (the case tests the stored m_ex)");
        copy_root(rootA, rootR);
        ol::Simulation r = ol::Simulation::restart(rootR);
        CHECK(r.time() == 12);
        r.run(12);
        r.write_checkpoint();
        check_equal(full(r), fu, "restart same partition");

        const DsInfo du = datasets(turbolbm_api::ckpt_dir(rootU, 24) / "block_0.h5"), dr = datasets(turbolbm_api::ckpt_dir(rootR, 24) / "block_0.h5");
        CHECK(du.names == dr.names);
        std::size_t differing = 0;
        std::string first;
        for (const auto& n : du.names)
            if (!dr.data.count(n) || !turbolbm_api::same_bytes(du.data.at(n), dr.data.at(n))) {
                if (!differing++) first = n;
            }
        CHECK_MESSAGE(differing == 0, differing << " checkpoint datasets differ, first " << first << " (raw slots, cell types, fields, step)");
        const DsInfo d12 = datasets(turbolbm_api::ckpt_dir(rootA, 12) / "block_0.h5");
        std::size_t diff12 = 0;
        for (const auto& n : du.names)
            if (d12.data.count(n) && !turbolbm_api::same_bytes(du.data.at(n), d12.data.at(n))) ++diff12;
        CHECK_MESSAGE(diff12 > 0, "control: the checkpoints of step 12 and 24 differ");
        std::string all;
        for (const auto& n : du.names) all += n + ";";
        CHECK_MESSAGE(((has(all, "fill_level") && has(all, "excess_mass"))), "the checkpoint holds the free-surface fields: " << all);
    }
}

TEST_CASE("H5 restart on another partition continues bit-identically") {
    World w1;
    const fs::path rootU = out_dir("m59_h5_part_u");
    ol::Simulation u = make(w1);
    u.run(24);
    const Full fu = full(u);

    struct Case {
        Shape from, to;
        const char* name;
    };
    for (const Case c : {Case{{1, 1, 1}, {2, 1, 1}, "1 -> 2 (x)"}, Case{{2, 1, 1}, {1, 1, 1}, "2 (x) -> 1"}, Case{{2, 1, 1}, {1, 2, 1}, "2 (x) -> 2 (y)"}}) {
        CAPTURE(c.name);
        World w = w1;
        w.blocks = c.from;
        const fs::path root = out_dir(std::string("m59_h5_part_") + std::to_string(c.from[0]) + std::to_string(c.from[1]) + std::to_string(c.to[0]) + std::to_string(c.to[1]));
        ol::Simulation a = make(w);
        a.checkpoint(root.string(), 1000000);
        a.run(12);
        a.write_checkpoint();
        CHECK(max_abs(snap(a).excess) > 0.0);
        ol::RestartOptions ro;
        ro.blocks = c.to;
        ol::Simulation r = ol::Simulation::restart(root, {}, ro);
        CHECK(r.time() == 12);
        r.run(12);
        check_equal(full(r), fu, c.name);
    }
    (void)rootU;
}

TEST_CASE("H5 restart takes the stored state unchanged (no S1 to S5)") {
    World w;
    const fs::path root = out_dir("m59_h5_noinit");
    ol::Simulation a = make(w);
    a.checkpoint(root.string(), 1000000);
    a.run(12);
    a.write_checkpoint();
    const Full fa = full(a);
    ol::Simulation r = ol::Simulation::restart(root);
    const Full fr = full(r);
    check_equal(fr, fa, "state right after restart");
    CHECK(max_abs(fr.s.excess) > 0.0);
    CHECK(has(r.describe(), "free_surface"));
    CHECK(has(r.describe(), "force.uniform"));
}
