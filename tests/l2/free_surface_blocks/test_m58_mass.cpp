#include "m58_case.hpp"

using namespace turbolbm_m58;

namespace {

constexpr std::uint64_t kTimes[] = {0, 1, 2, 5, 10, 20, 40, 60};

bool is_time(std::uint64_t t) {
    for (const std::uint64_t x : kTimes)
        if (x == t) return true;
    return false;
}

struct Row {
    std::string name;
    std::uint64_t step;
    MassView v;
};

}

TEST_CASE("the exact mass total and the census of a block group equal the single block and the host recount at every step boundary (1, 2, 2 x 2, 2 x 2 x 2 blocks)") {
    const Case c = dynamic_case();
    const md::ModelRegistry& reg = dyn_registry();
    Single& s = single(c.dims, dynamic_par());
    std::vector<MassView> ref;

    load_single(s, c);
    for (std::uint64_t t = 0; t <= kSteps; ++t) {
        if (t > 0) s.drv.run(1, "writing");
        const MassView v = mass_view(s.drv);
        ref.push_back(v);
        CHECK_MESSAGE(v.s == 40, "scale s = " << v.s);
        if (is_time(t)) {
            const Snap sn = take(s.drv);
            const HostMass h = host_mass_total(reg, c.dims, sn);
            CHECK_MESSAGE((h.raw == v.raw), "step " << t << ": the device total of the single block differs from the host recount (the recount of FS-34 from phase, exact)");
            CHECK(h.n_f == v.n_f);
            CHECK(h.n_i == v.n_i);
            CHECK(h.n_g == v.n_g);
        }
    }
    CHECK((ref[0].n_f + ref[0].n_i + ref[0].n_g > 0));
    CHECK_MESSAGE((ref[kSteps].n_i != ref[0].n_i || ref[kSteps].n_f != ref[0].n_f), "the census did not change in " << kSteps << " steps: the run is not moving");

    for (const Part& p : split_parts()) {
        SUBCASE(p.name.c_str()) {
            sm::BlockGroup& g = group(c.dims, p.cuts, dynamic_par());
            try {
                load_group(g, c);
                for (std::uint64_t t = 0; t <= kSteps; ++t) {
                    if (t > 0) g.run(1, "writing");
                    const MassView v = mass_view(g);
                    const MassView& r = ref[t];
                    if (!(v.raw == r.raw)) FAIL_CHECK(p.name << " step " << t << ": mass_raw differs from the single block (mass " << v.mass << " against " << r.mass << ")");
                    CHECK_MESSAGE((v.fluid_raw == r.fluid_raw), p.name << " step " << t << ": the exact fluid mass (sum of phi rho over F and I cells, FS-56) differs from the single block");
                    CHECK_MESSAGE(v.mass == r.mass, p.name << " step " << t << ": mass " << v.mass << " against " << r.mass);
                    CHECK_MESSAGE((v.n_f == r.n_f && v.n_i == r.n_i && v.n_g == r.n_g), p.name << " step " << t << ": census F/I/G " << v.n_f << "/" << v.n_i << "/" << v.n_g << " against " << r.n_f << "/" << r.n_i << "/" << r.n_g);
                    CHECK_MESSAGE(v.n_inv5 == r.n_inv5, p.name << " step " << t << ": FS-52 count " << v.n_inv5 << " against " << r.n_inv5);
                    CHECK(v.s == r.s);
                    if (is_time(t)) {
                        const HostMass h = host_mass_total(reg, c.dims, take(g));
                        CHECK_MESSAGE((h.raw == v.raw), p.name << " step " << t << ": the group total differs from the host recount of the gathered fields");
                    }
                }
            } catch (const std::exception& e) {
                FAIL(p.name << ": " << std::string(e.what()));
            }
        }
    }
}

TEST_CASE("data of the plot: mass total and census against the step for the single block and every partition, written to build/<preset>/test-output/m5_8/m5_8_mass_total.csv; the partitions must coincide") {
    const Case c = dynamic_case();
    const md::ModelRegistry& reg = dyn_registry();
    Single& s = single(c.dims, dynamic_par());
    std::vector<Row> rows;
    std::vector<std::string> source;
    load_single(s, c);
    for (std::uint64_t t = 0; t <= kSteps; ++t) {
        if (t > 0) s.drv.run(1, "writing");
        rows.push_back({"1 block", t, mass_view(s.drv)});
        source.push_back("device");
    }
    std::size_t mismatches = 0;
    for (const Part& p : split_parts()) {
        sm::BlockGroup& g = group(c.dims, p.cuts, dynamic_par());
        load_group(g, c);
        bool device_ok = true;
        for (std::uint64_t t = 0; t <= kSteps; ++t) {
            if (t > 0) g.run(1, "writing");
            MassView v;
            if (device_ok) {
                try {
                    v = mass_view(g);
                } catch (const std::exception& e) {
                    device_ok = false;
                    FAIL_CHECK(p.name << ": " << std::string(e.what()));
                }
            }
            if (!device_ok) {
                const HostMass h = host_mass_total(reg, c.dims, take(g));
                v.raw = h.raw;
                v.n_f = h.n_f;
                v.n_i = h.n_i;
                v.n_g = h.n_g;
                v.s = 40;
                v.mass = h.raw.to_double(40);
            }
            rows.push_back({p.name, t, v});
            source.push_back(device_ok ? "device" : "host");
            const MassView& r = rows[static_cast<std::size_t>(t)].v;
            mismatches += (!(v.raw == r.raw) || !(v.fluid_raw == r.fluid_raw) || v.n_f != r.n_f || v.n_i != r.n_i || v.n_g != r.n_g) ? 1u : 0u;
        }
    }
    std::ofstream csv(results_dir() / "m5_8_mass_total.csv");
    csv.precision(17);
    csv << "partition,step,mass,n_f,n_i,n_g,n_inv5,s,source\n";
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const Row& r = rows[i];
        csv << '"' << r.name << '"' << ',' << r.step << ',' << r.v.mass << ',' << r.v.n_f << ',' << r.v.n_i << ',' << r.v.n_g << ',' << r.v.n_inv5 << ',' << r.v.s << ',' << source[i] << '\n';
    }
    CHECK_MESSAGE(mismatches == 0, mismatches << " (partition, step) pairs differ from the single block in mass_raw or the census");
    CHECK(rows.size() == (1 + split_parts().size()) * (kSteps + 1));
}

TEST_CASE("negative control: the 2-block group without the part `phase` of E1 gives another mass total or census than the single block") {
    const Case c = dynamic_case();
    Single& s = single(c.dims, dynamic_par());
    std::vector<MassView> ref;
    load_single(s, c);
    for (std::uint64_t t = 0; t <= 30; ++t) {
        if (t > 0) s.drv.run(1, "writing");
        ref.push_back(mass_view(s.drv));
    }
    sm::BlockGroup& g = group(c.dims, part_two().cuts, dynamic_par(), Store::f32, {"celltype:phase"});
    std::size_t differing_steps = 0;
    try {
        load_group(g, c);
        for (std::uint64_t t = 0; t <= 30; ++t) {
            if (t > 0) g.run(1, "writing");
            const MassView v = mass_view(g);
            if (!(v.raw == ref[t].raw) || v.n_f != ref[t].n_f || v.n_i != ref[t].n_i || v.n_g != ref[t].n_g) ++differing_steps;
        }
    } catch (const std::exception& e) {
        FAIL(std::string(e.what()));
    }
    CHECK_MESSAGE(differing_steps > 0, "the total and the census do not depend on the ghost phase in 30 steps: the control does not bite");
    MESSAGE("without celltype:phase at E1 the total or the census differs at " << differing_steps << " of 31 step boundaries");
}
