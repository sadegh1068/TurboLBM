#include "m49_p1.hpp"

#include "m4_10_gate.hpp"

using namespace turbolbm::test::m49;

namespace {

const char* integrator_name(int i) { return i == 0 ? "Euler" : "Adams-Bashforth"; }

void sample_rows(turbolbm_g4::Csv& csv, int row, int run, const RunOut& r, const RunOut& ref) {
    for (std::size_t i = 0; i < r.trace.steps.size(); ++i) {
        std::size_t k = 0;
        while (k < ref.trace.steps.size() && ref.trace.steps[k] != r.trace.steps[i]) ++k;
        if (k == ref.trace.steps.size()) continue;
        csv.row({static_cast<double>(row), static_cast<double>(run), static_cast<double>(r.trace.steps[i]), static_cast<double>(differing_records(r.trace.owned[i], ref.trace.owned[k])),
                 max_position_error(r.trace.owned[i], ref.trace.owned[k])});
    }
}

}

TEST_CASE("partition and restart invariance at the gate size: all 8 kernel-integrator rows, 1, 2 and 8 blocks and the restart at 250, bit identity, at least 20 crossings, control") {
    init_cache();
    turbolbm_g4::Clock clock;
    turbolbm_g4::Csv rows({"row", "kernel", "integrator", "crossings_8_blocks", "ghosts_end", "order_violations", "diff_2_blocks", "diff_8_blocks", "diff_restart", "diff_slot_order", "diff_control", "body_force"});
    turbolbm_g4::Csv samples({"row", "run_2blocks_8blocks_restart_control_is_1_2_3_4", "step", "differing_records", "max_position_error"});
    std::size_t total_diff = 0;
    int row = 0;
    for (int kernel = 0; kernel < 4; ++kernel)
        for (int integrator = 0; integrator < 2; ++integrator) {
            const std::string combo = std::string(kernel_name(static_cast<InterpKernel>(kernel))) + " " + integrator_name(integrator);
            INFO("row " << combo);
            Case c;
            c.kernel = kernel;
            c.integrator = integrator;
            RunOut eight;
            for (const double bf : {1e-5, 2e-5}) {
                c.body_force = {bf, 0.0, 0.0};
                eight = run_p1(c, cuts_eight(), "p1_eight");
                if (eight.crossings >= 20) break;
            }
            CHECK(eight.crossings >= 20);
            CHECK(eight.fin.ghosts > 0);
            ck::Loaded loaded;
            const RunOut one = run_p1(c, cuts_one(), "p1_one", &loaded);
            const RunOut two = run_p1(c, cuts_two_x(), "p1_two");
            const RunOut restart = run_restart(c, cuts_one(), loaded);
            REQUIRE(one.fin.image.owned.size() == 1024);
            float umax = 0.0f;
            for (const float v : one.fin.u) umax = std::max(umax, std::fabs(v));
            CHECK(umax > 1e-3f);
            CHECK(max_position_error(one.fin.image.owned, one.trace.owned.front()) > 0.5);
            const Diff d2 = diff(one.fin, two.fin), d8 = diff(one.fin, eight.fin), dr = diff(one.fin, restart.fin);
            std::size_t sample_diff = 0;
            for (std::size_t i = 0; i < one.trace.steps.size(); ++i) sample_diff += differing_records(one.trace.owned[i], two.trace.owned[i]) + differing_records(one.trace.owned[i], eight.trace.owned[i]);
            const std::size_t slot_diff = differing_slot_blocks(one.slots_end, restart.slots_end);
            const std::size_t order_viol = one.order_violations + two.order_violations + eight.order_violations;
            Case cc = c;
            cc.fault = sm::ExchangeFault::ghosts_before_advection;
            const RunOut ctl = run_p1(cc, cuts_eight(), "p1_control");
            const Diff dc = diff(one.fin, ctl.fin);
            CHECK_MESSAGE(dc.total() > 0, "control (ghosts from the positions before advection) must differ from the 1-block run: " << combo);
            const std::size_t differing = d2.total() + d8.total() + dr.total() + sample_diff + slot_diff + order_viol;
            total_diff += differing;
            MESSAGE("P1 " << combo << ": crossings " << eight.crossings << ", ghosts at 500 " << eight.fin.ghosts << ", differing 2/8/restart " << d2.total() << "/" << d8.total() << "/" << dr.total() << ", control differs in " << describe(dc));
            rows.row({static_cast<double>(row), static_cast<double>(kernel), static_cast<double>(integrator), static_cast<double>(eight.crossings), static_cast<double>(eight.fin.ghosts), static_cast<double>(order_viol),
                      static_cast<double>(d2.total()), static_cast<double>(d8.total()), static_cast<double>(dr.total()), static_cast<double>(slot_diff), static_cast<double>(dc.total()), c.body_force[0]});
            sample_rows(samples, row, 1, two, one);
            sample_rows(samples, row, 2, eight, one);
            sample_rows(samples, row, 3, restart, one);
            sample_rows(samples, row, 4, ctl, one);
            ++row;
        }
    rows.write(turbolbm_g4::case_dir("P1") / "p1_rows.csv");
    samples.write(turbolbm_g4::case_dir("P1") / "p1_samples.csv");
    turbolbm_g4::judge("P1", "P1", static_cast<double>(total_diff), clock, "8 rows x (2, 8 blocks, restart): differing records, fields, slot blocks");
}

TEST_CASE("host traffic per step of the block cases: 1, 2 and 8 blocks, 100 steps without reads (reported)") {
    init_cache();
    turbolbm_g4::Clock clock;
    turbolbm_g4::Csv csv({"blocks", "to_host_bytes_per_step", "to_host_calls_per_step", "to_device_bytes_per_step", "to_device_calls_per_step", "maps_per_step"});
    Case c;
    c.kernel = 3;
    c.integrator = 1;
    int idx = 0;
    for (const Cuts& cuts : {cuts_one(), cuts_two_x(), cuts_eight()}) {
        std::unique_ptr<sm::BlockGroup> g = make_group(c, cuts);
        write_state(*g, c);
        g->setup();
        seed_particles(*g, c, p1_particles());
        g->run(20, kStepClass);
        const turbolbm::backend::TransferStats s0 = turbolbm::backend::test_device().transfer_stats();
        g->run(100, kStepClass);
        const turbolbm::backend::TransferStats s1 = turbolbm::backend::test_device().transfer_stats();
        const double n = 100.0;
        const int blocks = static_cast<int>(g->size());
        csv.row({static_cast<double>(blocks), static_cast<double>(s1.to_host_bytes - s0.to_host_bytes) / n, static_cast<double>(s1.to_host_calls - s0.to_host_calls) / n,
                 static_cast<double>(s1.to_device_bytes - s0.to_device_bytes) / n, static_cast<double>(s1.to_device_calls - s0.to_device_calls) / n, static_cast<double>(s1.maps - s0.maps) / n});
        MESSAGE("host traffic, " << blocks << " blocks: to host " << (s1.to_host_bytes - s0.to_host_bytes) / 100 << " B/step in " << (s1.to_host_calls - s0.to_host_calls) / 100.0 << " calls/step, to device "
                                 << (s1.to_device_bytes - s0.to_device_bytes) / 100 << " B/step in " << (s1.to_device_calls - s0.to_device_calls) / 100.0 << " calls/step");
        turbolbm_g4::append_summary("P1", "P1_host_traffic_" + std::to_string(blocks) + "_blocks", "host traffic per step, to host bytes", static_cast<double>(s1.to_host_bytes - s0.to_host_bytes) / n, 0.0, 0.0, "reported",
                                clock.lap(), "to host " + std::to_string((s1.to_host_calls - s0.to_host_calls) / 100.0) + " calls/step; to device " + std::to_string((s1.to_device_bytes - s0.to_device_bytes) / 100) + " B/step in " +
                                    std::to_string((s1.to_device_calls - s0.to_device_calls) / 100.0) + " calls/step");
        ++idx;
    }
    (void)idx;
    csv.write(turbolbm_g4::case_dir("P1") / "p1_host_traffic.csv");
}
