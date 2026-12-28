#include <algorithm>
#include <cstdio>

#include "m510_rig.hpp"

using namespace turbolbm_m510;

namespace {

using m58::Snap;

struct BitResult {
    std::size_t total_diff = 0, compared = 0, mass_raw_diff = 0, mass_points = 0;
    std::string first;
    m58::Conv conv;
    double seconds_single = 0.0, seconds_group = 0.0;
    std::uint64_t steps = 0;
    double mass_end = 0.0;
    std::uint64_t n_f = 0, n_i = 0, n_g = 0;
};

BitResult bit_identical(const md::ModelConfig& cfg, const m54::Case& c, const m58::Per& per, const m54::Cuts& cuts, std::uint64_t steps, std::uint64_t stride, std::uint64_t mass_every, std::uint64_t conv_every) {
    BitResult r;
    r.steps = steps;
    std::vector<Snap> ref;
    std::vector<std::uint64_t> ref_t;
    std::vector<turbolbm::Fixed128> ref_mass;
    std::vector<std::uint8_t> last_phase;
    const md::ModelRegistry reg_copy = md::build_registry(md::resolve(turbolbm_m13b::modules(), cfg), cfg);
    {
        std::unique_ptr<m54::Single> s = make_single(cfg);
        const double t0 = now_s();
        load_and_setup(*s, c);
        const auto phases = [&]() {
            Snap w;
            w.words = s->drv.read_field("celltype");
            return m58::phases_of(s->built.registry, w);
        };
        last_phase = phases();
        ref_mass.push_back(s->drv.fs_mass_total().mass_raw);
        std::uint64_t t = 0;
        const std::uint64_t unit = std::min({mass_every, conv_every, stride});
        while (t < steps) {
            const std::uint64_t n = std::min<std::uint64_t>(unit, steps - t);
            s->drv.run(n, "writing");
            t += n;
            if (t % conv_every == 0 || t == steps) {
                const std::vector<std::uint8_t> now = phases();
                r.conv += m58::conversions(last_phase, now, c.dims, cuts);
                last_phase = now;
            }
            if (t % mass_every == 0 || t == steps) ref_mass.push_back(s->drv.fs_mass_total().mass_raw);
            if (t % stride == 0 || t == steps) {
                ref.push_back(m58::take(s->drv));
                ref_t.push_back(t);
            }
        }
        r.seconds_single = now_s() - t0;
        const sm::FsMassSums ms = s->drv.fs_mass_total();
        r.mass_end = ms.mass;
        r.n_f = ms.n_f, r.n_i = ms.n_i, r.n_g = ms.n_g;
    }
    std::unique_ptr<sm::BlockGroup> g = make_group(cfg, c.dims, cuts, per);
    const double t0 = now_s();
    m58::load_group(*g, c);
    std::vector<turbolbm::Fixed128> grp_mass;
    grp_mass.push_back(g->fs_mass_total().mass_raw);
    std::uint64_t t = 0, snap_i = 0;
    const std::uint64_t unit = std::min({mass_every, stride});
    while (t < steps) {
        const std::uint64_t n = std::min<std::uint64_t>(unit, steps - t);
        g->run(n, "writing");
        t += n;
        if (t % mass_every == 0 || t == steps) grp_mass.push_back(g->fs_mass_total().mass_raw);
        if (t % stride == 0 || t == steps) {
            const Snap sg = m58::take(*g);
            ++r.compared;
            const m58::Diff d = m58::compare(reg_copy, c.dims, ref[snap_i], sg, per);
            if (d.total() > 0 && r.first.empty()) r.first = "step " + std::to_string(t) + ": " + m58::describe_diff(d);
            r.total_diff += d.total();
            ++snap_i;
        }
    }
    r.seconds_group = now_s() - t0;
    r.mass_points = std::min(ref_mass.size(), grp_mass.size());
    for (std::size_t i = 0; i < r.mass_points; ++i) r.mass_raw_diff += (ref_mass[i] == grp_mass[i]) ? 0u : 1u;
    if (ref_mass.size() != grp_mass.size()) r.mass_raw_diff += 1000000;
    return r;
}

void report_bit(const std::string& name, const std::string& size, const BitResult& r, bool need_conversions) {
    MESSAGE(name << ": " << r.compared << " states and " << r.mass_points << " exact totals compared; differing values " << r.total_diff << ", differing totals " << r.mass_raw_diff << "; conversions in the cut layers "
                 << r.conv.str() << "; single " << r.seconds_single << " s, two blocks " << r.seconds_group << " s");
    CHECK_MESSAGE(r.total_diff == 0, name << ": the two-block run differs from the one-block run, first at " << r.first);
    CHECK_MESSAGE(r.mass_raw_diff == 0, name << ": mass_raw differs from the one-block run at " << r.mass_raw_diff << " evaluations");
    if (need_conversions) CHECK_MESSAGE((r.conv.gi > 0 && r.conv.ig > 0), name << ": no G -> I and I -> G conversion in the cut layers (" << r.conv.str() << "): the case does not test the cut");
    record({name, "FS-41 VAL-4", size, std::to_string(r.steps), "differing values / totals", static_cast<double>(r.total_diff + r.mass_raw_diff), "0 (bit for bit)", (r.total_diff + r.mass_raw_diff == 0) ? "pass" : "FAIL",
            r.seconds_single + r.seconds_group, "conversions at the cut layers: " + r.conv.str() + "; M_tot(end) " + std::to_string(r.mass_end) + "; states compared " + std::to_string(r.compared)});
}

}

TEST_CASE("B1 faucet on one block and on two blocks (cut x = 48, z periodic), device: every field, the comparison set of the populations and mass_raw bit for bit") {
    const std::uint64_t steps = smoke() ? 40 : 1000;
    const m54::Case c = faucet_case();
    const md::ModelConfig cfg = config510(c.dims, 0.56, 0.01, {0.0, 0.0, -2e-4});
    const BitResult r = bit_identical(cfg, c, {false, false, true}, m54::Cuts{{48}, {}, {}}, steps, steps / 2, 100 > steps ? steps : 100, 25 > steps ? steps : 25);
    report_bit("B1 faucet 1 vs 2 blocks", "96x192x128, cut x = 48", r, !smoke());
}

TEST_CASE("B2 drop on one block and on two blocks: 11.1a drop (32^3 periodic, 13 + 19 along x) and 11.9 (b) drop on a wall (24^3, 10 + 14 along x), 200 steps, device") {
    {
        const Dims d{32, 32, 32};
        const m54::Case c = sphere_case(d, {15.5, 15.5, 15.5}, 10.0, false, {0.05, 0.03, 0.02});
        const md::ModelConfig cfg = config510(d, 0.56, 0.01, {0, 0, 0});
        const BitResult r = bit_identical(cfg, c, {true, true, true}, m54::Cuts{{13}, {}, {}}, 200, 10, 10, 10);
        report_bit("B2 drop (a) 1 vs 2 blocks", "32^3 periodic, cut x = 13", r, true);
    }
    {
        const Dims d{24, 24, 24};
        const m54::Case c = sphere_case(d, {13.5, 11.5, 6.5}, 6.0, false, {0.03, 0.02, 0.0}, true);
        const md::ModelConfig cfg = config510(d, 0.56, 0.01, {0.0, 0.0, -1e-4});
        const BitResult r = bit_identical(cfg, c, {true, true, false}, m54::Cuts{{10}, {}, {}}, 200, 10, 10, 10);
        report_bit("B2 drop (b) on a wall 1 vs 2 blocks", "24^3, walls z, cut x = 10", r, true);
    }
}

TEST_CASE("B3 gas block: a block that holds only gas at the start, on the device, against the single block (60 steps, every step)") {
    using namespace turbolbm_m58;
    const Case c = gas_block_case();
    const Par par = dynamic_par();
    constexpr std::uint64_t steps = 60;
    Single& s = single(c.dims, par);
    const md::ModelRegistry& reg = s.built.registry;
    const double t0 = now_s();
    const Trace tr = run_trace(s, c, steps);
    const Cuts cuts{{8}, {}, {}};
    std::size_t liquid0 = 0, liquid_end = 0;
    for (std::size_t n = 0; n < c.N(); ++n) {
        const auto p = turbolbm_m54::coords_of(c.dims, n);
        if (p[0] >= 8) continue;
        liquid0 += (tr.phase[0][n] == kPhaseF || tr.phase[0][n] == kPhaseI) ? 1u : 0u;
        liquid_end += (tr.phase[steps][n] == kPhaseF || tr.phase[steps][n] == kPhaseI) ? 1u : 0u;
    }
    CHECK_MESSAGE(liquid0 == 0, "block 0 holds " << liquid0 << " liquid or interface cells at the start: it is not a gas block");
    const Conv conv = conversions_over(tr, c.dims, cuts);
    CHECK_MESSAGE(conv.gi > 0, "no G -> I conversion at the cut: the gas block never receives liquid");
    sm::BlockGroup& g = group(c.dims, cuts, par);
    REQUIRE(g.partition().blocks()[0].owned == (std::array<std::uint32_t, 3>{8, 12, 10}));
    const Run r = run_against(g, c, tr, reg, steps);
    const double secs = now_s() - t0;
    CHECK_MESSAGE(r.error.empty(), "the group refused or failed: " << r.error);
    if (r.error.empty()) CHECK_MESSAGE(r.total == 0, "first difference at step " << (r.first_diff ? *r.first_diff : 0) << ": " << describe_diff(r.at_first));
    MESSAGE("B3: block 0 holds " << liquid_end << " liquid or interface cells after " << steps << " steps; conversions in the cut layers " << conv.str() << "; " << r.compared << " states compared, " << r.total << " differing values");
    record({"B3 gas block 1 vs 2 blocks", "FS-8 FS-9", "16x12x10, cut x = 8", std::to_string(steps), "differing values", static_cast<double>(r.total), "0 (bit for bit, every step)", (r.error.empty() && r.total == 0) ? "pass" : "FAIL", secs,
            "conversions in the cut layers: " + conv.str() + "; liquid cells in block 0 at the end: " + std::to_string(liquid_end)});
}

TEST_CASE("B4 a sample consumer of u (probe series, every 5 steps) in a free-surface run: bit-identical to the run without it; the samples equal the stored u") {
    const Dims d{32, 32, 32};
    const m54::Case c = sphere_case(d, {15.5, 15.5, 15.5}, 10.0, false, {0.05, 0.03, 0.02});
    const md::ModelConfig cfg = config510(d, 0.56, 0.01, {0, 0, 0}, false, false, true);
    constexpr std::uint64_t steps = 200, every = 5;
    std::vector<std::uint64_t> cells;
    for (std::uint32_t i = 0; i < 32; ++i) cells.push_back(m54::index_of(d, i, 15, 15));
    for (std::uint32_t i = 0; i < 32; ++i) cells.push_back(m54::index_of(d, 15, i, 15));
    const auto run_plain = [&](bool consumer, std::vector<sm::ProbeSample>* out, Snap* snap, sm::RawState* raw) {
        std::unique_ptr<m54::Single> s = make_single(cfg);
        load_and_setup(*s, c);
        std::size_t id = 0;
        if (consumer) {
            sm::ProbeSeries ps;
            ps.field = "u";
            ps.cells = cells;
            ps.start = every;
            ps.every = every;
            ps.flush = 20;
            id = s->drv.add_probe_series(ps);
        }
        s->drv.run(steps);
        s->drv.finish();
        if (consumer) *out = s->drv.take_probe_series(id);
        *raw = s->drv.raw_state();
        *snap = m58::take(s->drv);
        snap->rho = s->drv.read("rho");
        snap->u = s->drv.read("u");
    };
    Snap a, b;
    sm::RawState ra, rb;
    std::vector<sm::ProbeSample> samples;
    run_plain(true, &samples, &a, &ra);
    run_plain(false, nullptr, &b, &rb);
    std::unique_ptr<m54::Single> s = make_single(cfg);
    load_and_setup(*s, c);
    const m58::Diff d_ab = m58::compare(s->built.registry, d, b, a);
    CHECK_MESSAGE(d_ab.total() == 0, "run with the consumer differs from the run without it: " << m58::describe_diff(d_ab));
    CHECK_MESSAGE(ra.fields.size() == rb.fields.size(), "raw states hold different numbers of fields");
    const std::vector<std::string> raw_names = turbolbm_m57::raw_differences(ra, rb);
    std::string raw_list;
    for (const std::string& nm : raw_names) raw_list += nm + "; ";
    const std::size_t raw_diff = raw_names.size();
    CHECK_MESSAGE(raw_diff == 0, "the raw state differs between the run with and the run without the consumer in: " << raw_list);
    REQUIRE_MESSAGE(samples.size() == steps / every, "samples " << samples.size() << " against " << steps / every);
    std::size_t mismatch = 0, explained = 0, finite_bad = 0;
    std::string first_mismatch;
    const auto phases_now = [&]() {
        Snap w;
        w.words = s->drv.read_field("celltype");
        return m58::phases_of(s->built.registry, w);
    };
    for (std::size_t j = 0; j < samples.size(); ++j) {
        const std::uint64_t T = (j + 1) * every;
        s->drv.run(T - s->drv.step(), "writing");
        const std::vector<float> u = m54::f32_of_bytes(s->drv.read("u"));
        const std::vector<std::uint8_t> ph0 = phases_now();
        s->drv.run(1, "writing");
        const std::vector<std::uint8_t> ph1 = phases_now();
        const std::size_t N = c.N();
        CHECK(samples[j].step == T);
        for (std::size_t p = 0; p < cells.size(); ++p) {
            const float v = samples[j].values[p * 3 + 0];
            if (!std::isfinite(v)) ++finite_bad;
            if (std::memcmp(&v, &u[0 * N + cells[p]], 4) == 0) continue;
            if (T < steps && ph0[cells[p]] != ph1[cells[p]]) {
                ++explained;
                continue;
            }
            if (mismatch < 8) first_mismatch += "step " + std::to_string(T) + " cell " + std::to_string(cells[p]) + " phase " + std::to_string(ph0[cells[p]]) + " sample " + std::to_string(v) + " read " + std::to_string(u[0 * N + cells[p]]) + "; ";
            ++mismatch;
        }
    }
    CHECK_MESSAGE(finite_bad == 0, finite_bad << " samples not finite");
    MESSAGE("B4: " << samples.size() << " samples of " << cells.size() << " cells; values that differ from the read at time T: " << mismatch << " unexplained, " << explained << " in cells that convert in step T (FS-54); state differences "
                  << d_ab.total() << ", raw state differences " << raw_diff << "; first unexplained: " << first_mismatch);
    CHECK_MESSAGE(mismatch == 0, "the samples differ from u at the sample time in " << mismatch << " values of cells that do not convert in that step");
    record({"B4 sample consumer of u", "IO-14", "32^3", std::to_string(steps), "differing values (run with against without)", static_cast<double>(d_ab.total() + raw_diff), "0 (bit for bit)", (d_ab.total() + raw_diff == 0) ? "pass" : "FAIL", 0.0,
            std::to_string(samples.size()) + " samples; sample against u read at the sample time: " + std::to_string(mismatch) + " unexplained, " + std::to_string(explained) + " in cells that convert in the sampled step (FS-54)"});
}

namespace {

m54::Case fs52_case(const md::ModelRegistry&) {
    m54::Case c;
    c.dims = {24, 12, 12};
    const Dims d = c.dims;
    const std::size_t N = c.N();
    c.kind.assign(N, FsKind::managed);
    c.phi_in.assign(N, 0.0f);
    c.rho.assign(N, 1.0f);
    c.u.assign(3 * N, 0.0f);
    for (std::uint32_t z = 0; z < d[2]; ++z)
        for (std::uint32_t y = 0; y < d[1]; ++y)
            for (std::uint32_t x = 0; x < d[0]; ++x) {
                const std::size_t n = m54::index_of(d, x, y, z);
                const bool side = y == 0 || y == d[1] - 1 || z == 0 || z == d[2] - 1 || x == d[0] - 1;
                if (side) {
                    c.kind[n] = FsKind::wall;
                    continue;
                }
                if (x == 0) {
                    c.kind[n] = FsKind::prescribed;
                    c.u[0 * N + n] = -0.08f;
                    continue;
                }
                if (x <= 6) {
                    c.phi_in[n] = 1.0f;
                    c.u[0 * N + n] = -0.05f;
                }
            }
    return c;
}

std::vector<std::byte> kind_words_with_prescribed(const md::ModelRegistry& reg, const std::vector<FsKind>& kind) {
    const md::BitGroup* k = reg.celltypes.find("kind");
    REQUIRE(k != nullptr);
    const std::size_t w = md::elem_bytes(reg.celltypes.elem());
    const std::uint32_t code[3] = {k->code("fluid"), k->code("wall"), k->code("equilibrium")};
    std::vector<std::byte> out(kind.size() * w);
    for (std::size_t n = 0; n < kind.size(); ++n) std::memcpy(&out[n * w], &code[static_cast<std::size_t>(kind[n])], w);
    return out;
}

std::uint64_t host_inv5(const md::ModelRegistry& reg, const Dims& d, const std::vector<std::byte>& words, const std::vector<float>& phi) {
    const turbolbm_m55::Words W(reg);
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    std::uint64_t cnt = 0;
    for (std::size_t n = 0; n < phi.size(); ++n) {
        if (W.value(words, n, "phase") != turbolbm_m55::PI || phi[n] != 0.0f) continue;
        const auto p = m54::coords_of(d, n);
        for (int k = 1; k < 19; ++k) {
            const long x = static_cast<long>(p[0]) + lat.c[static_cast<std::size_t>(k)][0], y = static_cast<long>(p[1]) + lat.c[static_cast<std::size_t>(k)][1], z = static_cast<long>(p[2]) + lat.c[static_cast<std::size_t>(k)][2];
            if (x < 0 || y < 0 || z < 0 || x >= static_cast<long>(d[0]) || y >= static_cast<long>(d[1]) || z >= static_cast<long>(d[2])) continue;
            const std::size_t q = m54::index_of(d, static_cast<std::uint32_t>(x), static_cast<std::uint32_t>(y), static_cast<std::uint32_t>(z));
            if ((W.get(words, q) & W.grp("kind").mask()) == W.grp("kind").code("equilibrium")) {
                ++cnt;
                break;
            }
        }
    }
    return cnt;
}

}

TEST_CASE("B5 the count of interface cells with fill level 0 and a prescribed-equilibrium neighbour at output steps (every 10 steps, 400 steps): kernel against host, one block against two") {
    const Dims d{24, 12, 12};
    const md::ModelConfig cfg = config510(d, 0.56, 0.0, {0, 0, 0}, false, true);
    constexpr std::uint64_t steps = 400, every = 10;
    std::unique_ptr<m54::Single> s = make_single(cfg);
    const md::ModelRegistry& reg = s->built.registry;
    const m54::Case c = fs52_case(reg);
    s->drv.write_field("celltype", kind_words_with_prescribed(reg, c.kind));
    s->drv.write_field("rho", m54::bytes_of_f32(c.rho));
    s->drv.write_field("u", m54::bytes_of_f32(c.u));
    s->drv.write_field("fill_level", m54::bytes_of_f32(c.phi_in));
    s->drv.setup();
    std::unique_ptr<sm::BlockGroup> g = make_group(cfg, d, m54::Cuts{{}, {6}, {}}, {false, false, false});
    g->write_field("celltype", kind_words_with_prescribed(reg, c.kind));
    g->write_field("rho", m54::bytes_of_f32(c.rho));
    g->write_field("u", m54::bytes_of_f32(c.u));
    g->write_field("fill_level", m54::bytes_of_f32(c.phi_in));
    g->setup();
    std::vector<std::vector<double>> rows;
    std::uint64_t peak = 0, host_mismatch = 0, block_mismatch = 0, positive = 0;
    std::size_t state_diff = 0;
    for (std::uint64_t t = 0; t <= steps; t += every) {
        if (t > 0) {
            s->drv.run(every, "writing");
            g->run(every, "writing");
        }
        const sm::FsMassSums ks = s->drv.fs_mass_total();
        const sm::FsMassSums kg = g->fs_mass_total();
        const std::uint64_t host = host_inv5(reg, d, s->drv.read_field("celltype"), m54::f32_of_bytes(s->drv.read_field("fill_level")));
        peak = std::max(peak, ks.n_inv5);
        positive += ks.n_inv5 > 0 ? 1u : 0u;
        host_mismatch += host == ks.n_inv5 ? 0u : 1u;
        block_mismatch += kg.n_inv5 == ks.n_inv5 && kg.mass_raw == ks.mass_raw ? 0u : 1u;
        rows.push_back({static_cast<double>(t), static_cast<double>(ks.n_inv5), static_cast<double>(host), static_cast<double>(kg.n_inv5), static_cast<double>(ks.n_f), static_cast<double>(ks.n_i), static_cast<double>(ks.n_g), ks.mass});
    }
    const Snap a = m58::take(s->drv);
    const Snap b = m58::take(*g);
    state_diff = m58::compare(reg, d, a, b).total();
    write_csv(case_dir("fs52_count") / ("fs52_count_" + slug() + ".csv"), {"t", "n_inv5_kernel", "n_inv5_host", "n_inv5_two_blocks", "n_f", "n_i", "n_g", "M_tot"}, rows);
    MESSAGE("B5: peak count " << peak << ", output steps with a positive count " << positive << " of " << rows.size() << ", host mismatches " << host_mismatch << ", one against two blocks mismatches " << block_mismatch << ", final state differences " << state_diff);
    CHECK_MESSAGE(host_mismatch == 0, "the kernel count differs from the host count at " << host_mismatch << " output steps");
    CHECK_MESSAGE(block_mismatch == 0, "the two-block count or total differs from the one-block value at " << block_mismatch << " output steps");
    CHECK_MESSAGE(state_diff == 0, "the final states differ between one and two blocks: " << state_diff << " values");
    CHECK_MESSAGE(positive > 0, "the count is zero at every output step: the case does not exercise FS-52");
    record({"B5 FS-52 count at output steps", "FS-52", "24x12x12", std::to_string(steps), "peak count", static_cast<double>(peak), "kernel = host at every output step; positive at some", (host_mismatch + block_mismatch == 0 && positive > 0) ? "pass" : "FAIL",
            0.0, "output steps with a positive count " + std::to_string(positive) + " of " + std::to_string(rows.size())});
}
