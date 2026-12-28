#include <chrono>

#include "m58_restart_lib.hpp"

using namespace turbolbm_m58;

namespace {

using Clock = std::chrono::steady_clock;
double since(const Clock::time_point& t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

const Trace& world_trace(const World& w) {
    static std::map<std::string, std::unique_ptr<Trace>> cache;
    auto it = cache.find(w.name);
    if (it == cache.end()) it = cache.emplace(w.name, std::make_unique<Trace>(run_trace(single(w.c.dims, w.par), w.c, w.steps, true, w.stride))).first;
    return *it->second;
}

void csv_row(const World& w, const std::string& part, const char* layer, const Conv& c) {
    const std::filesystem::path p = results_dir() / "m5_8_periodic.csv";
    static bool first = true;
    const bool fresh = first;
    std::ofstream o(p, first ? std::ios::trunc : std::ios::app);
    first = false;
    if (fresh) o << "world,partition,layers,gi,i_f,ig,fi\n";
    o << '"' << w.name << "\",\"" << part << "\"," << layer << ',' << c.gi << ',' << c.i_f << ',' << c.ig << ',' << c.fi << '\n';
}

void val4_world(const World& w) {
    const auto t_all = Clock::now();
    const Trace& tr = world_trace(w);
    const md::ModelRegistry& reg = single(w.c.dims, w.par).built.registry;
    MESSAGE(w.name << ": reference run of " << w.steps << " steps on one block: " << since(t_all) << " s");
    const Conv seam = seam_conversions(tr, w.c.dims, w.per);
    MESSAGE(w.name << ": conversions in the seam layers: " << seam.str());
    csv_row(w, "-", "seam", seam);
    CHECK_MESSAGE(seam.all() > 0, w.name << ": no conversion in the layers at the periodic seam: the case does not test the periodic faces");
    CHECK_MESSAGE((seam.gi > 0 && seam.ig > 0), w.name << ": G->I and I->G conversions at the seam are both required (" << seam.str() << ")");
    for (const Part& p : w.parts) {
        const Conv cut = conversions_over(tr, w.c.dims, p.cuts);
        MESSAGE(w.name << ", " << p.name << ": conversions in the cut layers: " << cut.str());
        csv_row(w, p.name, "cut", cut);
        CHECK_MESSAGE((cut.gi > 0 && cut.ig > 0), w.name << ", " << p.name << ": G->I and I->G conversions in the cut layers are required (" << cut.str() << ")");
    }
    for (const Part& p : w.parts) {
        const auto t0 = Clock::now();
        sm::BlockGroup& g = group(w.c.dims, p.cuts, w.par, Store::f32, {}, "", w.per);
        const Run r = run_against(g, w.c, tr, reg, w.steps, true, w.per, p.cuts);
        CHECK_MESSAGE(r.error.empty(), w.name << ", " << p.name << ": the group refused or failed: " << r.error);
        if (r.error.empty())
            CHECK_MESSAGE(r.total == 0, w.name << ", " << p.name << ": first difference at step " << (r.first_diff ? *r.first_diff : 0) << ", " << r.where << "; " << describe_diff(r.at_first) << "; " << r.total << " differing values over " << r.compared << " compared steps");
        MESSAGE(w.name << ", " << p.name << ": " << r.compared << " steps compared, " << since(t0) << " s");
    }
    const Part p2 = w.parts.front();
    const std::uint64_t csteps = std::min<std::uint64_t>(w.steps, 60);
    for (const std::vector<std::string>& drop : {std::vector<std::string>{"f"}, std::vector<std::string>{"celltype:phase"}}) {
        sm::BlockGroup& g = group(w.c.dims, p2.cuts, w.par, Store::f32, drop, "", w.per);
        const Run r = run_against(g, w.c, tr, reg, csteps, true, w.per, p2.cuts);
        CHECK_MESSAGE(r.error.empty(), "control: the group refused or failed: " << r.error);
        if (r.error.empty()) {
            CHECK_MESSAGE(r.first_diff.has_value(), w.name << ": dropping " << drop[0] << " from the exchange records changes nothing in " << csteps << " steps (a control that does not bite)");
            if (r.first_diff) MESSAGE(w.name << ": control without " << drop[0] << ": first difference at step " << *r.first_diff << ", " << r.where);
        }
    }
    MESSAGE(w.name << ": VAL-4 total " << since(t_all) << " s");
}

void val5_world(const World& w, std::uint64_t n) {
    const auto t_all = Clock::now();
    const md::ModelConfig cfg = config58(w.c.dims, w.par);
    const md::ModelRegistry& reg = single(w.c.dims, w.par).built.registry;
    Single& s = single(w.c.dims, w.par);
    load_single(s, w.c);
    s.drv.run(n, "writing");
    const Snap at_n = take(s.drv);
    std::size_t parked = 0;
    for (const float v : turbolbm_m54::f32_of_bytes(at_n.mex)) parked += v != 0.0f ? 1u : 0u;
    const MassView mass_n = mass_view(s.drv);
    s.drv.run(n, "writing");
    const Final ref = finalise(s);
    MESSAGE(w.name << ": checkpoint at n = " << n << ": " << parked << " cells hold parked excess mass, " << count_marks(reg, at_n) << " carry a mark");
    const Part eight = w.parts.back(), four = w.parts[1];
    const auto mass_after_restore = [&](sm::BlockGroup& g, const char* what) {
        try {
            const MassView v = mass_view(g);
            CHECK_MESSAGE(((v.raw == mass_n.raw) && (v.fluid_raw == mass_n.fluid_raw)), w.name << ", " << what << ": M_tot or the fluid mass right after restore() differs from the single block");
        } catch (const std::exception& e) {
            FAIL_CHECK(w.name << ": " << std::string(e.what()));
        }
    };
    try {
        {
            sm::BlockGroup& gc = group(w.c.dims, eight.cuts, w.par, Store::f32, {}, "cont", w.per);
            sm::BlockGroup& gr = group(w.c.dims, eight.cuts, w.par, Store::f32, {}, "rest", w.per);
            load_group(gc, w.c);
            gc.run(n, "writing");
            const std::vector<sm::RawState> states = gc.raw_states();
            gc.run(n, "writing");
            const std::vector<sm::RawState> cont_states = gc.raw_states();
            const std::vector<std::byte> cont_f = gc.raw_owned("f");
            const Final cont = finalise(gc);
            gr.restore(states);
            mass_after_restore(gr, "same partition");
            gr.run(n, "writing");
            const std::vector<sm::RawState> rest_states = gr.raw_states();
            CHECK_MESSAGE((gr.raw_owned("f") == cont_f), w.name << ": an owned raw population slot of the restored run differs from the continuous run of the same partition");
            for (std::size_t b = 0; b < rest_states.size(); ++b) CHECK_MESSAGE((rest_states[b].fields == cont_states[b].fields), w.name << ": block " << b << ": the raw state of the restored run differs from the continuous run");
            const Final rest = finalise(gr);
            std::string text;
            CHECK_MESSAGE(compare_final(reg, w.c.dims, ref, rest, text, w.per) == 0, w.name << ": same partition restart against the single block of 2 n steps: " << text);
            if (parked > 0) {
                std::vector<sm::RawState> zeroed = states;
                REQUIRE(zero_excess(zeroed) > 0);
                gr.restore(zeroed);
                gr.run(n, "writing");
                CHECK_MESSAGE(compare(reg, w.c.dims, cont.snap, take(gr), w.per).total() > 0, w.name << ": control: a restart with the excess mass zeroed gives the same run");
            }
        }
        {
            sm::BlockGroup& src = group(w.c.dims, Cuts{{}, {}, {}}, w.par, Store::f32, {}, "src", w.per);
            sm::BlockGroup& dst = group(w.c.dims, four.cuts, w.par, Store::f32, {}, "rest", w.per);
            load_group(src, w.c);
            src.run(n, "writing");
            const std::vector<sm::RawState> states = src.raw_states();
            const std::vector<sm::RawState> moved = repartitioned(src, states, dst, cfg, w.c.dims, "per_1_to_4");
            dst.restore(moved);
            mass_after_restore(dst, "1 -> 2 x 2");
            dst.run(n, "writing");
            const Final got = finalise(dst);
            std::string text;
            CHECK_MESSAGE(compare_final(reg, w.c.dims, ref, got, text, w.per) == 0, w.name << ": 1 -> " << four.name << " restart against the single block of 2 n steps: " << text);
        }
    } catch (const std::exception& e) {
        FAIL(w.name << ": " << std::string(e.what()));
    }
    MESSAGE(w.name << ": VAL-5 total " << since(t_all) << " s");
}

}

TEST_CASE("F1 periodic x (mixed faces): 1 block against 2, 2 x 2 and 2 x 2 x 2 blocks over a periodic cut, 60 steps, census at cuts and seam, controls") { val4_world(world_px()); }
TEST_CASE("F1 periodic x and y (mixed faces): 1 block against 2, 2 x 2 and 2 x 2 x 2 blocks over periodic cuts, 60 steps, census at cuts and seam, controls") { val4_world(world_pxy()); }
TEST_CASE("F1 periodic x and periodic x y: checkpoint after 30 steps, restart on the same and on another partition, 30 more steps") {
    val5_world(world_px(), 30);
    val5_world(world_pxy(), 30);
}
TEST_CASE("(a) 32^3 periodic on all faces, moving drop, sigma 0.01, 200 steps: 2, 2 x 2 and 2 x 2 x 2 blocks against the single block") { val4_world(world_a()); }
TEST_CASE("(b) 24^3 drop on a wall, periodic in x and y, 200 steps: 2, 2 x 2 and 2 x 2 x 2 blocks against the single block") { val4_world(world_b()); }
TEST_CASE("(a) and (b): checkpoint after n = 100 steps, restart on the same and on another partition, 100 more steps") {
    val5_world(world_a(), 100);
    val5_world(world_b(), 100);
}
