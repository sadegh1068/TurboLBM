#include <algorithm>

#include "../../l1/render_particles/m6_5_rig.hpp"

namespace {

using namespace turbolbm_m65;

#if M62_HAVE_ENGINE

const U3 kShape{48, 40, 32};
constexpr std::uint32_t kW = 64, kH = 48;
const U3 kOne{1, 1, 1}, kEight{2, 2, 2};

std::vector<P> tracer_list() {
    m62::Rng rng(0x65177ull);
    std::vector<P> v;
    auto allowed = [](const V3& x) {
        const bool near_cube = x[0] > 19.5 && x[0] < 28.5 && x[1] > 15.5 && x[1] < 24.5 && x[2] > 11.5 && x[2] < 20.5;
        return !near_cube && x[2] >= 3.0 && x[2] <= 28.0;
    };
    while (v.size() < 200) {
        const V3 x{rng.uniform(0.0, 48.0), rng.uniform(0.0, 40.0), rng.uniform(3.0, 28.0)};
        if (allowed(x)) v.push_back(P{x, false, true});
    }
    const double cut[3] = {24.0, 20.0, 16.0}, dist[4] = {-0.3, -0.05, 0.05, 0.3};
    for (int a = 0; a < 3; ++a)
        for (int d = 0; d < 4; ++d)
            for (int k = 0; k < 2; ++k) {
                V3 x{};
                do {
                    x = {rng.uniform(2.0, 46.0), rng.uniform(2.0, 38.0), rng.uniform(4.0, 27.0)};
                    x[static_cast<std::size_t>(a)] = cut[a] + dist[d];
                } while (!allowed(x));
                v.push_back(P{x, false, true});
            }
    return v;
}

rd::RasterScene i7_raster() {
    rd::RasterScene s;
    s.camera.name = "i7";
    s.camera.position = {-20.0f, 20.7f, 42.0f};
    s.camera.look_at = {24.0f, 20.0f, 16.0f};
    s.camera.up = {0.0f, 0.0f, 1.0f};
    s.camera.fov_y = 0.872664626f;
    s.camera.near_distance = 1.0f;
    s.camera.width = kW;
    s.camera.height = kH;
    s.wall_colour = {0.9f, 0.6f, 0.3f};
    s.sky.nadir = {0.0f, 0.0f, 0.0f};
    s.sky.zenith = {1.0f, 1.0f, 1.0f};
    return s;
}

std::vector<std::byte> bytes_of_image(const lag::ParticleImage& im) {
    std::vector<std::byte> out;
    auto put = [&out](const void* p, std::size_t n) {
        const std::byte* b = static_cast<const std::byte*>(p);
        out.insert(out.end(), b, b + n);
    };
    for (const lag::ParticleRecord& r : im.owned) {
        put(&r.id, 8);
        put(r.index.data(), 12);
        put(r.offset.data(), 12);
        put(&r.active, 1);
        put(&r.kind, 1);
        put(r.force.data(), 12);
        put(r.u_prev.data(), 12);
        put(&r.u_prev_valid, 1);
    }
    put(&im.state.next_id, 8);
    put(im.state.lost_count.data(), 24);
    for (const auto& f : im.state.lost_force) {
        const std::uint64_t lo = f.lo();
        const std::int64_t hi = f.hi();
        put(&lo, 8);
        put(&hi, 8);
    }
    return out;
}

struct State {
    turbolbm_m61b::FieldBytes fields;
    std::vector<std::vector<std::byte>> particles;
    std::size_t count = 0, active = 0;
    std::vector<lag::ParticleRecord> records;
};

State read_state(sa::Engine& eng) {
    State s;
    s.fields = turbolbm_m61b::owned_fields(eng, kShape);
    const std::vector<turbolbm::sim::RawState> raw = eng.raw_states();
    for (const turbolbm::sim::RawState& r : raw) {
        REQUIRE(r.particles.has_value());
        s.particles.push_back(bytes_of_image(*r.particles));
        for (const lag::ParticleRecord& p : r.particles->owned) {
            s.records.push_back(p);
            ++s.count;
            s.active += p.active;
        }
    }
    std::sort(s.records.begin(), s.records.end(), [](const lag::ParticleRecord& a, const lag::ParticleRecord& b) { return a.id < b.id; });
    return s;
}

struct Options {
    U3 blocks{1, 1, 1};
    bool graphics = false;
    unsigned steps = 20;
    int perturb_after = -1;
};

struct Series {
    std::vector<rd::Composite> frames;
    std::vector<std::uint32_t> points;
    std::map<unsigned, State> at;
    std::uint64_t step = 0;
};

void flip_one_offset(sa::Engine& eng) {
    std::vector<turbolbm::sim::RawState> states = eng.raw_states();
    for (std::size_t b = states.size(); b-- > 0;) {
        if (!states[b].particles || states[b].particles->owned.size() < 4) continue;
        std::uint32_t bits;
        std::memcpy(&bits, &states[b].particles->owned[3].offset[0], 4);
        bits ^= 1u;
        std::memcpy(&states[b].particles->owned[3].offset[0], &bits, 4);
        eng.restore(states);
        return;
    }
    FAIL("no block holds 4 owned particles");
}

Series run(const Options& o) {
    be::Device* dev = &be::test_device();
    turbolbm::sim::DriverOptions dopt;
    dopt.allow_lagrangian = true;
    md::ModelConfig cfg = tracer_config(kShape, false, o.graphics);
    std::unique_ptr<sa::Engine> eng = sa::make_engine(o.blocks, {true, true, true}, std::span<be::Device* const>(&dev, 1), turbolbm_m61b::modules(), cfg, dopt);
    const turbolbm_m61b::Initial init = turbolbm_m61b::initial_state(kShape, eng->celltypes());
    eng->upload_initial("celltype", init.celltype);
    eng->upload_initial("rho", init.rho);
    eng->upload_initial("u", init.u);
    eng->upload_initial("iso", init.iso);
    eng->setup();
    std::vector<lag::ParticleRecord> recs;
    for (const P& p : tracer_list()) recs.push_back(record_of(p));
    eng->particle_create(recs);
    std::unique_ptr<sa::ImageOutputs> out;
    Series s;
    if (o.graphics) {
        sa::ProbeFrameOptions po;
        po.width = kW;
        po.height = kH;
        po.colour_by = "u";
        po.every = 1;
        m62::set_raster(po, i7_raster());
        TracerCfg tc;
        tc.range_max = 0.05f;
        tc.count_points = true;
        M65_SET_TRACERS(po, tc);
        out = std::make_unique<sa::ImageOutputs>(*eng, po);
        s.frames.push_back(m62::composite_of(*out));
        std::uint32_t pts = 0;
        for (std::uint32_t c : tracer_counts(*out)) pts += c;
        s.points.push_back(pts);
    }
    for (unsigned t = 1; t <= o.steps; ++t) {
        eng->run(1);
        REQUIRE(eng->step() == t);
        if (out) {
            CHECK_MESSAGE(sa::last_frame_time(*out) == t, "the frame of step " << t << " has time " << sa::last_frame_time(*out));
            s.frames.push_back(out->composite());
            std::uint32_t pts = 0;
            for (std::uint32_t c : tracer_counts(*out)) pts += c;
            s.points.push_back(pts);
        }
        if (o.perturb_after == static_cast<int>(t)) flip_one_offset(*eng);
        if (t == 1 || t == 10 || t == o.steps) s.at[t] = read_state(*eng);
    }
    eng->finish();
    s.step = eng->step();
    return s;
}

std::string label(const U3& b) { return std::to_string(b[0]) + "x" + std::to_string(b[1]) + "x" + std::to_string(b[2]) + " blocks"; }

std::size_t particle_bytes_differing(const State& a, const State& b, std::string* first = nullptr) {
    std::size_t n = 0;
    if (a.particles.size() != b.particles.size()) return 1;
    for (std::size_t k = 0; k < a.particles.size(); ++k) {
        if (a.particles[k].size() != b.particles[k].size()) {
            n += std::max(a.particles[k].size(), b.particles[k].size()) - std::min(a.particles[k].size(), b.particles[k].size()) + 1;
            continue;
        }
        for (std::size_t i = 0; i < a.particles[k].size(); ++i)
            if (a.particles[k][i] != b.particles[k][i]) {
                if (first && first->empty()) *first = "block " + std::to_string(k) + " byte " + std::to_string(i);
                ++n;
            }
    }
    return n;
}

void i7(unsigned steps) {
    std::vector<Series> on;
    for (const U3& blocks : {kOne, kEight}) {
        Options o;
        o.blocks = blocks;
        o.steps = steps;
        const Series without = run(o);
        o.graphics = true;
        const Series with = run(o);
        REQUIRE(with.step == steps);
        REQUIRE(without.at.size() == with.at.size());
        for (const auto& [t, st] : without.at) {
            const State& w = with.at.at(t);
            const turbolbm_m61b::Diff d = turbolbm_m61b::compare(st.fields, w.fields);
            if (d.bytes != 0) turbolbm_m61b::write_differences("m6_5_i7", label(blocks) + " step " + std::to_string(t), d);
            std::string names;
            for (const std::string& f : d.fields) names += f + " ";
            CHECK_MESSAGE(d.bytes == 0, label(blocks) << ", step " << t << ": " << d.bytes << " bytes of the fields differ with graphics on, in: " << names << "(first: " << (d.first.empty() ? "" : d.first[0]) << ")");
            std::string first;
            const std::size_t pb = particle_bytes_differing(st, w, &first);
            CHECK_MESSAGE(pb == 0, label(blocks) << ", step " << t << ": " << pb << " bytes of the particle state differ with graphics on (first: " << first << ")");
            CHECK_MESSAGE((st.count == w.count && st.active == w.active), label(blocks) << ", step " << t << ": particles " << st.count << " / " << w.count << ", active " << st.active << " / " << w.active);
            CHECK_MESSAGE(st.count == tracer_list().size(), label(blocks) << ", step " << t << ": " << st.count << " particles, expected " << tracer_list().size());
            CHECK_MESSAGE(st.active == st.count, label(blocks) << ", step " << t << ": " << st.count - st.active << " particles are inactive (lost in the walls or the faces): the scene is not the one of the case");
        }
        REQUIRE(with.points.size() == steps + 1);
        for (unsigned t = 0; t <= steps; ++t) CHECK_MESSAGE(with.points[t] > 100, label(blocks) << ", step " << t << ": the point counter is " << with.points[t] << ", the tracers are not drawn");
        std::size_t diff_px = 0;
        for (std::size_t k = 0; k < with.frames.front().colour.size(); ++k) diff_px += (with.frames.front().colour[k] != with.frames.back().colour[k] || with.frames.front().depth[k] != with.frames.back().depth[k]) ? 1 : 0;
        CHECK_MESSAGE(diff_px >= 5, label(blocks) << ": the frames of step 0 and step " << steps << " differ in " << diff_px << " pixels: the tracers do not move or are not drawn");
        const State& first = without.at.begin()->second;
        const State& last = without.at.rbegin()->second;
        std::size_t moved = 0;
        for (std::size_t k = 0; k < first.records.size() && k < last.records.size(); ++k) {
            float d = 0;
            for (int a = 0; a < 3; ++a) d = std::max(d, std::abs((last.records[k].index[static_cast<std::size_t>(a)] - first.records[k].index[static_cast<std::size_t>(a)]) + (last.records[k].offset[static_cast<std::size_t>(a)] - first.records[k].offset[static_cast<std::size_t>(a)])));
            moved += d > 0.1f ? 1 : 0;
        }
        CHECK_MESSAGE((moved >= 20 || steps < 10), label(blocks) << ": only " << moved << " particles moved by more than 0.1 cell between step 1 and step " << steps);
        on.push_back(with);
    }
    REQUIRE(on[0].frames.size() == on[1].frames.size());
    for (std::size_t t = 0; t < on[0].frames.size(); ++t) {
        const bool same = on[0].frames[t].colour == on[1].frames[t].colour && on[0].frames[t].depth == on[1].frames[t].depth;
        CHECK_MESSAGE(same, "the raster frame with tracers of 1 block and of 8 blocks differ at step " << t);
    }
}

#endif

}

TEST_CASE("I7 tracers: fields, populations and the particle state bit-identical with the tracers drawn and not, 20 steps, frame every step, 1 block and 2 x 2 x 2 blocks") {
#if M62_HAVE_ENGINE
    i7(20);
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("I7 tracers, the 200 steps of the gate" * doctest::test_suite("full")) {
#if M62_HAVE_ENGINE
    i7(200);
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("I7 tracers control (a): a one-bit change of the offset of one particle is detected at the step of the change, on 1 block and on 2 x 2 x 2 blocks") {
#if M62_HAVE_ENGINE
    for (const U3& blocks : {kOne, kEight}) {
        INFO(label(blocks));
        Options o;
        o.blocks = blocks;
        o.steps = 20;
        o.graphics = true;
        const Series reference = run(o);
        for (int k : {10, 20}) {
            Options p = o;
            p.steps = static_cast<unsigned>(k);
            p.perturb_after = k;
            const Series changed = run(p);
            std::string first;
            const std::size_t n = particle_bytes_differing(reference.at.at(static_cast<unsigned>(k)), changed.at.at(static_cast<unsigned>(k)), &first);
            CHECK_MESSAGE(n == 1, "step " << k << ": the particle state differs in " << n << " bytes, the flip is one bit of one byte (first: " << first << ")");
            const turbolbm_m61b::Diff d = turbolbm_m61b::compare(reference.at.at(static_cast<unsigned>(k)).fields, changed.at.at(static_cast<unsigned>(k)).fields);
            CHECK_MESSAGE(d.bytes == 0, "step " << k << ": the fields differ although only a particle offset was changed");
        }
        const Series again = run(o);
        for (unsigned t : {1u, 10u, 20u}) CHECK(particle_bytes_differing(reference.at.at(t), again.at.at(t)) == 0);
    }
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("rig of I7: without graphics the 224 tracers stay active for 20 steps on 1 and 8 blocks, they move, and the state is read at the three steps") {
#if M62_HAVE_ENGINE
    for (const U3& blocks : {kOne, kEight}) {
        INFO(label(blocks));
        Options o;
        o.blocks = blocks;
        o.steps = 20;
        const Series s = run(o);
        REQUIRE(s.at.size() == 3);
        for (const auto& [t, st] : s.at) {
            CHECK_MESSAGE(st.count == 224, "step " << t << ": " << st.count << " particles");
            CHECK_MESSAGE(st.active == 224, "step " << t << ": " << st.active << " active particles");
            CHECK(st.particles.size() == static_cast<std::size_t>(blocks[0]) * blocks[1] * blocks[2]);
        }
        const State& first = s.at.begin()->second;
        const State& last = s.at.rbegin()->second;
        REQUIRE(first.records.size() == 224);
        std::size_t moved = 0;
        for (std::size_t k = 0; k < 224; ++k) moved += (first.records[k].index != last.records[k].index || std::memcmp(first.records[k].offset.data(), last.records[k].offset.data(), 12) != 0) ? 1 : 0;
        CHECK_MESSAGE(moved >= 100, "only " << moved << " particles changed their position between step 1 and step 20");
    }
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("rig of I7: the one-bit change of a particle offset (control a) is seen by the comparison of the states without graphics, as exactly one byte, on 1 and 8 blocks") {
#if M62_HAVE_ENGINE
    for (const U3& blocks : {kOne, kEight}) {
        INFO(label(blocks));
        Options o;
        o.blocks = blocks;
        o.steps = 20;
        const Series reference = run(o);
        Options p = o;
        p.steps = 10;
        p.perturb_after = 10;
        const Series changed = run(p);
        std::string first;
        CHECK_MESSAGE(particle_bytes_differing(reference.at.at(10), changed.at.at(10), &first) == 1, "the flip is not reported as one byte (first: " << first << ")");
        CHECK(turbolbm_m61b::compare(reference.at.at(10).fields, changed.at.at(10).fields).bytes == 0);
        CHECK(particle_bytes_differing(reference.at.at(1), changed.at.at(1)) == 0);
    }
#else
    M62_NEED_ENGINE();
#endif
}
