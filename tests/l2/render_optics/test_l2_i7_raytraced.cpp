#include <algorithm>

#include "m6_4b_rig.hpp"

namespace {

using namespace turbolbm_m64b;

#if M62_HAVE_ENGINE

struct SetDef {
    std::string name;
    U3 shape;
    std::function<std::unique_ptr<sa::Engine>(const U3&, bool)> engine;
    std::function<sa::ProbeFrameOptions()> frame;
    bool particles = false;
};

sa::ProbeFrameOptions raytraced_options(rd::RasterScene rs, const std::string& iso_field) {
    enable_iso(rs, kIso, kSurfaceColour, false);
    sa::ProbeFrameOptions opt;
    opt.width = rs.camera.width;
    opt.height = rs.camera.height;
    opt.every = 1;
    opt.iso_field = iso_field;
    set_raster(opt, rs);
    set_raytrace_option(opt);
    m64b::set_ray_shading(opt, 1, 1.333f);
    return opt;
}

std::vector<SetDef> sets() {
    std::vector<SetDef> v;
    v.push_back({"plain flow", kPlain, plain_engine, [] { return raytraced_options(plain_raster(80, 60), "iso"); }, false});
    v.push_back({"free surface", kFs, fs_engine, [] { return raytraced_options(fs_raster(80, 60), "fill_level"); }, false});
    v.push_back({"thermal with tracers", kThermal, thermal_engine, [] { return raytraced_options(thermal_raster(80, 60), "iso"); }, true});
    return v;
}

struct Series {
    std::map<unsigned, turbolbm_m61b::FieldBytes> at;
    std::map<unsigned, std::vector<std::byte>> parts;
    std::size_t covered_last = 0;
    double seconds = 0;
};

void flip_one_slot(sa::Engine& eng) {
    std::vector<turbolbm::sim::RawState> states = eng.raw_states();
    const auto places = eng.partition();
    REQUIRE(states.size() == places.size());
    const std::size_t b = states.size() == 1 ? 0 : 7;
    const md::BlockGeometry g{places[b].owned, places[b].split, places[b].halo};
    const std::size_t n = static_cast<std::size_t>(states.size() == 1 ? g.owned_index(10, 10, 10) : g.owned_index(3, 2, 1));
    for (auto& [name, bytes] : states[b].fields)
        if (name == "f") {
            const std::size_t at = (3 * static_cast<std::size_t>(g.cells_padded()) + n) * 4;
            REQUIRE(at < bytes.size());
            bytes[at] ^= std::byte{1};
            eng.restore(states);
            return;
        }
    FAIL("raw state has no field f");
}

Series run(const SetDef& set, const U3& blocks, bool graphics, unsigned steps, int perturb_after = -1) {
    const auto t0 = std::chrono::steady_clock::now();
    Series s;
    std::unique_ptr<sa::Engine> eng = set.engine(blocks, graphics);
    std::unique_ptr<sa::ImageOutputs> out;
    if (graphics) out = std::make_unique<sa::ImageOutputs>(*eng, set.frame());
    for (unsigned t = 1; t <= steps; ++t) {
        eng->run(1);
        REQUIRE(eng->step() == t);
        if (out) CHECK_MESSAGE(sa::last_frame_time(*out) == t, "the frame of step " << t << " has time " << sa::last_frame_time(*out));
        if (perturb_after == static_cast<int>(t)) flip_one_slot(*eng);
        if (t == 1 || t == 10 || t == steps) {
            s.at[t] = turbolbm_m61b::owned_fields(*eng, set.shape);
            if (set.particles) s.parts[t] = particle_bytes(*eng);
        }
    }
    if (out) {
        const rd::Composite c = out->composite();
        for (std::uint32_t d : c.depth) s.covered_last += d != 0xFFFFFFFFu;
    }
    eng->finish();
    s.seconds = seconds_since(t0);
    return s;
}

std::string label(const U3& b) { return blocks_label(b) + " blocks"; }

std::size_t f_bytes_differing(const Series& a, const Series& b, unsigned t) {
    const auto& x = a.at.at(t);
    const auto& y = b.at.at(t);
    std::size_t n = 0;
    for (std::size_t i = 0; i < x.size(); ++i)
        if (x[i].first == "f")
            for (std::size_t k = 0; k < x[i].second.size(); ++k) n += x[i].second[k] != y[i].second[k];
    return n;
}

void i7_set(const SetDef& set, unsigned steps) {
    double total = 0;
    for (const U3& blocks : {U3{1, 1, 1}, U3{2, 2, 2}}) {
        INFO(set.name << ", " << label(blocks));
        const Series off = run(set, blocks, false, steps);
        const Series on = run(set, blocks, true, steps);
        total += off.seconds + on.seconds;
        MESSAGE(set.name << ", " << label(blocks) << ", " << steps << " steps: graphics off " << off.seconds << " s, graphics on (raytraced frame, depth 1, every step) " << on.seconds << " s; the frame of the last step covers " << on.covered_last << " pixels");
        REQUIRE(off.at.size() == on.at.size());
        for (const auto& [t, fields] : off.at) {
            const turbolbm_m61b::Diff d = turbolbm_m61b::compare(fields, on.at.at(t));
            if (d.bytes != 0) turbolbm_m61b::write_differences("img_i7_raytraced_" + std::to_string(steps), set.name + ", " + label(blocks) + " step " + std::to_string(t), d);
            std::string names;
            for (const std::string& f : d.fields) names += f + " ";
            CHECK_MESSAGE(d.bytes == 0, set.name << ", " << label(blocks) << ", step " << t << ": " << d.bytes << " bytes differ with the raytraced frame drawn, in the fields: " << names << "(first: " << (d.first.empty() ? "" : d.first[0])
                                                 << ")");
            if (set.particles) CHECK_MESSAGE(off.parts.at(t) == on.parts.at(t), set.name << ", " << label(blocks) << ", step " << t << ": a particle attribute differs with the raytraced frame drawn");
        }
        CHECK_MESSAGE(on.covered_last >= 100, "the raytraced frame of the last step covers only " << on.covered_last << " pixels: the ray pass did not run on a surface");
        CHECK_MESSAGE(turbolbm_m61b::compare(off.at.at(1), off.at.at(steps)).bytes > 0, "the fields at step " << steps << " equal those at step 1: the state does not change");
        if (set.particles) CHECK_MESSAGE(off.parts.at(1) != off.parts.at(steps), "the tracers did not move between step 1 and step " << steps);
    }
    CHECK_MESSAGE((steps > 20 || total <= 4 * 90.0), set.name << ": the eight runs need " << total << " s on the CPU runtime, above 4 x 90 s; propose a smaller lattice");
}

#endif

}

TEST_CASE("I7 raytraced, plain flow: fields bit-identical with a raytraced frame (depth 1) every step, 20 steps, 1 block and 2 x 2 x 2 blocks") {
#if M62_HAVE_ENGINE
    i7_set(sets()[0], 20);
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("I7 raytraced, free surface: fields and populations bit-identical with a raytraced frame (depth 1) every step, 20 steps, 1 block and 2 x 2 x 2 blocks") {
#if M62_HAVE_ENGINE
    i7_set(sets()[1], 20);
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("I7 raytraced, thermal with tracers: fields, populations and every particle attribute bit-identical with a raytraced frame (depth 1) every step, 20 steps, 1 block and 2 x 2 x 2 blocks") {
#if M62_HAVE_ENGINE
    i7_set(sets()[2], 20);
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("I7 raytraced control (a): a one-ULP change of one population slot is detected at the step of the change, in the field f and in one byte, on all three module sets") {
#if M62_HAVE_ENGINE
    for (const SetDef& set : sets()) {
        INFO(set.name);
        const U3 one{1, 1, 1};
        const Series reference = run(set, one, false, 10);
        const Series unchanged = run(set, one, true, 10);
        CHECK(turbolbm_m61b::compare(reference.at.at(10), unchanged.at.at(10)).bytes == 0);
        const Series changed = run(set, one, true, 10, 10);
        const turbolbm_m61b::Diff d = turbolbm_m61b::compare(reference.at.at(10), changed.at.at(10));
        CHECK_MESSAGE(d.bytes > 0, "a one-ULP change of a slot at step 10 left every field equal: the comparison is blind");
        CHECK_MESSAGE(std::find(d.fields.begin(), d.fields.end(), "f") != d.fields.end(), "the change is not reported in the population field f");
        const std::size_t n = f_bytes_differing(reference, changed, 10);
        CHECK_MESSAGE(n == 1, "the population field differs in " << n << " bytes, the flip is one bit of one byte");
    }
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("I7 raytraced, plain flow, the 200 steps of the gate" * doctest::test_suite("full")) {
#if M62_HAVE_ENGINE
    i7_set(sets()[0], 200);
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("I7 raytraced, free surface, the 200 steps of the gate" * doctest::test_suite("full")) {
#if M62_HAVE_ENGINE
    i7_set(sets()[1], 200);
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("I7 raytraced, thermal with tracers, the 200 steps of the gate" * doctest::test_suite("full")) {
#if M62_HAVE_ENGINE
    i7_set(sets()[2], 200);
#else
    M62_NEED_ENGINE();
#endif
}
