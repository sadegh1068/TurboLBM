#include <chrono>

#include "../../l1/render_isosurface/m6_3_rig.hpp"

namespace {

using namespace turbolbm_m63;

#if M62_HAVE_ENGINE

constexpr U3 kFs{24, 24, 24};
constexpr unsigned kSteps = 20;

template <class Cfg>
bool request_fs_halos(Cfg& c) {
    if constexpr (requires { c.component_halos; }) {
        using R = typename std::decay_t<decltype(c.component_halos)>::value_type;
        c.component_halos.push_back(R{"celltype", 2, md::HaloShape::full});
        c.component_halos.push_back(R{"fill_level", 2, md::HaloShape::full});
        return true;
    } else {
        return false;
    }
}

md::ModelConfig fs_model(bool halo_requests) {
    md::ModelConfig cfg;
    cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "output.fields", "free_surface"};
    cfg.storage["f"] = md::Elem::f32;
    cfg.wall = md::WallMode::one_step;
    cfg.f16s = md::F16sVariant::software;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing};
    cfg.block = md::BlockGeometry{kFs, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    cfg.params["omega"] = md::ParamValue{{1.6}, false};
    cfg.params["body_force"] = md::ParamValue{{0.0, 0.0, -2.0e-5}, false};
    cfg.params["sigma"] = md::ParamValue{{0.0}, false};
    cfg.params["velocity_clamp"] = md::ParamValue{{0.57735027}, false};
    cfg.params["mark_epsilon"] = md::ParamValue{{0.0}, false};
    if (halo_requests && !request_fs_halos(cfg)) FAIL("interface missing: ModelConfig::component_halos");
    return cfg;
}

std::unique_ptr<sa::Engine> fs_engine(const U3& blocks, bool halo_requests) {
    be::Device* dev = &be::test_device();
    std::unique_ptr<sa::Engine> eng = sa::make_engine(blocks, {false, false, false}, std::span<be::Device* const>(&dev, 1), turbolbm_m61b::modules(), fs_model(halo_requests), turbolbm::sim::DriverOptions{});
    const md::BitGroup* kind = eng->celltypes().find("kind");
    REQUIRE(kind != nullptr);
    const std::size_t width = md::elem_bytes(eng->celltypes().elem());
    const std::uint32_t fluid = kind->code("fluid"), wall = kind->code("wall");
    const std::size_t n = static_cast<std::size_t>(kFs[0]) * kFs[1] * kFs[2];
    std::vector<std::byte> ct(n * width, std::byte{0});
    std::vector<float> phi(n, 0.0f);
    for (std::uint32_t z = 0; z < kFs[2]; ++z)
        for (std::uint32_t y = 0; y < kFs[1]; ++y)
            for (std::uint32_t x = 0; x < kFs[0]; ++x) {
                const std::size_t i = x + static_cast<std::size_t>(kFs[0]) * (y + static_cast<std::size_t>(kFs[1]) * z);
                const bool outer = x == 0 || y == 0 || z == 0 || x + 1 == kFs[0] || y + 1 == kFs[1] || z + 1 == kFs[2];
                std::memcpy(&ct[i * width], outer ? &wall : &fluid, width);
                if (!outer) {
                    const double r = std::sqrt((x - 12.0) * (x - 12.0) + (y - 12.0) * (y - 12.0) + (z - 15.0) * (z - 15.0));
                    phi[i] = static_cast<float>(std::fmin(std::fmax(0.5 - (r - 6.0), 0.0), 1.0));
                }
            }
    const std::vector<float> rho(n, 1.0f), u(3 * n, 0.0f);
    eng->upload_initial("celltype", ct);
    eng->upload_initial("rho", turbolbm_m61b::bytes_of(rho));
    eng->upload_initial("u", turbolbm_m61b::bytes_of(u));
    eng->upload_initial("fill_level", turbolbm_m61b::bytes_of(phi));
    eng->setup();
    return eng;
}

rd::RasterScene fs_raster() {
    rd::RasterScene s;
    s.camera.name = "fs";
    s.camera.position = {-20.3f, -15.7f, 30.2f};
    s.camera.look_at = {11.6f, 11.9f, 10.3f};
    s.camera.up = {0.0f, 0.0f, 1.0f};
    s.camera.fov_y = 0.872664626f;
    s.camera.near_distance = 1.0f;
    s.camera.width = kImgW;
    s.camera.height = kImgH;
    s.wall_colour = {0.9f, 0.6f, 0.3f};
    s.sky.nadir = {0.0f, 0.0f, 0.0f};
    s.sky.zenith = {1.0f, 1.0f, 1.0f};
    return s;
}

struct Series {
    std::map<unsigned, turbolbm_m61b::FieldBytes> at;
    std::vector<rd::Composite> frames;
    double seconds = 0;
};

Series run(const U3& blocks, bool graphics, unsigned steps) {
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    Series s;
    std::unique_ptr<sa::Engine> eng = fs_engine(blocks, graphics);
    std::unique_ptr<sa::ImageOutputs> out;
    if (graphics) {
        rd::RasterScene rs = fs_raster();
        enable_iso(rs, kIso, kSurfaceColour, false);
        sa::ProbeFrameOptions po;
        po.width = rs.camera.width;
        po.height = rs.camera.height;
        po.iso_field = "fill_level";
        po.every = 1;
        set_raster(po, rs);
        out = std::make_unique<sa::ImageOutputs>(*eng, po);
        s.frames.push_back(composite_of(*out));
    }
    for (unsigned t = 1; t <= steps; ++t) {
        eng->run(1);
        REQUIRE(eng->step() == t);
        if (out) {
            CHECK_MESSAGE(sa::last_frame_time(*out) == t, "the frame of step " << t << " has time " << sa::last_frame_time(*out));
            s.frames.push_back(out->composite());
        }
        if (t == 1 || t == 10 || t == steps) s.at[t] = turbolbm_m61b::owned_fields(*eng, kFs);
    }
    eng->finish();
    s.seconds = std::chrono::duration<double>(clock::now() - t0).count();
    return s;
}

std::size_t bytes_differing(const turbolbm_m61b::FieldBytes& a, const turbolbm_m61b::FieldBytes& b, const std::string& only = "") {
    std::size_t n = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!only.empty() && a[i].first != only) continue;
        for (std::size_t k = 0; k < a[i].second.size(); ++k) n += a[i].second[k] != b[i].second[k];
    }
    return n;
}

void i7_i8_free_surface(unsigned steps) {
    const Series off1 = run({1, 1, 1}, false, steps);
    const Series off8 = run({2, 2, 2}, false, steps);
    MESSAGE("free surface 24^3, " << steps << " steps, graphics off: 1 block " << off1.seconds << " s, 2 x 2 x 2 blocks " << off8.seconds << " s (other processes on the machine are not controlled; the program cache is whatever the run found)");
    REQUIRE(off1.at.size() == 3);
    CHECK(bytes_differing(off1.at.at(1), off1.at.at(steps), "fill_level") > 0);
    CHECK(bytes_differing(off1.at.at(1), off1.at.at(steps), "u") > 0);
    const Series on1 = run({1, 1, 1}, true, steps);
    const Series on8 = run({2, 2, 2}, true, steps);
    MESSAGE("graphics on: 1 block " << on1.seconds << " s, 2 x 2 x 2 blocks " << on8.seconds << " s");
    CHECK_MESSAGE((steps > 20 || off1.seconds + off8.seconds + on1.seconds + on8.seconds <= 240.0), "the four runs need " << off1.seconds + off8.seconds + on1.seconds + on8.seconds << " s on this machine; the limit of 60 s per run asks for a smaller lattice");
    std::ofstream diff_csv(output_dir("img_i7_free_surface") / "first_differences.csv");
    diff_csv << "blocks,step,field,byte_count\n";
    for (const auto& pr : {std::make_pair(std::string("1 block"), std::make_pair(&off1, &on1)), std::make_pair(std::string("2x2x2 blocks"), std::make_pair(&off8, &on8))})
        for (const auto& [t, fields] : pr.second.first->at) {
            const turbolbm_m61b::Diff d = turbolbm_m61b::compare(fields, pr.second.second->at.at(t));
            std::string names;
            for (const std::string& f : d.fields) names += f + " ";
            if (d.bytes != 0) diff_csv << pr.first << "," << t << "," << names << "," << d.bytes << "\n";
            CHECK_MESSAGE(d.bytes == 0, pr.first << ", step " << t << ": " << d.bytes << " bytes differ with the isosurface frame drawn, in the fields: " << names << "");
        }
    REQUIRE(on1.frames.size() == steps + 1);
    REQUIRE(on8.frames.size() == steps + 1);
    int first_bad = -1;
    for (unsigned t = 0; t <= steps; ++t)
        if (first_bad < 0 && frames_differ(on1.frames[t], on8.frames[t]) != 0) first_bad = static_cast<int>(t);
    CHECK_MESSAGE(first_bad < 0, "the frame of 1 block and of 2 x 2 x 2 blocks differ first at step " << first_bad);
    for (unsigned t = 0; t <= steps; ++t) {
        std::size_t covered = 0;
        for (std::uint32_t d : on1.frames[t].depth) covered += d != 0xFFFFFFFFu;
        CHECK_MESSAGE(covered >= 300, "step " << t << ": the frame covers only " << covered << " pixels");
    }
    CHECK(frames_differ(on1.frames[1], on1.frames[steps]) > 0);
    write_frame_png(output_dir("img_i7_free_surface") / ("frame_step" + std::to_string(steps) + "_one_block.png"), on1.frames[steps]);
}

#endif

}

TEST_CASE("I7 and I8 free surface: fields bit-identical with the isosurface frame every step, frames of 1 and 8 blocks equal at every step, 20 steps") {
#if M62_HAVE_ENGINE
    i7_i8_free_surface(kSteps);
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("I7 and I8 free surface, the 200 steps of the gate" * doctest::test_suite("full")) {
#if M62_HAVE_ENGINE
    i7_i8_free_surface(200);
#else
    M62_NEED_ENGINE();
#endif
}
