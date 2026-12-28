#include "m6_4a_rig.hpp"

namespace {

using namespace turbolbm_m64a;
using turbolbm_m62::Rng;
using turbolbm_m62::key_of_float;

#if M62_HAVE_ENGINE

constexpr std::uint32_t kPixels = 20000, kChunk = 64;
constexpr std::uint32_t kEmpty = 0xFFFFFFFFu;

const char* kTestKernels = R"(
__kernel void t_ray_store(__global const uint* perm, __global const uint* rays, __global uint* depth, __global uint* ray)
{
    const uint px = perm[get_global_id(0)];
    const uint key = rays[2u * px];
    if (key != 0xFFFFFFFFu) rd_ray_store(depth, ray, px, key, rays[2u * px + 1u]);
}
__kernel void t_ray_store_old(__global const uint* perm, __global const uint* rays, __global uint* depth, __global uint* colour)
{
    const uint px = perm[get_global_id(0)];
    const uint key = rays[2u * px];
    if (key != 0xFFFFFFFFu) { depth[px] = key; colour[px] = rays[2u * px + 1u]; }
}
__kernel void t_pass1(__global const uint* perm, __global const uint* frag, __global uint* depth)
{
    const uint k = perm[get_global_id(0)];
    rd_depth_pass1(depth, frag[3u * k], frag[3u * k + 1u]);
}
__kernel void t_pass2(__global const uint* perm, __global const uint* frag, __global const uint* depth, __global uint* colour)
{
    const uint k = perm[get_global_id(0)];
    rd_depth_pass2(depth, colour, frag[3u * k], frag[3u * k + 1u], frag[3u * k + 2u]);
}
__kernel void t_resolve(__global const uint* perm, __global const uint* ray, __global const uint* depth, __global uint* colour)
{
    rd_ray_resolve(ray, depth, colour, perm[get_global_id(0)]);
}
)";

struct Content {
    std::vector<std::uint32_t> frags;
    std::vector<std::uint32_t> rays;
    std::vector<std::uint32_t> ref_depth, ref_colour;
    std::size_t lowered = 0, tie_smaller = 0, tie_larger = 0, ray_alone = 0, empty = 0, ray_wins = 0;
    std::size_t count() const { return frags.size() / 3; }
};

Content make_content(std::uint64_t seed) {
    Rng rng(seed);
    Content f;
    f.ref_depth.assign(kPixels, kEmpty);
    f.ref_colour.assign(kPixels, kEmpty);
    f.rays.assign(2ull * kPixels, kEmpty);
    const std::uint32_t weights[5] = {15, 25, 30, 20, 10};
    for (std::uint32_t px = 0; px < kPixels; ++px) {
        std::uint32_t r = rng.below(100), m = 0, acc = 0;
        for (; m < 5; ++m) {
            acc += weights[m];
            if (r < acc) break;
        }
        std::uint32_t pool[3];
        const std::uint32_t pool_size = 1 + rng.below(3);
        for (std::uint32_t k = 0; k < pool_size; ++k) pool[k] = rng.below(40) == 0 ? 0x7F800000u : key_of_float(static_cast<float>(rng.uniform(1.0, 500.0)));
        std::vector<std::array<std::uint32_t, 2>> mine;
        for (std::uint32_t n = 0; n < m; ++n) {
            const std::array<std::uint32_t, 2> fr = {pool[rng.below(pool_size)], static_cast<std::uint32_t>(rng.next() & 0x00FFFFFFu)};
            mine.push_back(fr);
            f.frags.insert(f.frags.end(), {px, fr[0], fr[1]});
        }
        bool has_ray = rng.below(100) < 60;
        std::array<std::uint32_t, 2> ray = {kEmpty, kEmpty};
        if (has_ray) {
            const std::uint32_t key = rng.below(100) < 40 ? pool[rng.below(pool_size)] : (rng.below(40) == 0 ? 0x7F800000u : key_of_float(static_cast<float>(rng.uniform(1.0, 500.0))));
            ray = {key, static_cast<std::uint32_t>(rng.next() & 0x00FFFFFFu)};
            f.rays[2ull * px] = ray[0];
            f.rays[2ull * px + 1] = ray[1];
        }
        std::uint64_t w = ~0ull;
        for (const auto& fr : mine) w = std::min(w, (static_cast<std::uint64_t>(fr[0]) << 32) | fr[1]);
        if (has_ray) w = std::min(w, (static_cast<std::uint64_t>(ray[0]) << 32) | ray[1]);
        f.ref_depth[px] = static_cast<std::uint32_t>(w >> 32);
        f.ref_colour[px] = static_cast<std::uint32_t>(w & 0xFFFFFFFFu);
        std::uint32_t min_key = kEmpty;
        for (const auto& fr : mine) min_key = std::min(min_key, fr[0]);
        if (!has_ray && mine.empty()) ++f.empty;
        if (has_ray && mine.empty()) ++f.ray_alone;
        if (has_ray && !mine.empty()) {
            if (min_key < ray[0]) ++f.lowered;
            else if (min_key > ray[0]) ++f.ray_wins;
            else {
                std::uint32_t min_col = kEmpty;
                for (const auto& fr : mine)
                    if (fr[0] == min_key) min_col = std::min(min_col, fr[1]);
                if (ray[1] < min_col) ++f.tie_smaller;
                else if (ray[1] > min_col) ++f.tie_larger;
            }
        }
    }
    return f;
}

struct Result {
    std::size_t mismatches = 0;
    std::vector<std::uint32_t> depth, colour;
};

Result run_order(be::Device& dev, be::Queue& q, be::Program& prog, be::Buffer& frag, be::Buffer& rays, const Content& f, std::uint64_t seed, bool control) {
    Rng rng(seed);
    const std::uint32_t n = static_cast<std::uint32_t>(f.count());
    std::vector<std::uint32_t> perm_px_a(kPixels), perm_px_b(kPixels), perm_f1(n), perm_f2(n);
    for (std::uint32_t i = 0; i < kPixels; ++i) perm_px_a[i] = perm_px_b[i] = i;
    for (std::uint32_t i = 0; i < n; ++i) perm_f1[i] = perm_f2[i] = i;
    rng.shuffle(perm_px_a);
    rng.shuffle(perm_px_b);
    rng.shuffle(perm_f1);
    rng.shuffle(perm_f2);
    auto alloc = [&](std::size_t words) { return dev.allocate(be::BufferDesc{4ull * words, false, false}); };
    auto bpa = alloc(kPixels), bpb = alloc(kPixels), bf1 = alloc(n), bf2 = alloc(n);
    auto bdepth = alloc(kPixels), bcolour = alloc(kPixels), bray = alloc(2ull * kPixels);
    const std::vector<std::uint32_t> ones(2ull * kPixels, kEmpty);
    q.write(*bpa, 0, 4ull * kPixels, perm_px_a.data());
    q.write(*bpb, 0, 4ull * kPixels, perm_px_b.data());
    q.write(*bf1, 0, 4ull * n, perm_f1.data());
    q.write(*bf2, 0, 4ull * n, perm_f2.data());
    q.write(*bdepth, 0, 4ull * kPixels, ones.data());
    q.write(*bcolour, 0, 4ull * kPixels, ones.data());
    q.write(*bray, 0, 8ull * kPixels, ones.data());
    q.finish();
    auto launch_all = [&](be::Kernel& k, std::uint32_t count) {
        for (std::uint32_t start = 0; start < count; start += kChunk) {
            be::Launch l;
            l.dims = 1;
            l.global = {std::min(kChunk, count - start), 1, 1};
            l.local = {1, 1, 1};
            l.offset = {start, 0, 0};
            (void)q.launch(k, l);
        }
    };
    be::Kernel& k2 = prog.kernel(control ? "t_ray_store_old" : "t_ray_store");
    k2.set("perm", *bpa);
    k2.set("rays", rays);
    k2.set("depth", *bdepth);
    if (control) k2.set("colour", *bcolour);
    else k2.set("ray", *bray);
    launch_all(k2, kPixels);
    be::Kernel& k3 = prog.kernel("t_pass1");
    k3.set("perm", *bf1);
    k3.set("frag", frag);
    k3.set("depth", *bdepth);
    launch_all(k3, n);
    be::Kernel& k4 = prog.kernel("t_pass2");
    k4.set("perm", *bf2);
    k4.set("frag", frag);
    k4.set("depth", *bdepth);
    k4.set("colour", *bcolour);
    launch_all(k4, n);
    if (!control) {
        be::Kernel& k5 = prog.kernel("t_resolve");
        k5.set("perm", *bpb);
        k5.set("ray", *bray);
        k5.set("depth", *bdepth);
        k5.set("colour", *bcolour);
        launch_all(k5, kPixels);
    }
    q.finish();
    Result r;
    r.depth.resize(kPixels);
    r.colour.resize(kPixels);
    q.read(*bdepth, 0, 4ull * kPixels, r.depth.data()).wait();
    q.read(*bcolour, 0, 4ull * kPixels, r.colour.data()).wait();
    for (std::uint32_t px = 0; px < kPixels; ++px) r.mismatches += r.depth[px] != f.ref_depth[px] || r.colour[px] != f.ref_colour[px];
    return r;
}

#endif

}

TEST_CASE("ray order: ray store, raster pass 1, pass 2 and ray resolve in random launch orders equal the 64-bit definition; control: the ray colour stored in step (2) differs") {
#if M62_HAVE_ENGINE
    std::unique_ptr<sa::Engine> eng = make_scene_engine(empty_scene({16, 16, 16}), {1, 1, 1});
    const rd::BlockInputs in = eng->render_block(0);
    rd::RenderSettings st;
    st.width = 200;
    st.height = 100;
    set_raytrace_settings(st);
    const rd::RenderProgram prog = rd::make_render_program(in, st);
    REQUIRE_MESSAGE((prog.text.find("rd_ray_store") != std::string::npos && prog.text.find("rd_ray_resolve") != std::string::npos),
                    "interface missing: rd_ray_store and rd_ray_resolve are not in the generated render program when RenderSettings::raytrace is set (tests/l0/render_rays/m6_4a_iface.hpp (3))");

    std::vector<be::KernelSignature> sigs;
    sigs.push_back({"t_ray_store", {{"perm", turbolbm::ArgType::buffer_const}, {"rays", turbolbm::ArgType::buffer_const}, {"depth", turbolbm::ArgType::buffer}, {"ray", turbolbm::ArgType::buffer}}});
    sigs.push_back({"t_ray_store_old", {{"perm", turbolbm::ArgType::buffer_const}, {"rays", turbolbm::ArgType::buffer_const}, {"depth", turbolbm::ArgType::buffer}, {"colour", turbolbm::ArgType::buffer}}});
    sigs.push_back({"t_pass1", {{"perm", turbolbm::ArgType::buffer_const}, {"frag", turbolbm::ArgType::buffer_const}, {"depth", turbolbm::ArgType::buffer}}});
    sigs.push_back({"t_pass2", {{"perm", turbolbm::ArgType::buffer_const}, {"frag", turbolbm::ArgType::buffer_const}, {"depth", turbolbm::ArgType::buffer_const}, {"colour", turbolbm::ArgType::buffer}}});
    sigs.push_back({"t_resolve", {{"perm", turbolbm::ArgType::buffer_const}, {"ray", turbolbm::ArgType::buffer_const}, {"depth", turbolbm::ArgType::buffer_const}, {"colour", turbolbm::ArgType::buffer}}});
    be::BuildOptions opt;
    opt.deterministic = in.config->deterministic;
    opt.f16s_variant = in.config->f16s == md::F16sVariant::hardware ? "hardware" : "software";
    std::unique_ptr<be::Program> device_prog = in.device->build(prog.text + "\n" + kTestKernels, sigs, opt);

    const Content f = make_content(4007);
    MESSAGE("GFX-20 ray order: " << f.count() << " fragments, " << kPixels << " pixels; ray key above a fragment key " << f.lowered << ", ray key below all fragment keys " << f.ray_wins << ", tie with a smaller ray colour "
                                 << f.tie_smaller << ", tie with a larger ray colour " << f.tie_larger << ", ray alone " << f.ray_alone << ", no content " << f.empty);
    REQUIRE(f.lowered >= 1000);
    REQUIRE(f.tie_smaller >= 500);
    REQUIRE(f.tie_larger >= 500);
    REQUIRE(f.ray_alone >= 1000);
    REQUIRE(f.empty >= 1000);

    auto frag = in.device->allocate(be::BufferDesc{4ull * f.frags.size(), false, false});
    auto rays = in.device->allocate(be::BufferDesc{4ull * f.rays.size(), false, false});
    in.queue->write(*frag, 0, 4ull * f.frags.size(), f.frags.data());
    in.queue->write(*rays, 0, 4ull * f.rays.size(), f.rays.data());
    in.queue->finish();

    std::size_t scheme_bad = 0, control_bad = 0;
    for (std::uint64_t order = 0; order < 5; ++order) {
        const Result a = run_order(*in.device, *in.queue, *device_prog, *frag, *rays, f, 300 + order, false);
        CHECK_MESSAGE(a.mismatches == 0, "order " << order << ": " << a.mismatches << " of " << kPixels << " pixels differ from the minimum of (key << 32) | colour");
        scheme_bad += a.mismatches;
        const Result c = run_order(*in.device, *in.queue, *device_prog, *frag, *rays, f, 300 + order, true);
        control_bad += c.mismatches;
    }
    MESSAGE("GFX-20 ray order: mismatches over 5 orders: kernel order of the chapter " << scheme_bad << ", control (ray colour stored into the colour buffer in step 2) " << control_bad);
    CHECK(scheme_bad == 0);
    CHECK_MESSAGE(control_bad >= 100, "the control (ray colour stored in step (2)) agrees with the 64-bit definition in nearly every pixel (" << control_bad << " differ): the test cannot see the order");
#else
    M62_NEED_ENGINE();
#endif
}
