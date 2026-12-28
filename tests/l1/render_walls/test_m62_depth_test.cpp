#include "m6_2_rig.hpp"

namespace {

using namespace turbolbm_m62;

#if M62_HAVE_ENGINE

constexpr std::uint32_t kPixels = 20000, kChunk = 64;
constexpr std::uint32_t kEmpty = 0xFFFFFFFFu;

const char* kTestKernels = R"(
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
__kernel void t_pass2_store(__global const uint* perm, __global const uint* frag, __global const uint* depth, __global uint* colour)
{
    const uint k = perm[get_global_id(0)];
    const uint px = frag[3u * k];
    if (depth[px] == frag[3u * k + 1u]) colour[px] = frag[3u * k + 2u];
}
)";

struct Fragments {
    std::vector<std::uint32_t> data;
    std::vector<std::uint32_t> ref_depth, ref_colour;
    std::size_t tie_pixels = 0;
    std::size_t count() const { return data.size() / 3; }
};

Fragments make_fragments(std::uint64_t seed) {
    Rng rng(seed);
    Fragments f;
    f.ref_depth.assign(kPixels, kEmpty);
    f.ref_colour.assign(kPixels, kEmpty);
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
            std::array<std::uint32_t, 2> fr;
            if (!mine.empty() && rng.below(100) < 15) fr = mine[rng.below(static_cast<std::uint32_t>(mine.size()))];
            else fr = {pool[rng.below(pool_size)], static_cast<std::uint32_t>(rng.next() & 0x00FFFFFFu)};
            mine.push_back(fr);
            f.data.insert(f.data.end(), {px, fr[0], fr[1]});
        }
        if (mine.empty()) continue;
        std::uint64_t w = ~0ull;
        for (const auto& fr : mine) w = std::min(w, (static_cast<std::uint64_t>(fr[0]) << 32) | fr[1]);
        f.ref_depth[px] = static_cast<std::uint32_t>(w >> 32);
        f.ref_colour[px] = static_cast<std::uint32_t>(w & 0xFFFFFFFFu);
        std::set<std::uint32_t> colours;
        for (const auto& fr : mine)
            if (fr[0] == f.ref_depth[px]) colours.insert(fr[1]);
        f.tie_pixels += colours.size() >= 2;
    }
    return f;
}

struct Result {
    std::size_t mismatches = 0;
    std::vector<std::uint32_t> depth, colour;
};

Result run_order(be::Device& dev, be::Queue& q, be::Program& prog, be::Buffer& frag, const Fragments& f, std::uint64_t seed, const char* pass2) {
    Rng rng(seed);
    const std::uint32_t n = static_cast<std::uint32_t>(f.count());
    std::vector<std::uint32_t> perm1(n), perm2(n);
    for (std::uint32_t i = 0; i < n; ++i) perm1[i] = perm2[i] = i;
    rng.shuffle(perm1);
    rng.shuffle(perm2);
    auto bperm1 = dev.allocate(be::BufferDesc{4ull * n, false, false}), bperm2 = dev.allocate(be::BufferDesc{4ull * n, false, false});
    auto bdepth = dev.allocate(be::BufferDesc{4ull * kPixels, false, false}), bcolour = dev.allocate(be::BufferDesc{4ull * kPixels, false, false});
    const std::vector<std::uint32_t> ones(kPixels, kEmpty);
    q.write(*bperm1, 0, 4ull * n, perm1.data());
    q.write(*bperm2, 0, 4ull * n, perm2.data());
    q.write(*bdepth, 0, 4ull * kPixels, ones.data());
    q.write(*bcolour, 0, 4ull * kPixels, ones.data());
    q.finish();
    be::Kernel& k1 = prog.kernel("t_pass1");
    k1.set("perm", *bperm1);
    k1.set("frag", frag);
    k1.set("depth", *bdepth);
    be::Kernel& k2 = prog.kernel(pass2);
    k2.set("perm", *bperm2);
    k2.set("frag", frag);
    k2.set("depth", *bdepth);
    k2.set("colour", *bcolour);
    for (be::Kernel* k : {&k1, &k2})
        for (std::uint32_t start = 0; start < n; start += kChunk) {
            be::Launch l;
            l.dims = 1;
            l.global = {std::min(kChunk, n - start), 1, 1};
            l.local = {1, 1, 1};
            l.offset = {start, 0, 0};
            (void)q.launch(*k, l);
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

TEST_CASE("depth test of one block: two-pass 32-bit atomic minimum in random orders equals the 64-bit definition") {
#if M62_HAVE_ENGINE
    std::unique_ptr<sa::Engine> eng = make_scene_engine(empty_scene({16, 16, 16}), {1, 1, 1});
    const rd::BlockInputs in = eng->render_block(0);
    rd::RenderSettings st;
    st.width = 200;
    st.height = 100;
    const rd::RenderProgram prog = rd::make_render_program(in, st);
    REQUIRE_MESSAGE((prog.text.find("rd_depth_pass1") != std::string::npos && prog.text.find("rd_depth_pass2") != std::string::npos),
                    "interface missing: rd_depth_pass1 and rd_depth_pass2 are not in the generated render program (tests/l0/render_walls/m6_2_iface.hpp (5))");

    std::vector<be::KernelSignature> sigs;
    sigs.push_back({"t_pass1", {{"perm", turbolbm::ArgType::buffer_const}, {"frag", turbolbm::ArgType::buffer_const}, {"depth", turbolbm::ArgType::buffer}}});
    for (const char* name : {"t_pass2", "t_pass2_store"})
        sigs.push_back({name, {{"perm", turbolbm::ArgType::buffer_const}, {"frag", turbolbm::ArgType::buffer_const}, {"depth", turbolbm::ArgType::buffer_const}, {"colour", turbolbm::ArgType::buffer}}});
    be::BuildOptions opt;
    opt.deterministic = in.config->deterministic;
    opt.f16s_variant = in.config->f16s == md::F16sVariant::hardware ? "hardware" : "software";
    std::unique_ptr<be::Program> device_prog = in.device->build(prog.text + "\n" + kTestKernels, sigs, opt);

    const Fragments f = make_fragments(2007);
    MESSAGE("GFX-20: " << f.count() << " fragments on " << kPixels << " pixels, " << f.tie_pixels << " pixels whose minimum key is shared by fragments of different colours");
    REQUIRE(f.count() >= kPixels * 3 / 2);
    REQUIRE(f.tie_pixels >= 1000);

    auto frag = in.device->allocate(be::BufferDesc{4ull * f.data.size(), false, false});
    in.queue->write(*frag, 0, 4ull * f.data.size(), f.data.data());
    in.queue->finish();

    std::size_t scheme_bad = 0, control_bad = 0;
    for (std::uint64_t order = 0; order < 5; ++order) {
        const Result a = run_order(*in.device, *in.queue, *device_prog, *frag, f, 100 + order, "t_pass2");
        CHECK_MESSAGE(a.mismatches == 0, "order " << order << ": " << a.mismatches << " of " << kPixels << " pixels differ from the minimum of (key << 32) | colour");
        scheme_bad += a.mismatches;
        const Result c = run_order(*in.device, *in.queue, *device_prog, *frag, f, 100 + order, "t_pass2_store");
        control_bad += c.mismatches;
        std::size_t depth_bad = 0;
        for (std::uint32_t px = 0; px < kPixels; ++px) depth_bad += c.depth[px] != f.ref_depth[px];
        CHECK(depth_bad == 0);
    }
    MESSAGE("GFX-20: mismatches over 5 orders: two-pass scheme " << scheme_bad << ", control (pass 2 as a plain store) " << control_bad);
    CHECK(scheme_bad == 0);
    CHECK_MESSAGE(control_bad >= 100, "the control (pass 2 as a plain store) agrees with the 64-bit definition in nearly every pixel: the test cannot see an order dependence");
#else
    M62_NEED_ENGINE();
#endif
}
