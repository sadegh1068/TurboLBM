#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "backend/errors.hpp"
#include "backend/probe.hpp"
#include "l1_device.hpp"

using namespace turbolbm::backend;
using turbolbm::ArgType;

namespace {

std::string with_prologue(const std::string& body) { return std::string(portability_prologue()) + "\n" + body; }

bool contains(const std::string& s, const std::string& what) { return s.find(what) != std::string::npos; }

}

TEST_CASE("mirror and map") {
    Device& dev = test_device();
    fresh_cache_dir("mirror_map");
    constexpr std::uint32_t N = 1024;
    const std::string src = with_prologue(
        "KERNEL void dbl(GLOBAL uint* a, uint n) {\n"
        "  size_t i = get_global_id(0);\n"
        "  if (i < n) a[i] = a[i] * 2u;\n"
        "}\n");
    const std::vector<KernelSignature> sigs{{"dbl", {{"a", ArgType::buffer}, {"n", ArgType::u32}}}};
    auto prog = dev.build(src, sigs, BuildOptions{});
    Kernel& k = prog->kernel("dbl");
    auto q = dev.queue();

    auto plain = dev.allocate(BufferDesc{N * 4u, false});
    CHECK(plain->mirror() == nullptr);

    auto buf = dev.allocate(BufferDesc{N * 4u, true});
    REQUIRE(buf->size() == N * 4u);
    CHECK(buf->mirror() != nullptr);

    const TransferStats s0 = dev.transfer_stats();
    auto* w = static_cast<std::uint32_t*>(buf->map(*q, true));
    REQUIRE(w != nullptr);
    for (std::uint32_t i = 0; i < N; ++i) w[i] = i + 1u;
    buf->unmap(*q);

    k.set("a", *buf);
    k.set("n", N);
    Launch l;
    l.dims = 1;
    l.global = {N, 1, 1};
    l.local = {16, 1, 1};
    q->launch(k, l).wait();
    q->finish();

    auto* r = static_cast<const std::uint32_t*>(buf->map(*q, false));
    REQUIRE(r != nullptr);
    bool ok = true;
    for (std::uint32_t i = 0; i < N; ++i) ok = ok && (r[i] == 2u * (i + 1u));
    CHECK(ok);
    buf->unmap(*q);

    const TransferStats s1 = dev.transfer_stats();
    CHECK(s1.maps - s0.maps == 2);
    CHECK(s1.map_bytes - s0.map_bytes == (dev.info().unified_memory ? 0u : 2u * N * 4u));
}

TEST_CASE("named arguments: unknown name") {
    Device& dev = test_device();
    fresh_cache_dir("args_unknown");
    const std::string src = with_prologue("KERNEL void kern(GLOBAL float* dst, float scale) { dst[0] = scale; }\n");
    const std::vector<KernelSignature> sigs{{"kern", {{"dst", ArgType::buffer}, {"scale", ArgType::f32}}}};
    auto prog = dev.build(src, sigs, BuildOptions{});
    Kernel& k = prog->kernel("kern");
    auto buf = dev.allocate(BufferDesc{16});

    CHECK_THROWS_AS(k.set("nope", 1.0f), BindError);
    CHECK_THROWS_AS(k.set("nope", *buf), BindError);
    CHECK_THROWS_AS(k.set("nope", std::uint32_t{1}), turbolbm::Error);
    try {
        k.set("nope", 1.0f);
        FAIL("expected BindError");
    } catch (const BindError& e) {
        CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
        CHECK(contains(e.what(), "nope"));
        CHECK(contains(e.what(), "kern"));
    }
}

TEST_CASE("named arguments: wrong type") {
    Device& dev = test_device();
    fresh_cache_dir("args_type");
    const std::string src = with_prologue(
        "KERNEL void kern(GLOBAL float* dst, float scale, uint count, ulong total, int offset, GLOBAL const float* src) {\n"
        "  dst[0] = scale + (float)count + (float)total + (float)offset + src[0];\n"
        "}\n");
    const std::vector<KernelSignature> sigs{{"kern",
                                             {{"dst", ArgType::buffer},
                                              {"scale", ArgType::f32},
                                              {"count", ArgType::u32},
                                              {"total", ArgType::u64},
                                              {"offset", ArgType::i32},
                                              {"src", ArgType::buffer_const}}}};
    auto prog = dev.build(src, sigs, BuildOptions{});
    Kernel& k = prog->kernel("kern");
    auto buf = dev.allocate(BufferDesc{16});

    CHECK_NOTHROW(k.set("dst", *buf));
    CHECK_NOTHROW(k.set("src", *buf));
    CHECK_NOTHROW(k.set("scale", 1.0f));
    CHECK_NOTHROW(k.set("count", std::uint32_t{1}));
    CHECK_NOTHROW(k.set("total", std::uint64_t{1}));
    CHECK_NOTHROW(k.set("offset", std::int32_t{-1}));

    CHECK_THROWS_AS(k.set("scale", std::uint32_t{1}), BindError);
    CHECK_THROWS_AS(k.set("scale", std::int32_t{1}), BindError);
    CHECK_THROWS_AS(k.set("count", 1.0f), BindError);
    CHECK_THROWS_AS(k.set("count", std::uint64_t{1}), BindError);
    CHECK_THROWS_AS(k.set("total", std::uint32_t{1}), BindError);
    CHECK_THROWS_AS(k.set("offset", std::uint32_t{1}), BindError);
    CHECK_THROWS_AS(k.set("dst", 1.0f), BindError);
    CHECK_THROWS_AS(k.set("src", std::uint32_t{1}), BindError);
    CHECK_THROWS_AS(k.set("scale", *buf), BindError);
    CHECK_THROWS_AS(k.set("count", *buf), BindError);
    try {
        k.set("scale", std::uint32_t{1});
        FAIL("expected BindError");
    } catch (const BindError& e) {
        CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
        CHECK(contains(e.what(), "scale"));
        CHECK(contains(e.what(), "kern"));
    }
}

TEST_CASE("work groups larger than the device allows: the error names the kernel, their size and the device") {
    Device& dev = test_device();
    fresh_cache_dir("work_group_limit");
    const std::string src = with_prologue("KERNEL void fill(GLOBAL uint* dst) { if (get_global_id(0) < 16u) dst[get_global_id(0)] = 7u; }\n");
    const std::vector<KernelSignature> sigs{{"fill", {{"dst", ArgType::buffer}}}};
    auto prog = dev.build(src, sigs, BuildOptions{});
    Kernel& k = prog->kernel("fill");
    auto buf = dev.allocate(BufferDesc{64});
    auto q = dev.queue();
    k.set("dst", *buf);
    Launch l;
    l.dims = 1;
    l.global = {1u << 24, 1, 1};
    l.local = {1u << 24, 1, 1};
    try {
        (void)q->launch(k, l);
        FAIL("expected LaunchError");
    } catch (const LaunchError& e) {
        CHECK(contains(e.what(), "'fill'"));
        CHECK(contains(e.what(), "16777216 work items"));
        CHECK(contains(e.what(), dev.info().name));
    }
    l.global = {16, 1, 1};   /* the queue still works */
    l.local = {16, 1, 1};
    q->launch(k, l).wait();
    std::uint32_t out[16] = {};
    q->read(*buf, 0, sizeof out, out).wait();
    CHECK(std::count(std::begin(out), std::end(out), 7u) == 16);
}

TEST_CASE("named arguments: unbound at launch lists the names") {
    Device& dev = test_device();
    fresh_cache_dir("args_unbound");
    const std::string src = with_prologue(
        "KERNEL void kern(GLOBAL float* dst, float scale, uint count, ulong total, int offset, GLOBAL const float* src) {\n"
        "  dst[0] = scale + (float)count + (float)total + (float)offset + src[0];\n"
        "}\n");
    const std::vector<KernelSignature> sigs{{"kern",
                                             {{"dst", ArgType::buffer},
                                              {"scale", ArgType::f32},
                                              {"count", ArgType::u32},
                                              {"total", ArgType::u64},
                                              {"offset", ArgType::i32},
                                              {"src", ArgType::buffer_const}}}};
    auto prog = dev.build(src, sigs, BuildOptions{});
    Kernel& k = prog->kernel("kern");
    auto buf = dev.allocate(BufferDesc{16});
    auto q = dev.queue();

    std::vector<std::string> all = k.unbound();
    std::sort(all.begin(), all.end());
    CHECK(all == std::vector<std::string>{"count", "dst", "offset", "scale", "src", "total"});

    k.set("dst", *buf);
    k.set("scale", 2.0f);
    std::vector<std::string> rest = k.unbound();
    std::sort(rest.begin(), rest.end());
    CHECK(rest == std::vector<std::string>{"count", "offset", "src", "total"});

    Launch l;
    l.global = {1, 1, 1};
    l.local = {1, 1, 1};
    CHECK_THROWS_AS((void)q->launch(k, l), LaunchError);
    try {
        (void)q->launch(k, l);
        FAIL("expected LaunchError");
    } catch (const LaunchError& e) {
        CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
        for (const char* name : {"count", "offset", "src", "total"}) CHECK(contains(e.what(), name));
    }

    k.set("count", std::uint32_t{1});
    k.set("total", std::uint64_t{1});
    k.set("offset", std::int32_t{1});
    k.set("src", *buf);
    CHECK(k.unbound().empty());
    CHECK_NOTHROW(q->launch(k, l).wait());
}

TEST_CASE("events: dependent launches run in order") {
    Device& dev = test_device();
    fresh_cache_dir("events");
    constexpr std::uint32_t N = 1u << 16;
    const std::string src = with_prologue(
        "KERNEL void fill(GLOBAL uint* a, uint n, uint r) {\n"
        "  size_t i = get_global_id(0);\n"
        "  if (i < n) { uint v = r; for (uint j = 0u; j < 2000u; ++j) v = (v ^ (v >> 15)) * 2246822519u + r; a[i] = v; }\n"
        "}\n"
        "KERNEL void advance(GLOBAL uint* a, uint n) {\n"
        "  size_t i = get_global_id(0);\n"
        "  if (i < n) a[i] = a[i] * 2u + 1u;\n"
        "}\n");
    const std::vector<KernelSignature> sigs{
        {"fill", {{"a", ArgType::buffer}, {"n", ArgType::u32}, {"r", ArgType::u32}}},
        {"advance", {{"a", ArgType::buffer}, {"n", ArgType::u32}}}};
    auto prog = dev.build(src, sigs, BuildOptions{});
    Kernel& fill = prog->kernel("fill");
    Kernel& step = prog->kernel("advance");
    auto buf = dev.allocate(BufferDesc{N * 4ull});
    fill.set("a", *buf);
    fill.set("n", N);
    step.set("a", *buf);
    step.set("n", N);

    auto qa = dev.queue();
    auto qb = dev.queue();
    Launch l;
    l.dims = 1;
    l.global = {N, 1, 1};
    l.local = {16, 1, 1};

    std::vector<std::uint32_t> out(N);
    for (std::uint32_t rep = 1; rep <= 20; ++rep) {
        fill.set("r", rep);
        Event ea = qa->launch(fill, l);
        qa->flush();
        const Event deps[1] = {ea};
        Event eb = qb->launch(step, l, Deps(deps, 1));
        Event er = qb->read(*buf, 0, N * 4ull, out.data(), Deps(&eb, 1));
        er.wait();
        CHECK(eb.done());
        CHECK(ea.elapsed_ms() > 0.0);
        CHECK(eb.elapsed_ms() >= 0.0);
        std::uint32_t v = rep;
        for (std::uint32_t j = 0; j < 2000u; ++j) v = (v ^ (v >> 15)) * 2246822519u + rep;
        const std::uint32_t expect = v * 2u + 1u;
        std::size_t bad = 0;
        for (std::uint32_t i = 0; i < N; ++i) bad += (out[i] != expect);
        REQUIRE_MESSAGE(bad == 0, "repetition " << rep << ": " << bad << " wrong elements");
    }
    qa->finish();
    qb->finish();
}
