#include <algorithm>
#include <cstdint>
#include <new>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "backend/backend.hpp"
#include "backend/probe.hpp"
#include "l1_device.hpp"
#include "storage_rig.hpp"

using namespace turbolbm::backend;
using turbolbm::ArgType;

namespace {

/* Runs act once per allocation it makes, with that allocation failing, until nothing fails. After each failure the queue is finished: a command that was left behind has then done its work, which untouched() sees. */
template <class Act, class Untouched>
void fail_each(Queue& q, Act&& act, Untouched&& untouched) {
    std::size_t failed = 0;
    for (std::uint64_t at = 1;; ++at) {
        CAPTURE(at);
        REQUIRE(at < 100u);
        bool threw = false;
        adaptive_rig::g_allocations = 0;
        adaptive_rig::g_fail_at = at;
        try {
            act().wait();
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        adaptive_rig::g_fail_at = 0;
        if (!threw) break;
        ++failed;
        q.finish();
        const bool still = untouched();
        CHECK(still);
        if (!still) return;
    }
    CHECK(failed > 0u);
}

}

TEST_CASE("a command that fails for lack of memory is not left running: neither the memory of the caller nor a buffer changes after the error") {
    Device& dev = test_device();
    const auto q = dev.queue();
    constexpr std::size_t n = 1u << 20;
    using Words = std::vector<std::uint32_t>;
    const Words seven(n, 7u), nine(n, 9u);
    const auto a = dev.allocate(BufferDesc{4u * n, false}), b = dev.allocate(BufferDesc{4u * n, false});
    q->write(*a, 0, 4u * n, seven.data()).wait();
    q->write(*b, 0, 4u * n, nine.data()).wait();
    const auto holds = [&](Buffer& of, const Words& what) {
        Words w(n);
        q->read(of, 0, 4u * n, w.data()).wait();
        return w == what;
    };

    SUBCASE("read") {
        Words to(n, 0u);
        fail_each(*q, [&] { return q->read(*a, 0, 4u * n, to.data()); }, [&] { return std::all_of(to.begin(), to.end(), [](std::uint32_t v) { return v == 0u; }); });
        CHECK(to == seven);
    }
    SUBCASE("write") {
        fail_each(*q, [&] { return q->write(*b, 0, 4u * n, seven.data()); }, [&] { return holds(*b, nine); });
        CHECK(holds(*b, seven));
    }
    SUBCASE("write that does not wait") {
        fail_each(*q, [&] { return q->write_async(*b, 0, 4u * n, seven.data()); }, [&] { return holds(*b, nine); });
        CHECK(holds(*b, seven));
    }
    SUBCASE("copy") {
        fail_each(*q, [&] { return q->copy(*a, 0, *b, 0, 4u * n); }, [&] { return holds(*b, nine); });
        CHECK(holds(*b, seven));
    }
    SUBCASE("kernel") {
        const std::string src = std::string(portability_prologue()) + "\nKERNEL void fill7(GLOBAL uint* a) { a[get_global_id(0)] = 7u; }\n";
        const std::vector<KernelSignature> sigs{{"fill7", {{"a", ArgType::buffer}}}};
        const auto prog = dev.build(src, sigs, BuildOptions{});
        Kernel& k = prog->kernel("fill7");
        k.set("a", *b);
        Launch l;
        l.global = {n, 1, 1};
        l.local = {64, 1, 1};
        fail_each(*q, [&] { return q->launch(k, l); }, [&] { return holds(*b, nine); });
        CHECK(holds(*b, seven));
    }
}
