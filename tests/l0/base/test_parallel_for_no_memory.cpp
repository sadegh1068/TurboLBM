#include <doctest/doctest.h>

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <thread>
#include <vector>

#include "base/parallel.hpp"

namespace {
thread_local std::size_t g_fail_at = 0;   // the allocation of this thread that fails once, counted from 1; 0: none
}

// The operator new of this program: it fails where g_fail_at says. std::thread takes the state of a new thread from it.
void* operator new(std::size_t n) {
    if (g_fail_at != 0 && --g_fail_at == 0) throw std::bad_alloc();
    if (void* p = std::malloc(n != 0 ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

TEST_CASE("parallel_for throws when a thread cannot start for lack of memory, with the threads that run joined") {
    if (std::thread::hardware_concurrency() < 3) return;   // one thread has to run already when the start of the next one fails
    std::size_t thrown = 0;
    for (std::size_t at = 1; at <= 8; ++at) {   // the list of threads, then the state of each of the three
        std::vector<std::atomic<int>> seen(1000);
        bool failed = false;
        g_fail_at = at;
        try {
            turbolbm::parallel_for(seen.size(), [&](std::size_t i) { ++seen[i]; }, 4);
        } catch (const std::bad_alloc&) {
            failed = true;
        }
        g_fail_at = 0;
        if (failed) {
            ++thrown;
            continue;
        }
        for (const std::atomic<int>& s : seen) CHECK(s.load() == 1);
    }
    CHECK(thrown >= 3u);
}
