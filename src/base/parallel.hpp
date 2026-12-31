#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

namespace turbolbm {

/* Calls f(i) for i < n on at most `most` threads of the host (0: all). The first exception is thrown again after every thread has ended. */
template <class F>
void parallel_for(std::size_t n, F&& f, std::size_t most = 0) {
    std::size_t threads = std::min<std::size_t>(std::max(1u, std::thread::hardware_concurrency()), n);
    if (most != 0) threads = std::min(threads, most);
    if (threads <= 1) {
        for (std::size_t i = 0; i < n; ++i) f(i);
        return;
    }
    std::atomic<std::size_t> next{0};
    std::exception_ptr first;
    std::mutex lock;
    const auto work = [&] {
        try {
            for (std::size_t i; (i = next.fetch_add(1)) < n;) f(i);
        } catch (...) {
            const std::lock_guard<std::mutex> hold(lock);
            if (!first) first = std::current_exception();
            next = n;
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(threads - 1);
    try {
        while (pool.size() + 1 < threads) pool.emplace_back(work);
    } catch (const std::system_error&) {   /* no more threads: those that run do the work */
    } catch (...) {                        /* no memory for a thread: end those that run before the exception leaves */
        next = n;
        for (std::thread& t : pool) t.join();
        throw;
    }
    work();
    for (std::thread& t : pool) t.join();
    if (first) std::rethrow_exception(first);
}

}
