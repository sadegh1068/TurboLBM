#include <doctest/doctest.h>

#include <atomic>
#include <stdexcept>
#include <vector>

#include "base/parallel.hpp"

TEST_CASE("parallel_for visits every index once") {
    for (const std::size_t n : {0u, 1u, 2u, 7u, 1000u})
        for (const std::size_t most : {0u, 1u, 2u, 64u}) {
            std::vector<std::atomic<int>> seen(n);
            turbolbm::parallel_for(n, [&](std::size_t i) { ++seen[i]; }, most);
            for (const std::atomic<int>& s : seen) CHECK(s == 1);
        }
}

TEST_CASE("parallel_for passes an exception on, after every thread has ended") {
    for (const std::size_t most : {1u, 0u}) {
        std::atomic<int> running{0};
        const auto f = [&](std::size_t i) {
            ++running;
            if (i == 3) {
                --running;
                throw std::runtime_error("index 3");
            }
            --running;
        };
        CHECK_THROWS_WITH_AS(turbolbm::parallel_for(100, f, most), "index 3", std::runtime_error);
        CHECK(running == 0);
    }
}
