#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace turbolbm::sim {

class Driver;
struct Consumer {
    std::string name;
    std::vector<std::string> fields;
    std::uint64_t start = 0, every = 1;
    bool halo = false;
    std::function<void(Driver&, std::uint64_t t)> on_sample;
    bool bring_up = false;
    std::function<void(std::uint64_t t)> on_frame;
};
class ConsumerTable {
public:
    std::size_t add(Consumer);
    void remove(std::size_t id);
    std::span<const std::size_t> due(std::uint64_t t);
    void served(std::size_t id, std::uint64_t t);
    void reset();
    const Consumer& at(std::size_t id) const;
    bool any() const;

private:
    struct Entry {
        Consumer consumer;
        bool live = true;
        bool has_served = false;
        std::uint64_t served_at = 0;
    };
    Entry& entry(std::size_t id);
    std::vector<Entry> entries_;
    std::vector<std::size_t> due_;
};

}
