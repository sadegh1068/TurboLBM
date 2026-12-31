#include "sim/core/consumers.hpp"

#include <algorithm>
#include <string>

#include "base/error.hpp"

namespace turbolbm::sim {

ConsumerTable::Entry& ConsumerTable::entry(std::size_t id) {
    if (id >= entries_.size() || !entries_[id].live)
        throw Error(ErrorKind::InvalidArgument, "consumer table: unknown consumer id " + std::to_string(id));
    return entries_[id];
}

std::size_t ConsumerTable::add(Consumer c) {
    entries_.push_back(Entry{std::move(c)});
    due_.reserve(entries_.size());
    return entries_.size() - 1;
}

void ConsumerTable::remove(std::size_t id) { entry(id).live = false; }

std::span<const std::size_t> ConsumerTable::due(std::uint64_t t) {
    due_.clear();
    for (std::size_t id = 0; id < entries_.size(); ++id) {
        const Entry& e = entries_[id];
        if (!e.live || t < e.consumer.start) continue;
        const std::uint64_t k = t - e.consumer.start;
        if (e.consumer.every == 0 ? k != 0 : k % e.consumer.every != 0) continue;
        if (e.has_served && e.served_at == t) continue;
        due_.push_back(id);
    }
    return due_;
}

void ConsumerTable::served(std::size_t id, std::uint64_t t) {
    Entry& e = entry(id);
    e.has_served = true;
    e.served_at = t;
}

void ConsumerTable::reset() {
    for (Entry& e : entries_) e.has_served = false;
}

bool ConsumerTable::any() const {
    return std::any_of(entries_.begin(), entries_.end(), [](const Entry& e) { return e.live; });
}

const Consumer& ConsumerTable::at(std::size_t id) const {
    if (id >= entries_.size()) throw Error(ErrorKind::InvalidArgument, "consumer table: unknown consumer id " + std::to_string(id));
    return entries_[id].consumer;
}

}
