#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "backend/backend.hpp"
#include "domain/partition.hpp"
#include "l1_device.hpp"
#include "model/gen_exchange/exchange_plan.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"
#include "sim/core/blocks.hpp"
#include "sim/core/blocks_test.hpp"
#include "sim/core/driver.hpp"
#include "sim/core/schedule.hpp"
#include "sim/scheduler/graph.hpp"

namespace turbolbm_px2 {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;

class Harness {
public:
    virtual ~Harness() = default;
    virtual std::string name() const = 0;
    virtual std::string step_class() const = 0;
    virtual std::vector<std::string> parts() const = 0;
    virtual std::unique_ptr<sm::BlockGroup> make(std::size_t part, sm::ExchangePath path, sm::ExchangeFault fault) const = 0;
    virtual void start(sm::BlockGroup&, std::size_t part) const = 0;
    virtual const md::ModuleRegistry& modules() const = 0;
    virtual std::vector<std::vector<std::string>> extra_records() const { return {}; }
    virtual bool host_write(sm::BlockGroup&, std::uint32_t) const { return false; }
    virtual bool change_cells(sm::BlockGroup&, std::size_t) const { return false; }
};

inline std::vector<sm::ExchangePath> merged_paths() { return {sm::ExchangePath::merged, sm::ExchangePath::merged_host_staged}; }
inline const char* path_name(sm::ExchangePath p) { return p == sm::ExchangePath::merged ? "merged" : (p == sm::ExchangePath::merged_host_staged ? "merged_host_staged" : "per_message"); }

Harness& plain();
Harness& plain_static();
Harness& thermal();
Harness& free_surface();
Harness& tracers();

class TwoDevices {
public:
    virtual ~TwoDevices() = default;
    virtual std::unique_ptr<sm::BlockGroup> make(const std::string& shape, sm::ExchangePath path, const std::vector<std::uint32_t>& device_of_block, std::uint32_t ndev) const = 0;
    virtual void start(sm::BlockGroup&, const std::string& shape) const = 0;
};
std::unique_ptr<TwoDevices> two_devices(std::string& reason);

inline std::vector<Harness*> all_harnesses() { return {&plain(), &thermal(), &free_surface(), &tracers()}; }

inline std::size_t find_part(const Harness& h, const std::string& label_part) {
    const std::vector<std::string> p = h.parts();
    for (std::size_t i = 0; i < p.size(); ++i)
        if (p[i].find(label_part) != std::string::npos) return i;
    FAIL("no partition '" << label_part << "' in the harness " << h.name());
    return 0;
}

struct Record {
    std::string label;
    std::vector<std::string> names;
    bool finalisation = false;
};

inline std::vector<std::string> distinct_names(const std::vector<sm::ExchangePart>& parts) {
    std::vector<std::string> names;
    for (const sm::ExchangePart& p : parts)
        if (std::find(names.begin(), names.end(), p.field) == names.end()) names.push_back(p.field);
    return names;
}

inline std::vector<std::string> set_names(sm::BlockGroup& g) {
    std::vector<std::string> v;
    for (const md::FieldSpec& f : g.model(0).registry.fields.fields())
        if (f.kind == md::FieldKind::ddf) v.push_back(f.name);
    return v;
}

inline std::vector<Record> records_of(const Harness& h, sm::BlockGroup& g) {
    const sm::Schedule s = sm::make_schedule(sm::program_graph(h.modules(), g.model(0).config));
    std::vector<Record> out;
    const auto add = [&](const std::string& label, std::vector<std::string> names, bool fin) {
        for (const Record& r : out)
            if (r.names == names && r.finalisation == fin) return;
        out.push_back(Record{label, std::move(names), fin});
    };
    const auto add_passes = [&](const std::string& where, const std::vector<sm::ScheduledPass>& passes, bool fin) {
        for (const sm::ScheduledPass& p : passes)
            if (p.role == sm::PassRole::exchange && p.name != sm::kParticleExchange) add(where + "/" + p.name, distinct_names(p.exchange), fin);
    };
    add_passes("setup", s.setup, true);
    for (const sm::StepClass& c : s.steps) add_passes(c.name, c.passes, false);
    add("change_cells", set_names(g), false);
    for (const std::vector<std::string>& e : h.extra_records()) add("ad-hoc", e, false);
    return out;
}

inline std::vector<std::pair<std::string, std::uint32_t>> parity_all(sm::BlockGroup& g, std::uint32_t p) {
    std::vector<std::pair<std::string, std::uint32_t>> v;
    for (const std::string& s : set_names(g)) v.emplace_back(s, p);
    return v;
}

inline std::vector<std::set<std::uint32_t>> receivers_of(sm::BlockGroup& g, const std::vector<std::string>& names) {
    std::vector<std::set<std::uint32_t>> r(g.size());
    for (std::uint32_t b = 0; b < g.size(); ++b)
        for (const turbolbm::domain::Offset& o : g.partition().offsets(b))
            if (const auto n = g.partition().neighbour(b, o))
                if (md::message_layout(g.model(b).registry, g.model(b).config, names, o).bytes > 0) r[b].insert(*n);
    return r;
}

inline std::set<std::pair<std::uint32_t, int>> as_set(const std::vector<std::pair<std::uint32_t, int>>& v) {
    std::set<std::pair<std::uint32_t, int>> s(v.begin(), v.end());
    CHECK_MESSAGE(s.size() == v.size(), "a dependency is listed twice");
    return s;
}

inline std::vector<std::string> step_record_names(const Harness& h, sm::BlockGroup& g) {
    std::vector<std::string> names;
    for (const Record& r : records_of(h, g))
        if (r.label.rfind(h.step_class() + "/", 0) == 0) {
            REQUIRE(names.empty());
            names = r.names;
        }
    REQUIRE(!names.empty());
    return names;
}

inline std::string diff_states(const std::vector<sm::RawState>& a, const std::vector<sm::RawState>& b) {
    std::ostringstream o;
    if (a.size() != b.size()) {
        o << "block counts " << a.size() << " and " << b.size();
        return o.str();
    }
    for (std::size_t k = 0; k < a.size(); ++k) {
        const sm::RawState &x = a[k], &y = b[k];
        if (x.step != y.step) {
            o << "block " << k << ": step " << x.step << " and " << y.step;
            return o.str();
        }
        if (x.parity != y.parity) {
            o << "block " << k << ": parities differ";
            return o.str();
        }
        if (x.valid != y.valid) {
            o << "block " << k << ": valid times differ";
            return o.str();
        }
        if (x.prepared != y.prepared) {
            o << "block " << k << ": prepared lists differ";
            return o.str();
        }
        if (x.fields.size() != y.fields.size()) {
            o << "block " << k << ": field counts differ";
            return o.str();
        }
        for (std::size_t i = 0; i < x.fields.size(); ++i) {
            const auto &fa = x.fields[i], &fb = y.fields[i];
            if (fa.first != fb.first || fa.second.size() != fb.second.size()) {
                o << "block " << k << ": field " << i << " is " << fa.first << " / " << fb.first << " with sizes " << fa.second.size() << " / " << fb.second.size();
                return o.str();
            }
            if (fa.second != fb.second) {
                std::size_t n = 0, first = fa.second.size();
                for (std::size_t j = 0; j < fa.second.size(); ++j)
                    if (fa.second[j] != fb.second[j]) {
                        if (n == 0) first = j;
                        ++n;
                    }
                o << "block " << k << ": field '" << fa.first << "' differs in " << n << " bytes, the first at byte " << first;
                return o.str();
            }
        }
    }
    return "";
}

inline void scramble_populations(sm::BlockGroup& g, std::vector<sm::RawState>& st, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-0.2f, 0.2f);
    for (std::size_t b = 0; b < st.size(); ++b) {
        const md::ModelRegistry& reg = g.model(b).registry;
        for (auto& f : st[b].fields) {
            const md::FieldSpec* spec = reg.fields.find(f.first);
            if (spec == nullptr || spec->kind != md::FieldKind::ddf || spec->elem != md::Elem::f32) continue;
            for (std::size_t i = 0; i + 4 <= f.second.size(); i += 4) {
                const float v = u(rng);
                std::memcpy(&f.second[i], &v, 4);
            }
        }
    }
}

using Messages = std::map<std::pair<std::uint32_t, std::uint32_t>, std::vector<std::byte>>;

inline std::string diff_messages(const Messages& a, const Messages& b) {
    std::ostringstream o;
    if (a.size() != b.size()) {
        o << a.size() << " messages against " << b.size();
        return o.str();
    }
    for (auto ia = a.begin(), ib = b.begin(); ia != a.end(); ++ia, ++ib) {
        if (ia->first != ib->first) {
            o << "message (block " << ia->first.first << ", code " << ia->first.second << ") against (block " << ib->first.first << ", code " << ib->first.second << ")";
            return o.str();
        }
        if (ia->second.size() != ib->second.size()) {
            o << "message (block " << ia->first.first << ", code " << ia->first.second << ") has " << ia->second.size() << " bytes against " << ib->second.size();
            return o.str();
        }
        if (ia->second != ib->second) {
            std::size_t first = 0;
            while (ia->second[first] == ib->second[first]) ++first;
            o << "message (block " << ia->first.first << ", code " << ia->first.second << ") differs, the first byte at " << first << " of " << ia->second.size();
            return o.str();
        }
    }
    return "";
}

}
