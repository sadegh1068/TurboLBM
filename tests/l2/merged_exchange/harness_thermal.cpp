#include "../thermal_blocks/thermal_blocks_rig.hpp"
#include "xm_common.hpp"

namespace turbolbm_px2 {
namespace {

struct Part {
    std::string label;
    turbolbm_m44::Cuts cuts;
};

const turbolbm_m44::Geometry& world() {
    static const turbolbm_m44::Geometry g = turbolbm_m44::t1a_geometry();
    return g;
}

class Thermal final : public Harness {
public:
    Thermal() {
        parts_.push_back({"t1a 2x1x1 (y cut 17)", turbolbm_m44::Cuts{std::vector<std::uint32_t>{}, std::vector<std::uint32_t>{17}, std::vector<std::uint32_t>{}}});
        parts_.push_back({"t1a 2x2x1 (x cut 2, y cut 17)", turbolbm_m44::Cuts{std::vector<std::uint32_t>{2}, std::vector<std::uint32_t>{17}, std::vector<std::uint32_t>{}}});
    }
    std::string name() const override { return "thermal"; }
    std::string step_class() const override { return "lean"; }
    std::vector<std::string> parts() const override {
        std::vector<std::string> v;
        for (const Part& p : parts_) v.push_back(p.label);
        return v;
    }
    const md::ModuleRegistry& modules() const override { return turbolbm_m41::modules(); }

    std::unique_ptr<sm::BlockGroup> make(std::size_t part, sm::ExchangePath path, sm::ExchangeFault fault) const override {
        const turbolbm_m44::Geometry& geo = world();
        sm::BlockGroupConfig bc;
        bc.model = turbolbm_m44::config_of(geo.w.s, geo.x);
        bc.partition = turbolbm_m44::partition_of(geo.w, parts_.at(part).cuts);
        bc.fault = fault;
        bc.exchange_path = path;
        be::Device* dev = &be::test_device();
        return std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(&dev, 1), turbolbm_m41::modules(), bc);
    }

    void start(sm::BlockGroup& g, std::size_t) const override {
        const turbolbm_m42::World& w = world().w;
        g.write_field("celltype", turbolbm_m44::celltype_words(g.model(0).registry.celltypes, w));
        g.write_field("rho", turbolbm_m09b::bytes_of(w.rho));
        g.write_field("u", turbolbm_m09b::bytes_of(w.u));
        g.write_field("T", turbolbm_m09b::bytes_of(w.T));
        g.setup();
    }

    std::vector<std::vector<std::string>> extra_records() const override { return {{"T"}}; }
    bool host_write(sm::BlockGroup& g, std::uint32_t seed) const override {
        std::vector<float> T = world().w.T;
        for (std::size_t n = 0; n < T.size(); ++n) T[n] += 0.01f * static_cast<float>((n * 7u + seed) % 13u) / 13.0f;
        g.write_field("T", turbolbm_m09b::bytes_of(T));
        return true;
    }

private:
    std::vector<Part> parts_;
};

}

Harness& thermal() {
    static Thermal h;
    return h;
}

}
