#include "../particles_blocks/m49_rig.hpp"
#include "xm_common.hpp"

namespace turbolbm_px2 {
namespace {

namespace m49 = turbolbm::test::m49;

struct Part {
    std::string label;
    m49::Cuts cuts;
};

const m49::Case& world() {
    static const m49::Case c = [] {
        m49::Case k;
        k.box = {16, 12, 10};
        k.u_amp = 0.02f;
        k.u_seed = 7;
        k.capacity = 2048;
        return k;
    }();
    return c;
}

class Tracers final : public Harness {
public:
    Tracers() {
        parts_.push_back({"2x1x1 (x cut 8)", m49::Cuts{std::vector<std::uint32_t>{8}, std::vector<std::uint32_t>{}, std::vector<std::uint32_t>{}}});
        parts_.push_back({"2x2x1 (x cut 8, y cut 6)", m49::Cuts{std::vector<std::uint32_t>{8}, std::vector<std::uint32_t>{6}, std::vector<std::uint32_t>{}}});
    }
    std::string name() const override { return "tracers"; }
    std::string step_class() const override { return m49::kStepClass; }
    std::vector<std::string> parts() const override {
        std::vector<std::string> v;
        for (const Part& p : parts_) v.push_back(p.label);
        return v;
    }
    const md::ModuleRegistry& modules() const override { return m49::registry(); }

    std::unique_ptr<sm::BlockGroup> make(std::size_t part, sm::ExchangePath path, sm::ExchangeFault fault) const override {
        const m49::Case& c = world();
        sm::BlockGroupConfig bc;
        bc.model = m49::model_of(c);
        bc.partition.global = c.box;
        bc.partition.cuts = parts_.at(part).cuts;
        bc.partition.periodic = c.periodic;
        bc.partition.halo = 1;
        bc.driver.allow_lagrangian = true;
        bc.fault = fault;
        bc.exchange_path = path;
        std::vector<be::Device*> devs{&be::test_device()};
        return std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(devs.data(), devs.size()), m49::registry(), bc);
    }

    void start(sm::BlockGroup& g, std::size_t) const override {
        m49::write_state(g, world());
        g.setup();
    }

private:
    std::vector<Part> parts_;
};

}

Harness& tracers() {
    static Tracers h;
    return h;
}

}
