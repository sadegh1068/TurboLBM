#include "../free_surface_blocks/m58_rig.hpp"
#include "xm_common.hpp"

namespace turbolbm_px2 {
namespace {

const turbolbm_m58::Case& world() {
    static const turbolbm_m58::Case c = turbolbm_m58::dynamic_case();
    return c;
}

class FreeSurface final : public Harness {
public:
    FreeSurface() : parts_{turbolbm_m58::part_two(), turbolbm_m58::part_eight()} {}
    std::string name() const override { return "free surface"; }
    std::string step_class() const override { return "writing"; }
    std::vector<std::string> parts() const override {
        std::vector<std::string> v;
        for (const turbolbm_m58::Part& p : parts_) v.push_back(p.name);
        return v;
    }
    const md::ModuleRegistry& modules() const override { return turbolbm_m13b::modules(); }

    std::unique_ptr<sm::BlockGroup> make(std::size_t part, sm::ExchangePath path, sm::ExchangeFault fault) const override {
        const turbolbm_m58::Case& c = world();
        const turbolbm_m58::Part& p = parts_.at(part);
        sm::BlockGroupConfig bc;
        bc.model = turbolbm_m58::config58(c.dims, turbolbm_m58::dynamic_par());
        bc.partition.global = c.dims;
        bc.partition.cuts = {p.cuts.x, p.cuts.y, p.cuts.z};
        bc.partition.periodic = {false, false, false};
        bc.partition.halo = 1;
        bc.partition.devices = 1;
        bc.fault = fault;
        bc.exchange_path = path;
        std::vector<be::Device*> devs{&be::test_device()};
        return std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(devs.data(), devs.size()), turbolbm_m13b::modules(), bc);
    }

    void start(sm::BlockGroup& g, std::size_t) const override { turbolbm_m58::load_group(g, world()); }

private:
    std::vector<turbolbm_m58::Part> parts_;
};

}

Harness& free_surface() {
    static FreeSurface h;
    return h;
}

}
