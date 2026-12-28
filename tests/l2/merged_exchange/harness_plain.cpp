#include "../blocks/blocks_rig.hpp"
#include "xm_common.hpp"

namespace turbolbm_px2 {
namespace {

using turbolbm_m24::Case;

struct Entry {
    std::string label;
    Case c;
};

Case make_case(const char* lattice, turbolbm::model::WallMode mode, turbolbm_m24::U3 global, std::array<std::vector<std::uint32_t>, 3> cuts, std::array<bool, 3> periodic, std::uint32_t seed, bool force_static) {
    Case c;
    c.lattice = lattice;
    c.mode = mode;
    c.global = global;
    c.cuts = std::move(cuts);
    c.periodic = periodic;
    c.seed = seed;
    c.force_static = force_static;
    return c;
}

std::vector<Entry> entries(bool force_static) {
    using std::vector;
    constexpr auto one = md::WallMode::one_step;
    constexpr auto imp = md::WallMode::implicit;
    const std::array<bool, 3> per{true, true, true}, nonper_x{false, true, true};
    std::vector<Entry> e;
    e.push_back({"d2q9 one_step 2x1x1 periodic", make_case("d2q9", one, {10, 8, 1}, {vector<std::uint32_t>{5}, {}, {}}, per, 31, force_static)});
    e.push_back({"d2q9 one_step 2x2x1 unequal 5|4 x 3|4", make_case("d2q9", one, {9, 7, 1}, {vector<std::uint32_t>{5}, vector<std::uint32_t>{3}, {}}, per, 32, force_static)});
    e.push_back({"d2q9 implicit 2x1x1 periodic", make_case("d2q9", imp, {10, 8, 1}, {vector<std::uint32_t>{5}, {}, {}}, per, 33, force_static)});
    e.push_back({"d2q9 one_step 2x1x1 x non-periodic", make_case("d2q9", one, {10, 6, 1}, {vector<std::uint32_t>{5}, {}, {}}, nonper_x, 34, force_static)});
    e.push_back({"d2q9 one_step 3x1x1 x non-periodic", make_case("d2q9", one, {13, 6, 1}, {vector<std::uint32_t>{5, 9}, {}, {}}, nonper_x, 35, force_static)});
    e.push_back({"d2q9 one_step 3x3x1 periodic", make_case("d2q9", one, {9, 9, 1}, {vector<std::uint32_t>{3, 6}, vector<std::uint32_t>{3, 6}, {}}, per, 36, force_static)});
    e.push_back({"d3q19 one_step 2x1x1 periodic", make_case("d3q19", one, {8, 6, 4}, {vector<std::uint32_t>{4}, {}, {}}, per, 37, force_static)});
    e.push_back({"d3q19 one_step 2x2x1 unequal 4|3 x 3|2", make_case("d3q19", one, {7, 5, 4}, {vector<std::uint32_t>{4}, vector<std::uint32_t>{3}, {}}, per, 38, force_static)});
    e.push_back({"d3q19 one_step 2x2x2 periodic", make_case("d3q19", one, {6, 6, 6}, {vector<std::uint32_t>{3}, vector<std::uint32_t>{3}, vector<std::uint32_t>{3}}, per, 39, force_static)});
    e.push_back({"d3q19 implicit 2x1x1 periodic", make_case("d3q19", imp, {8, 6, 4}, {vector<std::uint32_t>{4}, {}, {}}, per, 40, force_static)});
    return e;
}

void start_case(sm::BlockGroup& g, const Case& c) {
    const turbolbm_m24::Global gl = turbolbm_m24::make_global(c);
    g.write_field("celltype", turbolbm_m24::words_of(g.model(0).registry, gl.wall));
    g.write_field("rho", turbolbm_m09b::bytes_of(gl.rho));
    g.write_field("u", turbolbm_m09b::bytes_of(gl.u));
    if (c.force_static) g.write_field("force_static", turbolbm_m09b::bytes_of(gl.force));
    g.setup();
}

class TwoDev final : public TwoDevices {
public:
    explicit TwoDev(turbolbm_m26::DeviceSet ds) : ds_(std::move(ds)), e_(entries(false)) {}
    std::unique_ptr<sm::BlockGroup> make(const std::string& shape, sm::ExchangePath path, const std::vector<std::uint32_t>& device_of_block, std::uint32_t ndev) const override {
        const Case& c = case_of(shape);
        sm::BlockGroupConfig bc;
        bc.model = turbolbm_m24::model_config(c);
        bc.partition = c.partition(ndev, ndev == 1 ? std::vector<std::uint32_t>{} : device_of_block);
        bc.exchange_path = path;
        std::vector<be::Device*> devs(ds_.ptrs.begin(), ds_.ptrs.begin() + ndev);
        return std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(devs.data(), devs.size()), turbolbm_m13b::modules(), bc);
    }
    void start(sm::BlockGroup& g, const std::string& shape) const override { start_case(g, case_of(shape)); }

private:
    const Case& case_of(const std::string& shape) const {
        REQUIRE((shape == "2x1x1" || shape == "2x2x1"));
        return e_.at(shape == "2x1x1" ? 0 : 1).c;
    }
    turbolbm_m26::DeviceSet ds_;
    std::vector<Entry> e_;
};

class Plain final : public Harness {
public:
    explicit Plain(bool force_static) : static_(force_static), e_(entries(force_static)) {}
    std::string name() const override { return static_ ? "plain+force.static" : "plain"; }
    std::string step_class() const override { return "lean"; }
    std::vector<std::string> parts() const override {
        std::vector<std::string> v;
        for (const Entry& x : e_) v.push_back(x.label);
        return v;
    }
    const md::ModuleRegistry& modules() const override { return turbolbm_m13b::modules(); }

    std::unique_ptr<sm::BlockGroup> make(std::size_t part, sm::ExchangePath path, sm::ExchangeFault fault) const override {
        const Case& c = e_.at(part).c;
        sm::BlockGroupConfig bc;
        bc.model = turbolbm_m24::model_config(c);
        bc.partition = c.partition(1);
        bc.fault = fault;
        bc.exchange_path = path;
        std::vector<be::Device*> devs{&be::test_device()};
        return std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(devs.data(), devs.size()), turbolbm_m13b::modules(), bc);
    }

    void start(sm::BlockGroup& g, std::size_t part) const override { start_case(g, e_.at(part).c); }

    bool change_cells(sm::BlockGroup& g, std::size_t part) const override {
        const Case& c = e_.at(part).c;
        const turbolbm_m24::Global gl = turbolbm_m24::make_global(c);
        std::vector<std::uint8_t> after = gl.wall;
        std::vector<std::uint64_t> to_fluid;
        for (std::size_t n = 0; n < c.cells(); ++n) {
            const std::uint32_t xyz[3] = {static_cast<std::uint32_t>(n % c.global[0]), static_cast<std::uint32_t>((n / c.global[0]) % c.global[1]),
                                          static_cast<std::uint32_t>(n / (static_cast<std::size_t>(c.global[0]) * c.global[1]))};
            bool outer = false;
            for (std::size_t a = 0; a < 3; ++a) outer = outer || (!c.periodic[a] && c.global[a] > 1 && (xyz[a] == 0 || xyz[a] + 1 == c.global[a]));
            if (outer) continue;
            if (gl.wall[n] != 0 && n % 4 == 1) {
                after[n] = 0;
                to_fluid.push_back(n);
            } else if (gl.wall[n] == 0 && n % 9 == 4) {
                after[n] = 1;
            }
        }
        REQUIRE(!to_fluid.empty());
        sm::Activation act;
        act.set = "f";
        act.cells = to_fluid;
        act.values = turbolbm_m24::activation_values(turbolbm::lattice(c.lattice), to_fluid.size());
        std::vector<sm::Activation> acts{act};
        g.change_cells(turbolbm_m24::words_of(g.model(0).registry, after), acts);
        return true;
    }

private:
    bool static_;
    std::vector<Entry> e_;
};

}

Harness& plain() {
    static Plain h(false);
    return h;
}
Harness& plain_static() {
    static Plain h(true);
    return h;
}

std::unique_ptr<TwoDevices> two_devices(std::string& reason) {
    turbolbm_m26::DeviceSet ds = turbolbm_m26::select_devices();
    if (!ds.ok()) {
        reason = ds.reason;
        return nullptr;
    }
    return std::make_unique<TwoDev>(std::move(ds));
}

}
