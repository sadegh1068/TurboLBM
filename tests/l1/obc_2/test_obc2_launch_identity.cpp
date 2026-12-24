#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "obc_2_rig.hpp"

using namespace turbolbm_obc2;

namespace {

constexpr int kSteps = 1000;

std::uint64_t fnv1a(const void* data, std::size_t bytes) {
    std::uint64_t h = 14695981039346656037ull;
    const auto* p = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

struct Case {
    const char* name;
    Box box;
    std::optional<double> wale;
};

std::vector<Case> cases() {
    std::vector<Case> v;
    {
        Box b;
        b.shape = {37, 21, 13};
        b.faces = {{"x-", open_face(0.4, 37.0, 0.0, 1.001)}, {"x+", open_face(0.25, 37.0, 0.05, 1.0)}};
        b.rho = "1 + 0.002*sin(2*pi*y/21)*cos(2*pi*z/13)";
        b.u = "0.04 + 0.01*cos(2*pi*y/21), 0.01*sin(2*pi*x/37)*cos(2*pi*z/13), 0.005*sin(2*pi*y/21)";
        v.push_back({"x_open_in_out", b, std::nullopt});
    }
    {
        Box b;
        b.shape = {41, 19, 11};
        b.faces = {{"x-", cond("EquilibriumBoundary", {0.04, 0.0, 0.0}, 1.0)}, {"x+", open_face(0.25, 41.0)}, {"y-", cond("Wall")}, {"y+", cond("Wall")}};
        b.u = "0.04, 0.005*sin(2*pi*x/41), 0.005*cos(2*pi*y/19)";
        v.push_back({"x_outflow_walls", b, std::nullopt});
    }
    {
        Box b;
        b.shape = {13, 29, 19};
        b.smagorinsky = 0.1;
        b.faces = open_faces({"y-", "y+", "z-", "z+"}, open_face(0.3, 29.0));
        b.u = "0.005*sin(2*pi*z/19), 0.03 + 0.01*cos(2*pi*x/13), 0.02 + 0.005*sin(2*pi*x/13)";
        v.push_back({"yz_open_edges_les", b, std::nullopt});
    }
    {
        Box b;
        b.shape = {23, 17, 31};
        b.faces = {{"z-", cond("EquilibriumBoundary", {0.0, 0.0, 0.03}, 1.0)}, {"z+", open_face(0.25, 31.0)}};
        b.u = "0.005*sin(2*pi*y/17), 0.005*cos(2*pi*x/23), 0.03";
        v.push_back({"z_outflow", b, std::nullopt});
    }
    {
        Box b;
        b.shape = {19, 17, 15};
        b.faces = six_faces(open_face(0.4, 19.0));
        b.rho = kWavesRho;
        b.u = "0.03 + 0.01*cos(2*pi*y/8), 0.01*sin(2*pi*x/8), 0.02";
        v.push_back({"six_open_wale", b, 0.5});
    }
    return v;
}

ol::Simulation make_on(const Case& c, const char* device) {
    ol::Options o = options_of(c.box);
    o.devices = device;
    ol::Simulation sim(o);
    if (c.wale) sim.add_subgrid("wale", *c.wale);
    if (c.box.smagorinsky > 0.0) sim.add_subgrid("smagorinsky", c.box.smagorinsky);
    for (const auto& f : c.box.faces) sim.boundary(f.first, f.second);
    if (!c.box.rho.empty()) sim.init("rho", c.box.rho, c.box.constants);
    if (!c.box.u.empty()) sim.init("u", c.box.u, c.box.constants);
    return sim;
}

using Digests = std::vector<std::pair<std::string, std::uint64_t>>;

Digests digests_of(ol::Simulation& sim, bool wale) {
    sim.finalize();
    auto& impl = ol::SimulationTestAccess::impl(sim);
    const std::vector<turbolbm::sim::RawState> states = impl.engine->raw_states();
    REQUIRE(states.size() == 1u);
    Digests d;
    for (const auto& f : states[0].fields) d.emplace_back(f.first, fnv1a(f.second.data(), f.second.size()));
    const bool stored = std::any_of(d.begin(), d.end(), [](const auto& e) { return e.first == "wale_nu_t"; });
    if (wale && !stored) {
        const std::vector<std::byte> nu = sim.field_host("wale_nu_t").bytes;
        d.emplace_back("wale_nu_t", fnv1a(nu.data(), nu.size()));
    }
    return d;
}

struct Ref {
    const char* device;
    const char* box;
    const char* field;
    std::uint64_t digest;
};
const std::vector<Ref> kRefs = {
    {"Intel(R) Core(TM) i7-14700K", "x_open_in_out", "celltype", 0x2bbbc6fb0ed9e98full},
    {"Intel(R) Core(TM) i7-14700K", "x_open_in_out", "f", 0x6545c6feefcf25feull},
    {"Intel(R) Core(TM) i7-14700K", "x_open_in_out", "rho", 0xec4fbccbbb90fd8aull},
    {"Intel(R) Core(TM) i7-14700K", "x_open_in_out", "u", 0x54aa235522e80578ull},
    {"Intel(R) Core(TM) i7-14700K", "x_outflow_walls", "celltype", 0x6b15ceb5d7a92df6ull},
    {"Intel(R) Core(TM) i7-14700K", "x_outflow_walls", "f", 0xfc8d1db20af2295bull},
    {"Intel(R) Core(TM) i7-14700K", "x_outflow_walls", "rho", 0x16b4aeb88c443974ull},
    {"Intel(R) Core(TM) i7-14700K", "x_outflow_walls", "u", 0x5eb797694c481011ull},
    {"Intel(R) Core(TM) i7-14700K", "yz_open_edges_les", "celltype", 0xd39032889d1eac17ull},
    {"Intel(R) Core(TM) i7-14700K", "yz_open_edges_les", "f", 0xac562e794b81d53full},
    {"Intel(R) Core(TM) i7-14700K", "yz_open_edges_les", "rho", 0x37f419f7819edf71ull},
    {"Intel(R) Core(TM) i7-14700K", "yz_open_edges_les", "u", 0x577e2a81d7d84e2full},
    {"Intel(R) Core(TM) i7-14700K", "z_outflow", "celltype", 0xe1c44f5db75d173cull},
    {"Intel(R) Core(TM) i7-14700K", "z_outflow", "f", 0x0b0b8c725184c381ull},
    {"Intel(R) Core(TM) i7-14700K", "z_outflow", "rho", 0x91c6ec314f2e0ba5ull},
    {"Intel(R) Core(TM) i7-14700K", "z_outflow", "u", 0xf7f14fa82b010115ull},
    {"Intel(R) Core(TM) i7-14700K", "six_open_wale", "celltype", 0x294bd63dc4df93efull},
    {"Intel(R) Core(TM) i7-14700K", "six_open_wale", "f", 0x76359e08f14c09b9ull},
    {"Intel(R) Core(TM) i7-14700K", "six_open_wale", "rho", 0x546f8746745ae493ull},
    {"Intel(R) Core(TM) i7-14700K", "six_open_wale", "u", 0x1a93f6b84d7fd464ull},
    {"Intel(R) Core(TM) i7-14700K", "six_open_wale", "wale_nu_t", 0x554d250fb9bc1252ull},
    {"NVIDIA GeForce RTX 5050", "x_open_in_out", "celltype", 0x2bbbc6fb0ed9e98full},
    {"NVIDIA GeForce RTX 5050", "x_open_in_out", "f", 0x6545c6feefcf25feull},
    {"NVIDIA GeForce RTX 5050", "x_open_in_out", "rho", 0xec4fbccbbb90fd8aull},
    {"NVIDIA GeForce RTX 5050", "x_open_in_out", "u", 0x54aa235522e80578ull},
    {"NVIDIA GeForce RTX 5050", "x_outflow_walls", "celltype", 0x6b15ceb5d7a92df6ull},
    {"NVIDIA GeForce RTX 5050", "x_outflow_walls", "f", 0xfc8d1db20af2295bull},
    {"NVIDIA GeForce RTX 5050", "x_outflow_walls", "rho", 0x16b4aeb88c443974ull},
    {"NVIDIA GeForce RTX 5050", "x_outflow_walls", "u", 0x5eb797694c481011ull},
    {"NVIDIA GeForce RTX 5050", "yz_open_edges_les", "celltype", 0xd39032889d1eac17ull},
    {"NVIDIA GeForce RTX 5050", "yz_open_edges_les", "f", 0xac562e794b81d53full},
    {"NVIDIA GeForce RTX 5050", "yz_open_edges_les", "rho", 0x37f419f7819edf71ull},
    {"NVIDIA GeForce RTX 5050", "yz_open_edges_les", "u", 0x577e2a81d7d84e2full},
    {"NVIDIA GeForce RTX 5050", "z_outflow", "celltype", 0xe1c44f5db75d173cull},
    {"NVIDIA GeForce RTX 5050", "z_outflow", "f", 0x0b0b8c725184c381ull},
    {"NVIDIA GeForce RTX 5050", "z_outflow", "rho", 0x91c6ec314f2e0ba5ull},
    {"NVIDIA GeForce RTX 5050", "z_outflow", "u", 0xf7f14fa82b010115ull},
    {"NVIDIA GeForce RTX 5050", "six_open_wale", "celltype", 0x294bd63dc4df93efull},
    {"NVIDIA GeForce RTX 5050", "six_open_wale", "f", 0x76359e08f14c09b9ull},
    {"NVIDIA GeForce RTX 5050", "six_open_wale", "rho", 0x546f8746745ae493ull},
    {"NVIDIA GeForce RTX 5050", "six_open_wale", "u", 0x1a93f6b84d7fd464ull},
    {"NVIDIA GeForce RTX 5050", "six_open_wale", "wale_nu_t", 0x554d250fb9bc1252ull},
};

std::string device_name(const char* kind) {
    const bool want_cpu = std::string(kind) == "cpu";
    for (const turbolbm::backend::DeviceInfo& d : turbolbm::backend::enumerate())
        if (d.is_cpu == want_cpu) return d.name;
    return {};
}

void print_refs(const std::string& device, const char* box, const Digests& d) {
    for (const auto& [field, h] : d) std::printf("    {\"%s\", \"%s\", \"%s\", 0x%016" PRIx64 "ull},\n", device.c_str(), box, field.c_str(), h);
}

}

TEST_CASE("open passes: every field bit-identical to the build before the launch change after 1000 steps (x, y, z normals, - and + sides; CPU and GPU)") {
    for (const char* kind : {"cpu", "gpu"}) {
        const std::string name = device_name(kind);
        if (name.empty()) {
            MESSAGE("no " << kind << " device: not judged");
            continue;
        }
        bool known = false;
        for (const Ref& r : kRefs) known = known || name.find(r.device) != std::string::npos;
        for (const Case& c : cases()) {
            INFO(kind << " device '" << name << "', box " << c.name);
            ol::Simulation sim = make_on(c, kind);
            sim.run(kSteps);
            const Digests d = digests_of(sim, c.wale.has_value());
            const Field u = read_field(sim, "u");
            bool finite = true;
            for (const float x : u.v) finite = finite && std::isfinite(x);
            CHECK_MESSAGE(finite, "the velocity is not finite after " << kSteps << " steps");
            if (!known) {
                MESSAGE("no references for this device: not judged; digests of this build follow on stdout");
                print_refs(name, c.name, d);
                continue;
            }
            std::size_t matched = 0;
            for (const auto& [field, h] : d)
                for (const Ref& r : kRefs)
                    if (name.find(r.device) != std::string::npos && c.name == std::string(r.box) && field == r.field) {
                        ++matched;
                        CHECK_MESSAGE(h == r.digest, "field " << field << " differs from the build before the change");
                    }
            CHECK_MESSAGE(matched == d.size(), matched << " of " << d.size() << " fields have a reference");
            if (matched != d.size()) print_refs(name, c.name, d);
        }
    }
}

TEST_CASE("negative control: the outflow box with sigma 0.3 instead of 0.25 on x+ gives other digests than the reference" * doctest::skip(turbolbm_test::no_cpu())) {
    std::vector<Case> all = cases();
    Case c = all[1];
    c.box.faces[1].second = open_face(0.3, 41.0);
    const std::string name = device_name("cpu");
    REQUIRE(!name.empty());
    if (std::none_of(kRefs.begin(), kRefs.end(), [&](const Ref& r) { return name.find(r.device) != std::string::npos; })) {
        MESSAGE("no references for the CPU '" << name << "': not judged");
        return;
    }
    ol::Simulation sim = make_on(c, "cpu");
    sim.run(kSteps);
    const Digests d = digests_of(sim, false);
    std::size_t compared = 0, differ = 0;
    for (const auto& [field, h] : d)
        for (const Ref& r : kRefs)
            if (name.find(r.device) != std::string::npos && std::string(r.box) == all[1].name && field == r.field && (field == "f" || field == "rho" || field == "u")) {
                ++compared;
                differ += h != r.digest ? 1u : 0u;
            }
    CHECK_MESSAGE(compared == 3u, "references of f, rho and u of box " << all[1].name << " on the CPU device: " << compared);
    CHECK_MESSAGE(differ == compared, differ << " of " << compared << " digests differ: the comparison cannot fail");
}
