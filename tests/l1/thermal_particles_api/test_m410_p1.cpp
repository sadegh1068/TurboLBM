#include <cstdlib>
#include <fstream>

#include "base/util.hpp"
#include "front.hpp"
#include "particles_blocks/m49_rig.hpp"

namespace {
using namespace m410;
namespace m49 = turbolbm::test::m49;
namespace fs = std::filesystem;

std::uint64_t p1_steps() {
    const std::string env = turbolbm::env_value("TURBOLBM_P1_STEPS");
    return env.empty() ? 500u : static_cast<std::uint64_t>(std::strtoull(env.c_str(), nullptr, 10));
}
std::string hex32(float f) {
    char b[16];
    std::snprintf(b, sizeof b, "%08x", std::bit_cast<std::uint32_t>(f));
    return b;
}
}

TEST_CASE("P1 reference: the P1 case on one block of the rig writes the particles and the module state for the Python comparison") {
    m49::Case c;
    c.body_force = {1e-5, 0.0, 0.0};
    const std::uint64_t steps = p1_steps();
    std::unique_ptr<turbolbm::sim::BlockGroup> g = m49::make_group(c, {});
    m49::write_state(*g, c);
    g->setup();
    m49::seed_particles(*g, c, m49::p1_particles());
    while (g->step() < steps) g->run(std::min<std::uint64_t>(m49::kChunk, steps - g->step()), m49::kStepClass);
    const m49::ParticleImage img = m49::image_of(*g);
    REQUIRE(img.owned.size() == 1024);
    const fs::path d = fs::current_path() / "test-output" / "m4_10";
    fs::create_directories(d);
    {
        std::ofstream f(d / "p1_cpp_reference.csv");
        f << "id,ix,iy,iz,ox,oy,oz,active,kind\n";
        for (const m49::ParticleRecord& r : img.owned)
            f << r.id << ',' << r.index[0] << ',' << r.index[1] << ',' << r.index[2] << ',' << hex32(r.offset[0]) << ',' << hex32(r.offset[1]) << ',' << hex32(r.offset[2]) << ',' << static_cast<int>(r.active) << ','
              << static_cast<int>(r.kind) << '\n';
    }
    {
        std::ofstream f(d / "p1_cpp_state.csv");
        char b[64];
        f << "steps,next_id,lost_walls,lost_faces,lost_outlets,lfx,lfy,lfz\n";
        f << steps << ',' << img.state.next_id << ',' << img.state.lost_count[0] << ',' << img.state.lost_count[1] << ',' << img.state.lost_count[2];
        for (int a = 0; a < 3; ++a) {
            std::snprintf(b, sizeof b, "%.17g", img.state.lost_force[static_cast<std::size_t>(a)].to_double(62));
            f << ',' << b;
        }
        f << '\n';
    }
    CHECK(img.state.next_id == 1024);
    CHECK_MESSAGE(fs::file_size(d / "p1_cpp_reference.csv") > 20000, "reference file too small");
    const std::vector<m49::HP> p1 = m49::p1_particles();
    const m49::HP& r0 = p1[0];
    std::size_t moved = 0;
    for (const m49::ParticleRecord& r : img.owned) {
        const m49::HP& s = p1[r.id];
        moved += r.index[0] != s.i[0] || r.offset[0] != s.s[0] || r.index[2] != s.i[2] || r.offset[2] != s.s[2];
    }
    (void)r0;
    CHECK_MESSAGE(moved > 500, "only " << moved << " particles moved in " << steps << " steps");
}
