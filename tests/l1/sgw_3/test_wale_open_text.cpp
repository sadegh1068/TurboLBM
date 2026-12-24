#include <ostream>

#include <doctest/doctest.h>

#include <iomanip>
#include <sstream>

#include "sgw_3_rig.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm_sgw3;

namespace {

using turbolbm::test::hex;

}

TEST_CASE("Smagorinsky with open faces unchanged: program text and step sequence of the test 9 configuration are byte for byte as before the package (f32, f16s)" * doctest::skip(turbolbm_test::no_cpu())) {
    const std::uint64_t kProgram[2] = {0xb7b34a22e73035acull, 0xa3b3fc2499637ccaull};
    const std::uint64_t kSequence[2] = {0xc704dcd9c7b0b656ull, 0xbe93a6149f5f4e35ull};
    const char* storage[2] = {"f32", "f16s"};
    for (int i = 0; i < 2; ++i) {
        INFO(storage[i]);
        ol::Simulation sim = turbolbm_obc2::make(turbolbm_obc2::jet_box(storage[i]));
        const std::string prog = program_text(sim);
        const std::string seq = sequence_text(sim.describe());
        REQUIRE_FALSE(seq.empty());
        CHECK_MESSAGE(fnv1a64(prog) == kProgram[i], "program text: " << hex(fnv1a64(prog)));
        CHECK_MESSAGE(fnv1a64(seq) == kSequence[i], "step sequence: " << hex(fnv1a64(seq)));
        CHECK_FALSE(txt_has(prog, "wale"));
        CHECK_FALSE(txt_has(seq, "wale"));
        CHECK(txt_has(seq, "open_rebuild"));
    }
}
