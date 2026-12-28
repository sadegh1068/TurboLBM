#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <climits>
#include <cstdint>
#include <limits>
#include <vector>

#include "../../common/m46_particles.hpp"

using namespace turbolbm::test::m46;

namespace {

constexpr std::array<std::int32_t, 3> kLo{-5, -5, -5};
constexpr std::array<std::uint32_t, 3> kExt{40, 40, 40};

ParticleState odd_state() {
    ParticleState s;
    s.next_id = 0xfffffffffffffff0ull;
    s.lost_count = {1, 0xffffffffffffffffull, 4294967296ull};
    s.lost_force[0] = turbolbm::Fixed128::from_limbs(0x8000000000000001ull, 0x7ull);
    s.lost_force[1] = -turbolbm::Fixed128::from_limbs(3ull, 0ull);
    s.lost_force[2] = turbolbm::Fixed128::from_limbs(0ull, 0ull);
    return s;
}

ParticleImage extreme_image() {
    ParticleImage img;
    ParticleRecord r{};
    r.id = 0;
    r.index = {INT_MIN, INT_MAX, 0};
    r.offset = {0.0f, std::numeric_limits<float>::denorm_min(), std::nextafter(1.0f, 0.0f)};
    r.active = 1;
    r.kind = 1;
    r.force = {-0.0f, std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
    r.u_prev = {std::bit_cast<float>(0x7fc12345u), std::numeric_limits<float>::max(), std::numeric_limits<float>::lowest()};
    r.u_prev_valid = 1;
    img.owned.push_back(r);
    r.id = 0xffffffffffffffffull;
    r.index = {-1, -1, -1};
    r.active = 0;
    r.kind = 0;
    r.u_prev_valid = 0;
    img.owned.push_back(r);
    img.state = odd_state();
    return img;
}

}

TEST_CASE("image bytes: round trip is bit-identical for extreme values, signed zeros, infinities, a NaN payload and a 128-bit state record") {
    const ParticleImage img = extreme_image();
    const std::vector<std::uint8_t> bytes = serialise(img);
    CHECK_FALSE(bytes.empty());
    const ParticleImage back = deserialise(bytes);
    REQUIRE(back.owned.size() == 2);
    CHECK(same(back, img));
    CHECK(std::bit_cast<std::uint32_t>(back.owned[0].u_prev[0]) == 0x7fc12345u);
    CHECK(std::bit_cast<std::uint32_t>(back.owned[0].force[0]) == 0x80000000u);
    CHECK(back.owned[1].id == 0xffffffffffffffffull);
    std::mt19937_64 g(46201);
    ParticleImage rnd;
    rnd.owned = random_records(g, 1000, 5, kLo, kExt);
    rnd.state = odd_state();
    const std::vector<std::uint8_t> b1 = serialise(rnd), b2 = serialise(rnd);
    CHECK(b1 == b2);
    CHECK(same(deserialise(b1), rnd));
    ParticleImage empty;
    empty.state = odd_state();
    CHECK(same(deserialise(serialise(empty)), empty));
}

TEST_CASE("image bytes negative control: the comparison and the byte form see one ulp in one attribute, one bit in the state record, a changed id") {
    std::mt19937_64 g(46202);
    ParticleImage rnd;
    rnd.owned = random_records(g, 100, 5, kLo, kExt);
    rnd.state = odd_state();
    const std::vector<std::uint8_t> base = serialise(rnd);
    {
        ParticleImage bad = rnd;
        bad.owned[40].offset[2] = std::nextafter(bad.owned[40].offset[2], 2.0f);
        CHECK_FALSE(same(bad, rnd));
        CHECK(serialise(bad) != base);
        CHECK_FALSE(same(deserialise(serialise(bad)), rnd));
    }
    {
        ParticleImage bad = rnd;
        bad.state.lost_force[0] = turbolbm::Fixed128::from_limbs(bad.state.lost_force[0].lo(), static_cast<std::uint64_t>(bad.state.lost_force[0].hi()) ^ 0x100ull);
        CHECK_FALSE(same(bad, rnd));
        CHECK(serialise(bad) != base);
    }
    {
        ParticleImage bad = rnd;
        bad.owned[0].id += 1;
        CHECK_FALSE(same(bad, rnd));
        CHECK(serialise(bad) != base);
    }
    {
        ParticleImage bad = rnd;
        bad.owned[99].u_prev_valid ^= 1;
        CHECK_FALSE(same(bad, rnd));
        CHECK(serialise(bad) != base);
    }
}

TEST_CASE("image bytes: empty, truncated and foreign bytes are refused with a turbolbm::Error, never read as particles") {
    std::mt19937_64 g(46203);
    ParticleImage rnd;
    rnd.owned = random_records(g, 50, 5, kLo, kExt);
    rnd.state = odd_state();
    const std::vector<std::uint8_t> bytes = serialise(rnd);
    CHECK_FALSE(error_text([&] { (void)deserialise(std::vector<std::uint8_t>{}); }).empty());
    for (const std::size_t cut : {std::size_t{1}, std::size_t{7}, std::size_t{16}, bytes.size() / 2, bytes.size() - 1}) {
        INFO("truncated to " << cut << " of " << bytes.size() << " bytes");
        const std::vector<std::uint8_t> part(bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(cut));
        CHECK_FALSE(error_text([&] { (void)deserialise(part); }).empty());
    }
    const std::vector<std::uint8_t> zeros(bytes.size(), 0);
    CHECK_FALSE(error_text([&] { (void)deserialise(zeros); }).empty());
    std::vector<std::uint8_t> longer = bytes;
    longer.push_back(0);
    CHECK_FALSE(error_text([&] { (void)deserialise(longer); }).empty());
}

TEST_CASE("merge_images: the images of several blocks become one list in ascending id; next_id is the maximum, counters and lost force are summed; a repeated id is refused") {
    std::mt19937_64 g(46204);
    const std::vector<ParticleRecord> all = random_records(g, 300, 10, kLo, kExt);
    std::vector<ParticleImage> blocks(3);
    for (const ParticleRecord& r : all) blocks[(r.id * 2654435761ull >> 7) % 3].owned.push_back(r);
    for (const ParticleImage& b : blocks) {
        REQUIRE_FALSE(b.owned.empty());
        CHECK(ascending_ids(b.owned));
    }
    blocks[0].state.next_id = 310;
    blocks[1].state.next_id = 315;
    blocks[2].state.next_id = 312;
    blocks[0].state.lost_count = {1, 2, 3};
    blocks[1].state.lost_count = {10, 20, 30};
    blocks[2].state.lost_count = {100, 200, 300};
    blocks[0].state.lost_force[1] = turbolbm::Fixed128::from_limbs(0xffffffffffffffffull, 0ull);
    blocks[1].state.lost_force[1] = turbolbm::Fixed128::from_limbs(2ull, 0ull);
    blocks[2].state.lost_force[2] = -turbolbm::Fixed128::from_limbs(5ull, 0ull);
    const ParticleImage merged = merge_images(blocks);
    CHECK(same_lists(merged.owned, all));
    CHECK(merged.state.next_id == 315);
    CHECK(merged.state.lost_count == std::array<std::uint64_t, 3>{111, 222, 333});
    CHECK(merged.state.lost_force[1] == turbolbm::Fixed128::from_limbs(1ull, 1ull));
    CHECK(merged.state.lost_force[2] == -turbolbm::Fixed128::from_limbs(5ull, 0ull));
    CHECK(merged.state.lost_force[0] == turbolbm::Fixed128());
    const std::vector<ParticleImage> single{blocks[1]};
    CHECK(same(merge_images(single), blocks[1]));
    std::vector<ParticleRecord> concatenated;
    for (const ParticleImage& b : blocks) concatenated.insert(concatenated.end(), b.owned.begin(), b.owned.end());
    CHECK_FALSE(ascending_ids(concatenated));
    std::vector<ParticleImage> dup = blocks;
    dup[2].owned.insert(dup[2].owned.begin(), blocks[0].owned.front());
    turbolbm::ErrorKind kind{};
    const std::string text = error_text([&] { (void)merge_images(dup); }, &kind);
    CHECK_FALSE(text.empty());
    CHECK(kind == turbolbm::ErrorKind::InvalidArgument);
}
