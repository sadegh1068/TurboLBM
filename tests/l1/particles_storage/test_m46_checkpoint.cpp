#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "../../common/m46_particles.hpp"
#include "l1_device.hpp"

using namespace turbolbm::test::m46;

namespace {

turbolbm::backend::Device& device() {
    static const bool once = (turbolbm::backend::fresh_cache_dir("m46_checkpoint"), true);
    (void)once;
    return turbolbm::backend::test_device();
}

constexpr std::array<std::int32_t, 3> kLo{0, 0, 7};
constexpr std::array<std::uint32_t, 3> kExt{100, 30, 25};

ParticleState odd_state() {
    ParticleState s;
    s.next_id = 0x1234567890ull;
    s.lost_count = {17, 0, 4294967297ull};
    s.lost_force[0] = turbolbm::Fixed128::from_limbs(0x0123456789abcdefull, 0x3ull);
    s.lost_force[1] = -turbolbm::Fixed128::from_limbs(5ull, 0ull);
    s.lost_force[2] = turbolbm::Fixed128::from_limbs(0xfffffffffffffff0ull, 0ull);
    return s;
}

}

TEST_CASE("checkpoint round trip: owned attributes and the state record are bit-identical after image, bytes and restore on a set of another capacity") {
    std::mt19937_64 g(46101);
    ParticleSet a(device(), 300);
    std::vector<ParticleRecord> v = random_records(g, 200, 4000, kLo, kExt);
    for (std::size_t i = 0; i < v.size(); i += 20) v[i].active = 0;
    a.add(v);
    std::vector<GhostRecord> ghosts;
    for (int i = 0; i < 12; ++i) ghosts.push_back(ghost_of(random_record(g, 9000 + static_cast<std::uint64_t>(i), kLo, kExt)));
    a.merge_arrivals({}, ghosts);
    a.bin(TestGrid{kLo, kExt, {100, 30, 32}, {false, false, false}}.to_service());
    a.set_state(odd_state());

    const ParticleImage image = a.checkpoint_image();
    CHECK(image.owned.size() == 200);
    CHECK(ascending_ids(image.owned));
    CHECK(same(image.state, odd_state()));

    const std::vector<std::uint8_t> bytes = serialise(image);
    const ParticleImage back = deserialise(bytes);
    CHECK(same(back, image));

    ParticleSet b(device(), 500);
    b.restore(back);
    CHECK(b.owned_count() == 200);
    CHECK(b.ghost_count() == 0);
    CHECK(same_lists(b.read_owned(), a.read_owned()));
    CHECK(same_lists(b.read_slots(), a.read_slots()));
    CHECK(same(b.state(), a.state()));
    CHECK(b.counters() == a.counters());
    const std::vector<std::uint64_t> ids = b.create(random_records(g, 3, 0, kLo, kExt));
    REQUIRE(ids.size() == 3);
    CHECK(ids[0] == 0x1234567890ull);
    CHECK(ids[2] == 0x1234567892ull);
}

TEST_CASE("checkpoint round trip negative control: one ulp in one offset, one bit in the lost force, one active flag or one kind byte make the comparison fail") {
    std::mt19937_64 g(46102);
    ParticleSet a(device(), 300);
    a.add(random_records(g, 200, 0, kLo, kExt));
    a.set_state(odd_state());
    const ParticleImage image = a.checkpoint_image();
    auto restored_equals_source = [&](const ParticleImage& img) {
        ParticleSet b(device(), 300);
        b.restore(img);
        return same_lists(b.read_owned(), a.read_owned()) && same(b.state(), a.state());
    };
    REQUIRE(restored_equals_source(image));
    {
        ParticleImage bad = image;
        bad.owned[57].offset[1] = std::nextafter(bad.owned[57].offset[1], 2.0f);
        CHECK_FALSE(restored_equals_source(bad));
    }
    {
        ParticleImage bad = image;
        bad.state.lost_force[1] = turbolbm::Fixed128::from_limbs(bad.state.lost_force[1].lo() ^ 1ull, static_cast<std::uint64_t>(bad.state.lost_force[1].hi()));
        CHECK_FALSE(restored_equals_source(bad));
    }
    {
        ParticleImage bad = image;
        bad.owned[3].active ^= 1;
        CHECK_FALSE(restored_equals_source(bad));
    }
    {
        ParticleImage bad = image;
        bad.owned[199].kind ^= 1;
        CHECK_FALSE(restored_equals_source(bad));
    }
    {
        ParticleImage bad = image;
        bad.state.next_id += 1;
        CHECK_FALSE(restored_equals_source(bad));
    }
}

TEST_CASE("restore replaces the set: former particles, ghosts and bins are gone and the owned particles are in ascending id") {
    std::mt19937_64 g(46103);
    ParticleSet src(device(), 300);
    src.add(random_records(g, 120, 50, kLo, kExt));
    src.set_state(odd_state());
    const ParticleImage image = src.checkpoint_image();

    ParticleSet dst(device(), 400);
    dst.create(random_records(g, 77, 0, kLo, kExt));
    std::vector<GhostRecord> ghosts;
    for (int i = 0; i < 9; ++i) ghosts.push_back(ghost_of(random_record(g, 3000 + static_cast<std::uint64_t>(i), kLo, kExt)));
    dst.merge_arrivals({}, ghosts);
    dst.restore(image);
    CHECK(dst.owned_count() == 120);
    CHECK(dst.ghost_count() == 0);
    CHECK(ascending_ids(dst.read_slots()));
    CHECK(same_lists(dst.read_owned(), image.owned));
    CHECK(same(dst.state(), image.state));
}

TEST_CASE("one list for all blocks: the images of two blocks merge into one ascending-id list that restores on a single set; state counters add") {
    std::mt19937_64 g(46104);
    std::vector<ParticleRecord> all = random_records(g, 240, 0, kLo, kExt);
    std::vector<ParticleRecord> even, odd;
    for (const ParticleRecord& r : all) ((r.id % 2 == 0) ? even : odd).push_back(r);
    ParticleSet b0(device(), 200), b1(device(), 200);
    b0.add(even);
    b1.add(odd);
    ParticleState s0, s1;
    s0.next_id = 240;
    s1.next_id = 240;
    s0.lost_count = {1, 2, 3};
    s1.lost_count = {10, 20, 30};
    s0.lost_force[0] = turbolbm::Fixed128::from_limbs(7ull, 0ull);
    s1.lost_force[0] = turbolbm::Fixed128::from_limbs(9ull, 0ull);
    b0.set_state(s0);
    b1.set_state(s1);
    const std::vector<ParticleImage> images{b0.checkpoint_image(), b1.checkpoint_image()};
    const ParticleImage merged = merge_images(images);
    CHECK(ascending_ids(merged.owned));
    CHECK(same_lists(merged.owned, all));
    CHECK(merged.state.next_id == 240);
    CHECK(merged.state.lost_count == std::array<std::uint64_t, 3>{11, 22, 33});
    CHECK(merged.state.lost_force[0] == turbolbm::Fixed128::from_limbs(16ull, 0ull));
    ParticleSet whole(device(), 300);
    whole.restore(merged);
    CHECK(same_lists(whole.read_owned(), all));
}
