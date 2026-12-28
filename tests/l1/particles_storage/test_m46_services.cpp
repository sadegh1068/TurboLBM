#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <set>
#include <vector>

#include "../../common/m46_particles.hpp"
#include "l1_device.hpp"

using namespace turbolbm::test::m46;

namespace {

turbolbm::backend::Device& device() {
    static const bool once = (turbolbm::backend::fresh_cache_dir("m46_services"), true);
    (void)once;
    return turbolbm::backend::test_device();
}

constexpr std::array<std::int32_t, 3> kLo{0, 3, 2};
constexpr std::array<std::uint32_t, 3> kExt{6, 5, 4};

TestGrid grid() { return TestGrid{kLo, kExt, {6, 8, 6}, {false, false, false}}; }

std::vector<ParticleRecord> base_particles(std::uint64_t seed) {
    std::mt19937_64 g(seed);
    std::vector<ParticleRecord> v = random_records(g, 4000, 0, kLo, kExt);
    for (std::size_t i = 0; i < v.size(); ++i) v[i].id = 1000 + 3 * static_cast<std::uint64_t>(i);
    return v;
}

}

TEST_CASE("binning: bins are bit-identical over 20 random construction histories and equal the host reference (counting sort, per-cell lists in ascending id)") {
    const std::vector<ParticleRecord> base = base_particles(46001);
    const Bins ref = reference_bins(grid(), base, {});
    REQUIRE(ref.ids.size() == base.size());
    for (std::size_t c = 0; c < 120; ++c) CHECK(ref.start[c + 1] - ref.start[c] >= 2u);
    std::mt19937_64 g(46002);
    for (int order = 0; order < 20; ++order) {
        INFO("history " << order);
        std::vector<ParticleRecord> first_part;
        std::vector<std::vector<ParticleRecord>> chunks(1 + static_cast<std::size_t>(g() % 4));
        for (const ParticleRecord& r : base) {
            const std::uint64_t pick = g() % (chunks.size() + 1);
            (pick == chunks.size() ? first_part : chunks[pick]).push_back(r);
        }
        ParticleSet set(device(), 4096);
        if (order % 2 == 1) {
            const std::vector<ParticleRecord> junk = random_records(g, 50, 0, kLo, kExt);
            const std::vector<std::uint64_t> junk_ids = set.create(junk);
            set.set_active(junk_ids, false);
            set.compact();
            REQUIRE(set.owned_count() == 0);
        }
        set.add(first_part);
        for (const std::vector<ParticleRecord>& c : chunks) set.merge_arrivals(c, {});
        REQUIRE(set.owned_count() == base.size());
        set.bin(grid().to_service());
        CHECK(same(set.read_bins(), ref));
        set.bin(grid().to_service());
        CHECK(same(set.read_bins(), ref));
        CHECK(same_lists(set.read_owned(), base));
    }
}

TEST_CASE("binning negative control: without the per-bin sort by id the lists differ from the reference when owned and ghost ids interleave, the counts do not") {
    std::mt19937_64 g(46010);
    std::vector<ParticleRecord> owned = random_records(g, 2000, 0, kLo, kExt);
    std::vector<GhostRecord> ghosts;
    for (std::size_t i = 0; i < owned.size(); ++i) owned[i].id = 2 * static_cast<std::uint64_t>(i);
    for (std::size_t i = 0; i < 1500; ++i) ghosts.push_back(ghost_of(random_record(g, 2 * i + 1, kLo, kExt)));
    ParticleSet set(device(), 4096);
    set.add(owned);
    set.merge_arrivals({}, ghosts);
    const Bins ref = reference_bins(grid(), owned, ghosts);
    set.bin(grid().to_service());
    CHECK(same(set.read_bins(), ref));
    for (int repeat = 0; repeat < 5; ++repeat) {
        BinOptions broken;
        broken.sort_by_id = false;
        set.bin(grid().to_service(), broken);
        const Bins got = set.read_bins();
        CHECK(got.start == ref.start);
        CHECK_FALSE(same(got, ref));
        std::vector<std::uint64_t> a = got.ids, b = ref.ids;
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        CHECK(a == b);
    }
}

TEST_CASE("bin key (F3): the index cell is clamped to 0..L-1 on non-periodic axes and wrapped on periodic axes; a key outside the grid range is not binned") {
    const std::array<std::int32_t, 3> dom{6, 5, 4};
    std::mt19937_64 g(46011);
    std::vector<ParticleRecord> v;
    for (std::uint64_t id = 0; id < 3000; ++id) {
        ParticleRecord r = random_record(g, id, kLo, kExt);
        for (int a = 0; a < 3; ++a) r.index[a] = static_cast<std::int32_t>(g() % static_cast<std::uint64_t>(dom[a] + 19)) - 9;
        v.push_back(r);
    }
    v[0].index = {-1, -1, -1};
    v[1].index = {dom[0], dom[1], dom[2]};
    v[2].index = {dom[0] + 7, -4, dom[2] + 2};
    struct Case {
        std::array<bool, 3> periodic;
        std::array<std::int32_t, 3> lo;
        std::array<std::uint32_t, 3> ext;
    };
    const std::vector<Case> cases{{{false, false, false}, {0, 0, 0}, {6, 5, 4}},
                                  {{true, false, true}, {0, 0, 0}, {6, 5, 4}},
                                  {{true, true, true}, {0, 0, 0}, {6, 5, 4}},
                                  {{false, true, false}, {2, 1, 0}, {3, 3, 4}}};
    for (const Case& c : cases) {
        INFO("periodic " << c.periodic[0] << c.periodic[1] << c.periodic[2] << " lo " << c.lo[0] << c.lo[1] << c.lo[2]);
        const TestGrid bg{c.lo, c.ext, dom, c.periodic};
        const Bins ref = reference_bins(bg, v, {});
        ParticleSet set(device(), 4096);
        set.add(v);
        set.bin(bg.to_service());
        CHECK(same(set.read_bins(), ref));
        CHECK(ref.ids.size() > 100);
    }
    {
        const TestGrid bg{{0, 0, 0}, {6, 5, 4}, dom, {false, false, false}};
        ParticleSet set(device(), 4096);
        set.add(v);
        set.bin(bg.to_service());
        const Bins got = set.read_bins();
        CHECK(got.ids.size() == v.size());
        std::size_t inside = 0;
        for (const ParticleRecord& r : v)
            if (r.index[0] == 0 && r.index[1] == 0 && r.index[2] == 0) ++inside;
        CHECK(got.start[1] - got.start[0] > inside);
    }
}

TEST_CASE("add (F1): ids that are not strictly ascending, or not above every owned id, are refused before any write; next_id is raised so that create never reuses an id") {
    std::mt19937_64 g(46012);
    ParticleSet set(device(), 400);
    const std::vector<ParticleRecord> first = random_records(g, 61, 0, kLo, kExt);
    set.add(first);
    CHECK(set.state().next_id > 60);
    const ParticleState state_before = set.state();
    auto refused = [&](const std::vector<ParticleRecord>& bad, const char* what) {
        INFO(what);
        turbolbm::ErrorKind kind{};
        const std::string text = error_text([&] { set.add(bad); }, &kind);
        REQUIRE_FALSE(text.empty());
        CHECK(kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK(contains(text, "EXT-48"));
        CHECK(same_lists(set.read_slots(), first));
        CHECK(same(set.state(), state_before));
    };
    {
        std::vector<ParticleRecord> bad = random_records(g, 5, 100, kLo, kExt);
        std::swap(bad[1], bad[3]);
        refused(bad, "unsorted");
    }
    {
        std::vector<ParticleRecord> bad = random_records(g, 5, 100, kLo, kExt);
        bad[3].id = bad[2].id;
        refused(bad, "repeated id in the list");
    }
    refused(random_records(g, 5, 50, kLo, kExt), "ids 50..54 overlap the owned ids 0..60");
    refused(random_records(g, 5, 60, kLo, kExt), "the first id equals the largest owned id");
    {
        std::vector<ParticleRecord> bad = random_records(g, 5, 100, kLo, kExt);
        bad[4].id = 3;
        refused(bad, "last id below the owned ids");
    }
    const std::vector<ParticleRecord> more = random_records(g, 10, 200, kLo, kExt);
    CHECK(error_text([&] { set.add(more); }).empty());
    CHECK(set.owned_count() == 71);
    CHECK(set.state().next_id > 209);
    const std::vector<std::uint64_t> ids = set.create(random_records(g, 3, 0, kLo, kExt));
    REQUIRE(ids.size() == 3);
    CHECK(ids[0] > 209);
    CHECK(ids[1] == ids[0] + 1);
    ParticleSet fresh(device(), 400);
    fresh.add(first);
    const std::vector<std::uint64_t> next = fresh.create(random_records(g, 2, 0, kLo, kExt));
    REQUIRE(next.size() == 2);
    CHECK(next[0] > 60);
}

TEST_CASE("duplicate ids (F2): an arrival whose id equals an owned id is refused and the set is unchanged; restore refuses duplicate ids and a next_id not above the largest id") {
    std::mt19937_64 g(46013);
    ParticleSet set(device(), 300);
    std::vector<ParticleRecord> mine;
    for (const ParticleRecord& r : random_records(g, 100, 0, kLo, kExt))
        if (r.id % 2 == 0) mine.push_back(r);
    set.add(mine);
    std::vector<GhostRecord> ghosts;
    for (int i = 0; i < 6; ++i) ghosts.push_back(ghost_of(random_record(g, 700 + static_cast<std::uint64_t>(i), kLo, kExt)));
    set.merge_arrivals({}, ghosts);
    const ParticleState state_before = set.state();
    std::vector<ParticleRecord> arrivals = random_records(g, 20, 101, kLo, kExt);
    arrivals.push_back(random_record(g, mine[10].id, kLo, kExt));
    std::sort(arrivals.begin(), arrivals.end(), [](const ParticleRecord& a, const ParticleRecord& b) { return a.id < b.id; });
    turbolbm::ErrorKind kind{};
    const std::string text = error_text([&] { set.merge_arrivals(arrivals, {}); }, &kind);
    INFO(text);
    REQUIRE_FALSE(text.empty());
    CHECK(kind == turbolbm::ErrorKind::InvalidArgument);
    CHECK(contains(text, "EXT-48"));
    CHECK(set.owned_count() == mine.size());
    CHECK(same_lists(set.read_slots(), mine));
    CHECK(set.ghost_count() == ghosts.size());
    CHECK(same_lists(set.read_ghosts(), ghosts));
    CHECK(same(set.state(), state_before));
    arrivals.erase(std::find_if(arrivals.begin(), arrivals.end(), [&](const ParticleRecord& r) { return r.id == mine[10].id; }));
    CHECK(error_text([&] { set.merge_arrivals(arrivals, {}); }).empty());
    CHECK(set.owned_count() == mine.size() + arrivals.size());

    ParticleSet dst(device(), 300);
    dst.create(random_records(g, 5, 0, kLo, kExt));
    const std::vector<ParticleRecord> dst_before = dst.read_slots();
    ParticleImage image;
    image.owned = random_records(g, 10, 0, kLo, kExt);
    image.state.next_id = 100;
    {
        ParticleImage dup = image;
        dup.owned[6].id = dup.owned[5].id;
        const std::string t = error_text([&] { dst.restore(dup); }, &kind);
        REQUIRE_FALSE(t.empty());
        CHECK(kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK(contains(t, "EXT-48"));
        CHECK(same_lists(dst.read_slots(), dst_before));
    }
    for (const std::uint64_t bad_next : {std::uint64_t{9}, std::uint64_t{3}, std::uint64_t{0}}) {
        ParticleImage bad = image;
        bad.state.next_id = bad_next;
        const std::string t = error_text([&] { dst.restore(bad); }, &kind);
        INFO("next_id " << bad_next);
        REQUIRE_FALSE(t.empty());
        CHECK(kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK(contains(t, "EXT-48"));
        CHECK(same_lists(dst.read_slots(), dst_before));
    }
    image.state.next_id = 10;
    CHECK(error_text([&] { dst.restore(image); }).empty());
    CHECK(dst.owned_count() == 10);
}

TEST_CASE("binning: owned and ghost copies are binned together in ascending id; inactive particles and particles outside the grid are not binned") {
    std::mt19937_64 g(46003);
    std::vector<ParticleRecord> owned = random_records(g, 1500, 0, kLo, kExt);
    for (std::size_t i = 0; i < owned.size(); ++i) owned[i].id = 10 * static_cast<std::uint64_t>(i);
    std::vector<ParticleRecord> ghost_src = random_records(g, 300, 0, kLo, kExt);
    std::vector<GhostRecord> ghosts;
    for (std::size_t i = 0; i < ghost_src.size(); ++i) {
        ghost_src[i].id = 10 * static_cast<std::uint64_t>(i) * 5 + 5;
        ghosts.push_back(ghost_of(ghost_src[i]));
    }
    for (std::size_t i = 0; i < 20; ++i) owned[i * 7].index[0] = kLo[0] + static_cast<std::int32_t>(kExt[0]) + static_cast<std::int32_t>(i % 3);

    ParticleSet set(device(), 2048);
    set.add(owned);
    set.merge_arrivals({}, ghosts);
    REQUIRE(set.owned_count() == owned.size());
    REQUIRE(set.ghost_count() == ghosts.size());
    std::vector<std::uint64_t> off;
    for (std::size_t i = 3; i < owned.size() && off.size() < 100; i += 11) off.push_back(owned[i].id);
    set.set_active(off, false);
    for (ParticleRecord& r : owned)
        if (std::find(off.begin(), off.end(), r.id) != off.end()) r.active = 0;

    set.bin(grid().to_service());
    const Bins ref = reference_bins(grid(), owned, ghosts);
    CHECK(ref.ids.size() == owned.size() + ghosts.size() - 100);
    CHECK(same(set.read_bins(), ref));
}

TEST_CASE("compaction: removes the inactive owned particles keeping the order, returns their number, counts nothing, leaves the ghosts and next_id alone") {
    std::mt19937_64 g(46004);
    std::vector<ParticleRecord> v = random_records(g, 500, 100, kLo, kExt);
    ParticleSet set(device(), 700);
    set.add(v);
    std::vector<GhostRecord> ghosts;
    for (int i = 0; i < 40; ++i) ghosts.push_back(ghost_of(random_record(g, 5000 + static_cast<std::uint64_t>(i), kLo, kExt)));
    set.merge_arrivals({}, ghosts);
    const ParticleState before = set.state();
    std::vector<std::uint64_t> off;
    std::vector<ParticleRecord> expected;
    for (const ParticleRecord& r : v) {
        const bool kill = (r.id % 3 == 0) || (r.id % 17 == 0);
        if (kill) off.push_back(r.id);
        else expected.push_back(r);
    }
    set.set_active(off, false);
    REQUIRE(set.owned_count() == v.size());
    CHECK(set.compact() == off.size());
    CHECK(set.owned_count() == expected.size());
    CHECK(same_lists(set.read_slots(), expected));
    CHECK(set.ghost_count() == ghosts.size());
    CHECK(same_lists(set.read_ghosts(), ghosts));
    CHECK(set.counters() == std::array<std::uint64_t, 3>{0, 0, 0});
    CHECK(same(set.state(), before));
    CHECK(set.compact() == 0);
    CHECK(same_lists(set.read_slots(), expected));
    std::vector<ParticleRecord> reversed(expected.rbegin(), expected.rend());
    CHECK_FALSE(same_lists(set.read_slots(), reversed));
}

TEST_CASE("E2 unpack: arrivals are merged into the owned particles by id (stable merge), the ghosts are replaced completely and follow in ascending id") {
    std::mt19937_64 g(46005);
    std::vector<ParticleRecord> mine, theirs;
    for (std::uint64_t id = 0; id < 400; ++id) {
        ParticleRecord r = random_record(g, id, kLo, kExt);
        ((id % 2 == 0) ? mine : theirs).push_back(r);
    }
    ParticleSet set(device(), 600);
    set.add(mine);
    std::vector<GhostRecord> first, second;
    for (int i = 0; i < 25; ++i) first.push_back(ghost_of(random_record(g, 1000 + static_cast<std::uint64_t>(i), kLo, kExt)));
    for (int i = 0; i < 4; ++i) second.push_back(ghost_of(random_record(g, 2000 + 2 * static_cast<std::uint64_t>(i), kLo, kExt)));
    set.merge_arrivals({}, first);
    CHECK(set.ghost_count() == first.size());
    CHECK(same_lists(set.read_ghosts(), first));
    set.merge_arrivals(theirs, second);
    const std::vector<ParticleRecord> slots = set.read_slots();
    REQUIRE(slots.size() == 400);
    CHECK(ascending_ids(slots));
    std::vector<ParticleRecord> all = mine;
    all.insert(all.end(), theirs.begin(), theirs.end());
    std::sort(all.begin(), all.end(), [](const ParticleRecord& a, const ParticleRecord& b) { return a.id < b.id; });
    CHECK(same_lists(slots, all));
    CHECK(set.ghost_count() == second.size());
    CHECK(same_lists(set.read_ghosts(), second));
    std::vector<ParticleRecord> appended = mine;
    appended.insert(appended.end(), theirs.begin(), theirs.end());
    CHECK_FALSE(same_lists(slots, appended));
}

TEST_CASE("overflow: owned plus arrivals plus ghosts above the capacity stops with the owned and ghost counts and the capacity named, before any record is unpacked") {
    std::mt19937_64 g(46006);
    ParticleSet set(device(), 97);
    const std::vector<ParticleRecord> mine = random_records(g, 61, 0, kLo, kExt);
    set.add(mine);
    std::vector<ParticleRecord> arrivals = random_records(g, 29, 1000, kLo, kExt);
    std::vector<GhostRecord> ghosts;
    for (int i = 0; i < 23; ++i) ghosts.push_back(ghost_of(random_record(g, 5000 + static_cast<std::uint64_t>(i), kLo, kExt)));
    {
        turbolbm::ErrorKind kind{};
        const std::string text = error_text([&] { set.merge_arrivals(arrivals, ghosts); }, &kind);
        REQUIRE_FALSE(text.empty());
        CHECK(kind == turbolbm::ErrorKind::Configuration);
        INFO(text);
        CHECK(contains(text, "EXT-44"));
        CHECK(contains(text, "owned"));
        CHECK(contains(text, "ghost"));
        CHECK(contains(text, "capacity"));
        CHECK(contains(text, "90"));
        CHECK(contains(text, "23"));
        CHECK(contains(text, "97"));
        CHECK(set.owned_count() == 61);
        CHECK(set.ghost_count() == 0);
        CHECK(same_lists(set.read_slots(), mine));
    }
    {
        std::vector<GhostRecord> many(ghosts.begin(), ghosts.end());
        for (int i = 0; i < 17; ++i) many.push_back(ghost_of(random_record(g, 6000 + static_cast<std::uint64_t>(i), kLo, kExt)));
        turbolbm::ErrorKind kind{};
        const std::string text = error_text([&] { set.merge_arrivals({}, many); }, &kind);
        CHECK(kind == turbolbm::ErrorKind::Configuration);
        CHECK(contains(text, "EXT-44"));
        CHECK(set.owned_count() == 61);
        CHECK(set.ghost_count() == 0);
    }
    {
        std::vector<GhostRecord> seven(ghosts.begin(), ghosts.begin() + 7);
        CHECK(error_text([&] { set.merge_arrivals(arrivals, seven); }).empty());
        CHECK(set.owned_count() + set.ghost_count() == 97);
    }
}

TEST_CASE("overflow: creation and restore beyond the capacity stop the same way and store nothing") {
    std::mt19937_64 g(46007);
    ParticleSet set(device(), 50);
    set.add(random_records(g, 30, 0, kLo, kExt));
    const std::vector<ParticleRecord> before = set.read_slots();
    const ParticleState state_before = set.state();
    const std::vector<ParticleRecord> twenty_one = random_records(g, 21, 100, kLo, kExt);
    turbolbm::ErrorKind kind{};
    std::string text = error_text([&] { set.create(twenty_one); }, &kind);
    REQUIRE_FALSE(text.empty());
    CHECK(kind == turbolbm::ErrorKind::Configuration);
    CHECK(contains(text, "EXT-44"));
    CHECK(contains(text, "capacity"));
    CHECK(set.owned_count() == 30);
    CHECK(same_lists(set.read_slots(), before));
    CHECK(set.state().next_id == state_before.next_id);
    text = error_text([&] { set.add(twenty_one); }, &kind);
    CHECK_FALSE(text.empty());
    CHECK(set.owned_count() == 30);
    ParticleImage image;
    image.owned = random_records(g, 51, 0, kLo, kExt);
    text = error_text([&] { set.restore(image); }, &kind);
    CHECK_FALSE(text.empty());
    CHECK(same_lists(set.read_slots(), before));
}

TEST_CASE("ids: assigned sequentially in creation order, never reused after deactivation and compaction") {
    std::mt19937_64 g(46008);
    ParticleSet set(device(), 400);
    const std::uint64_t first = set.state().next_id;
    std::set<std::uint64_t> used;
    std::vector<ParticleRecord> v = random_records(g, 100, 777, kLo, kExt);
    const std::vector<std::uint64_t> ids1 = set.create(v);
    REQUIRE(ids1.size() == 100);
    for (std::size_t i = 0; i < ids1.size(); ++i) {
        CHECK(ids1[i] == first + i);
        used.insert(ids1[i]);
    }
    CHECK(set.state().next_id == first + 100);
    const std::vector<ParticleRecord> owned1 = set.read_owned();
    REQUIRE(owned1.size() == 100);
    for (std::size_t i = 0; i < owned1.size(); ++i) {
        CHECK(owned1[i].id == ids1[i]);
        CHECK(owned1[i].index == v[i].index);
        CHECK(bits_equal(owned1[i].offset, v[i].offset));
    }
    std::vector<std::uint64_t> off(ids1.begin() + 70, ids1.end());
    off.push_back(ids1[10]);
    off.push_back(ids1[11]);
    set.set_active(off, false);
    set.compact();
    CHECK(set.state().next_id == first + 100);
    const std::vector<std::uint64_t> ids2 = set.create(random_records(g, 20, 0, kLo, kExt));
    REQUIRE(ids2.size() == 20);
    for (std::size_t i = 0; i < ids2.size(); ++i) {
        CHECK(ids2[i] == first + 100 + i);
        CHECK(used.count(ids2[i]) == 0);
    }
    CHECK(set.state().next_id == first + 120);
    CHECK(ascending_ids(set.read_slots()));
    CHECK(set.create({}).empty());
    CHECK(set.state().next_id == first + 120);
}
