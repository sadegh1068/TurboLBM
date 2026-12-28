#include <algorithm>
#include <ostream>

#include <doctest/doctest.h>

#include "xm_common.hpp"

using namespace turbolbm_px2;

namespace {

using Dep = std::pair<std::uint32_t, int>;

int K(sm::ExchangeOp::Kind k) { return static_cast<int>(k); }

std::vector<Dep> sorted(std::vector<Dep> v) {
    std::sort(v.begin(), v.end());
    return v;
}

std::size_t count_kind(const std::vector<sm::ExchangeOp>& ops, sm::ExchangeOp::Kind k) {
    std::size_t n = 0;
    for (const sm::ExchangeOp& o : ops) n += o.kind == k ? 1u : 0u;
    return n;
}

void check_point(const std::vector<sm::ExchangeOp>& ops, const std::vector<std::set<std::uint32_t>>& recv, const std::vector<std::uint32_t>& ctx, const std::string& what) {
    INFO(what);
    const std::size_t nb = recv.size();
    REQUIRE(ctx.size() == nb);
    std::vector<std::uint32_t> senders;
    for (std::uint32_t x = 0; x < nb; ++x)
        if (!recv[x].empty()) {
            REQUIRE_MESSAGE(recv[x].count(x) == 0, "block " << x << " receives from itself: the case is not what the test assumes");
            senders.push_back(x);
        }
    REQUIRE(!senders.empty());
    const auto wblock = [&](std::uint32_t x, std::uint32_t c) {
        std::uint32_t w = static_cast<std::uint32_t>(nb);
        for (const std::uint32_t y : recv[x])
            if (ctx[y] == c) w = std::min(w, y);
        return w;
    };
    std::map<std::uint32_t, std::vector<Dep>> pack_want, unpack_want;
    std::vector<std::uint32_t> reads_want;
    std::vector<std::pair<std::uint32_t, std::vector<Dep>>> writes_want;
    for (const std::uint32_t x : senders) {
        std::vector<Dep>& pd = pack_want[x];
        std::set<std::uint32_t> foreign;
        for (const std::uint32_t y : recv[x]) {
            if (ctx[y] == ctx[x]) {
                pd.emplace_back(y, K(sm::ExchangeOp::unpack));
                unpack_want[y].emplace_back(x, K(sm::ExchangeOp::pack));
            } else {
                foreign.insert(ctx[y]);
                unpack_want[y].emplace_back(wblock(x, ctx[y]), K(sm::ExchangeOp::write));
            }
        }
        for (const std::uint32_t c : foreign) {
            reads_want.push_back(x);
            std::vector<Dep> wd;
            for (const std::uint32_t y : recv[x])
                if (ctx[y] == c) wd.emplace_back(y, K(sm::ExchangeOp::unpack));
            writes_want.emplace_back(wblock(x, c), sorted(wd));
        }
    }
    std::map<std::uint32_t, std::vector<Dep>> pack_got, unpack_got;
    std::vector<std::uint32_t> reads_got;
    std::vector<std::pair<std::uint32_t, std::vector<Dep>>> writes_got;
    for (const sm::ExchangeOp& o : ops) {
        REQUIRE(o.block < nb);
        switch (o.kind) {
            case sm::ExchangeOp::pack:
                CHECK_MESSAGE(pack_got.count(o.block) == 0, "block " << o.block << " packs twice");
                pack_got[o.block] = sorted(o.deps);
                break;
            case sm::ExchangeOp::read:
                reads_got.push_back(o.block);
                CHECK_MESSAGE(o.deps.empty(), "a read names a dependency: it follows the pack by queue order");
                break;
            case sm::ExchangeOp::write: writes_got.emplace_back(o.block, sorted(o.deps)); break;
            case sm::ExchangeOp::unpack:
                if (unpack_got.count(o.block) == 0) unpack_got[o.block] = sorted(o.deps);
                else CHECK_MESSAGE(o.deps.empty(), "block " << o.block << ": a second unpack launch has a wait list");
                break;
            default: break;
        }
    }
    for (auto& p : pack_want) p.second = sorted(p.second);
    for (auto& p : unpack_want) p.second = sorted(p.second);
    CHECK(pack_got.size() == pack_want.size());
    for (const auto& p : pack_want) {
        INFO("pack of block " << p.first);
        REQUIRE(pack_got.count(p.first) == 1);
        CHECK(pack_got[p.first] == p.second);
    }
    CHECK(unpack_got.size() == unpack_want.size());
    for (const auto& p : unpack_want) {
        INFO("unpack of block " << p.first);
        REQUIRE(unpack_got.count(p.first) == 1);
        CHECK(unpack_got[p.first] == p.second);
    }
    std::sort(reads_want.begin(), reads_want.end());
    std::sort(reads_got.begin(), reads_got.end());
    CHECK(reads_got == reads_want);
    std::sort(writes_want.begin(), writes_want.end());
    std::sort(writes_got.begin(), writes_got.end());
    CHECK(writes_got == writes_want);
    CHECK(count_kind(ops, sm::ExchangeOp::host_wait) == (reads_want.empty() ? 0u : 1u));
}

void check_flush_gates(const std::vector<sm::ExchangeOp>& seq, std::size_t must_find_from, const std::string& what) {
    std::size_t gated = 0;
    for (std::size_t n = 0; n < seq.size(); ++n)
        for (const Dep& d : seq[n].deps) {
            std::size_t at = seq.size();
            for (std::size_t i = n; i-- > 0;)
                if (seq[i].block == d.first && K(seq[i].kind) == d.second) {
                    at = i;
                    break;
                }
            if (at == seq.size()) {
                CHECK_MESSAGE(n < must_find_from, what << ": op " << n << " names (" << d.first << ", " << d.second << ") which is not in the log before it");
                continue;
            }
            bool flushed = false;
            for (std::size_t i = at + 1; i < n && !flushed; ++i) flushed = seq[i].kind == sm::ExchangeOp::flush && seq[i].block == d.first;
            CHECK_MESSAGE(flushed, what << ": op " << n << " uses op " << at << " (block " << d.first << ", kind " << d.second << ") before the queue of that block was flushed");
            ++gated;
        }
    CHECK_MESSAGE(gated > 0, what << ": no dependency in the log: the check is vacuous");
}

std::vector<sm::ExchangeOp> concat(const std::vector<std::vector<sm::ExchangeOp>>& h) {
    std::vector<sm::ExchangeOp> s;
    for (const auto& p : h) s.insert(s.end(), p.begin(), p.end());
    return s;
}

struct ChainCount {
    std::size_t checked = 0, carried = 0, differing = 0;
};

ChainCount check_pack_chain(sm::BlockGroup& g, const std::vector<std::vector<std::string>>& before, const std::vector<std::vector<std::string>>& logged, const std::vector<std::vector<sm::ExchangeOp>>& hist, const std::string& what) {
    INFO(what);
    ChainCount cc;
    REQUIRE(hist.size() == logged.size());
    std::vector<std::vector<std::set<std::uint32_t>>> recv;
    for (const auto& names : before) recv.push_back(receivers_of(g, names));
    for (const auto& names : logged) recv.push_back(receivers_of(g, names));
    for (std::size_t k = 0; k < logged.size(); ++k) {
        const std::size_t idx = before.size() + k;
        INFO("logged point " << k + 1 << " (record of " << logged[k].size() << " parts)");
        std::map<std::uint32_t, std::vector<Dep>> got;
        for (const sm::ExchangeOp& o : hist[k])
            if (o.kind == sm::ExchangeOp::pack) {
                CHECK_MESSAGE(got.count(o.block) == 0, "block " << o.block << " packs twice");
                got[o.block] = sorted(o.deps);
            }
        for (std::uint32_t x = 0; x < g.size(); ++x) {
            if (recv[idx][x].empty()) {
                CHECK_MESSAGE(got.count(x) == 0, "block " << x << " has no message in this record but packs");
                continue;
            }
            REQUIRE_MESSAGE(got.count(x) == 1, "block " << x << " has a message but no pack op");
            std::size_t j = idx;
            while (j > 0 && recv[j - 1][x].empty()) --j;
            if (j == 0) continue;
            --j;
            std::vector<Dep> want;
            for (const std::uint32_t y : recv[j][x]) want.emplace_back(y, K(sm::ExchangeOp::unpack));
            INFO("pack of block " << x << ", previous packing point " << idx - j << " points back");
            CHECK(got[x] == sorted(want));
            ++cc.checked;
            if (j + 1 != idx) ++cc.carried;
            if (recv[j][x] != recv[idx][x]) ++cc.differing;
        }
    }
    return cc;
}

}

TEST_CASE("X6 step B: plain 2x2x2 under merged on one device: 8 packs, 8 unpacks, no read, no write, no host wait; the transfer counters of the device do not move over 5 steps") {
    Harness& h = plain();
    const std::size_t p = find_part(h, "d3q19 one_step 2x2x2");
    const std::unique_ptr<sm::BlockGroup> a = h.make(p, sm::ExchangePath::per_message, sm::ExchangeFault::none);
    const std::unique_ptr<sm::BlockGroup> b = h.make(p, sm::ExchangePath::merged, sm::ExchangeFault::none);
    REQUIRE(a->size() == 8);
    h.start(*a, p);
    h.start(*b, p);
    a->run(1, h.step_class());
    b->run(1, h.step_class());
    sm::set_exchange_op_log(*b, true);
    be::Device& dev = be::test_device();

    const be::TransferStats a0 = dev.transfer_stats();
    a->run(5, h.step_class());
    const be::TransferStats a1 = dev.transfer_stats();
    CHECK_MESSAGE(a1.to_host_calls > a0.to_host_calls, "the reference path made no transfer in 5 steps: the counters would not see a leak");

    const be::TransferStats s0 = dev.transfer_stats();
    b->run(5, h.step_class());
    const be::TransferStats s1 = dev.transfer_stats();
    CHECK(s1.to_host_calls == s0.to_host_calls);
    CHECK(s1.to_device_calls == s0.to_device_calls);
    CHECK(s1.to_host_bytes == s0.to_host_bytes);
    CHECK(s1.to_device_bytes == s0.to_device_bytes);
    CHECK(s1.copies_bytes == s0.copies_bytes);

    const std::vector<sm::ExchangeOp>& ops = sm::last_exchange_ops(*b);
    CHECK(count_kind(ops, sm::ExchangeOp::pack) == 8);
    CHECK(count_kind(ops, sm::ExchangeOp::unpack) == 8);
    CHECK(count_kind(ops, sm::ExchangeOp::read) == 0);
    CHECK(count_kind(ops, sm::ExchangeOp::write) == 0);
    CHECK(count_kind(ops, sm::ExchangeOp::host_wait) == 0);
    const std::vector<sm::ExchangeCounters> ca = a->counters(), cb = b->counters();
    for (std::size_t blk = 0; blk < ca.size(); ++blk) {
        CHECK(ca[blk].points == cb[blk].points);
        CHECK(ca[blk].messages == cb[blk].messages);
        CHECK(ca[blk].bytes == cb[blk].bytes);
    }
}

TEST_CASE("X6 step B: free surface on 2x2x2 under merged: the point with the sets and celltype has 8 packs and 16 unpacks, the other two 8 + 8, none has a read, a write or a host wait, and no transfer is made") {
    Harness& h = free_surface();
    const std::size_t p = find_part(h, "2 x 2 x 2");
    const std::unique_ptr<sm::BlockGroup> a = h.make(p, sm::ExchangePath::per_message, sm::ExchangeFault::none);
    const std::unique_ptr<sm::BlockGroup> b = h.make(p, sm::ExchangePath::merged, sm::ExchangeFault::none);
    REQUIRE(a->size() == 8);
    h.start(*a, p);
    h.start(*b, p);
    a->run(1, h.step_class());
    b->run(1, h.step_class());
    sm::set_exchange_op_history(*b, true);
    be::Device& dev = be::test_device();
    const be::TransferStats a0 = dev.transfer_stats();
    const std::vector<sm::ExchangeCounters> ca0 = a->counters();
    a->run(1, h.step_class());
    const be::TransferStats a1 = dev.transfer_stats();
    const std::vector<sm::ExchangeCounters> ca1 = a->counters();
    const be::TransferStats s0 = dev.transfer_stats();
    b->run(1, h.step_class());
    const be::TransferStats s1 = dev.transfer_stats();
    const std::vector<std::vector<sm::ExchangeOp>>& hist = sm::exchange_op_history(*b);
    REQUIRE(hist.size() == 3);

    std::vector<Record> step_records;
    for (const Record& r : records_of(h, *b))
        if (r.label.rfind(h.step_class() + "/", 0) == 0) step_records.push_back(r);
    REQUIRE(step_records.size() == 3);
    const std::vector<std::string> sets = set_names(*b);
    std::size_t with_sets_and_celltype = 0;
    for (std::size_t i = 0; i < 3; ++i) {
        const auto& n = step_records[i].names;
        const bool has_set = std::any_of(sets.begin(), sets.end(), [&](const std::string& x) { return std::find(n.begin(), n.end(), x) != n.end(); });
        const bool has_ct = std::find(n.begin(), n.end(), "celltype") != n.end();
        const std::size_t want_unpacks = has_set && has_ct ? 16 : 8;
        with_sets_and_celltype += has_set && has_ct ? 1u : 0u;
        INFO("exchange point " << i + 1 << " of the step: " << step_records[i].label);
        CHECK(count_kind(hist[i], sm::ExchangeOp::pack) == 8);
        CHECK(count_kind(hist[i], sm::ExchangeOp::unpack) == want_unpacks);
        CHECK(count_kind(hist[i], sm::ExchangeOp::read) == 0);
        CHECK(count_kind(hist[i], sm::ExchangeOp::write) == 0);
        CHECK(count_kind(hist[i], sm::ExchangeOp::host_wait) == 0);
    }
    REQUIRE(with_sets_and_celltype == 1);
    std::uint64_t messages = 0, bytes = 0;
    for (std::size_t blk = 0; blk < ca0.size(); ++blk) {
        messages += ca1[blk].messages - ca0[blk].messages;
        bytes += ca1[blk].bytes - ca0[blk].bytes;
    }
    CHECK(s1.to_host_calls - s0.to_host_calls == (a1.to_host_calls - a0.to_host_calls) - messages);
    CHECK(s1.to_device_calls - s0.to_device_calls == (a1.to_device_calls - a0.to_device_calls) - messages);
    CHECK(s1.to_host_bytes - s0.to_host_bytes == (a1.to_host_bytes - a0.to_host_bytes) - bytes);
    CHECK(s1.to_device_bytes - s0.to_device_bytes == (a1.to_device_bytes - a0.to_device_bytes) - bytes);
    CHECK(s1.copies_bytes == s0.copies_bytes);
    sm::set_exchange_op_history(*b, false);
}

TEST_CASE("X7: under merged on one device an unpack waits for exactly the packs of its distinct same-context senders, a pack for exactly the unpacks that read its buffer, every used event is flushed first, no read, write or host wait") {
    struct Row {
        Harness* h;
        const char* part;
    };
    const Row rows[4] = {{&plain(), "d3q19 one_step 2x1x1"}, {&plain(), "d3q19 one_step 2x2x1"}, {&plain(), "d3q19 one_step 2x2x2"}, {&plain(), "d2q9 one_step 3x3x1"}};
    for (const Row& row : rows) {
        Harness& h = *row.h;
        const std::size_t p = find_part(h, row.part);
        INFO("partition " << h.parts()[p]);
        const std::unique_ptr<sm::BlockGroup> g = h.make(p, sm::ExchangePath::merged, sm::ExchangeFault::none);
        h.start(*g, p);
        g->run(1, h.step_class());
        const std::vector<std::set<std::uint32_t>> recv = receivers_of(*g, step_record_names(h, *g));
        const std::vector<std::uint32_t> one_context(g->size(), 0);
        sm::set_exchange_op_history(*g, true);
        g->run(2, h.step_class());
        const std::vector<std::vector<sm::ExchangeOp>> hist = sm::exchange_op_history(*g);
        sm::set_exchange_op_history(*g, false);
        REQUIRE(hist.size() == 2);
        for (std::size_t pt = 0; pt < 2; ++pt) {
            check_point(hist[pt], recv, one_context, "point " + std::to_string(pt + 1) + " of the two");
            CHECK(count_kind(hist[pt], sm::ExchangeOp::host_wait) == 0);
            CHECK(count_kind(hist[pt], sm::ExchangeOp::read) == 0);
            CHECK(count_kind(hist[pt], sm::ExchangeOp::write) == 0);
        }
        const std::vector<sm::ExchangeOp> seq = concat(hist);
        check_flush_gates(seq, hist[0].size(), "plain " + std::string(row.part));
    }
}

TEST_CASE("PERF-X7b: under merged the pack of a block waits for the unpacks of ITS PREVIOUS packing point, whatever record that point had (free surface, 3 records per step, 2 steps; thermal with an ad-hoc record)") {
    ChainCount total;
    std::size_t cases = 0;
    const auto add = [&](const ChainCount& c) {
        total.checked += c.checked;
        total.carried += c.carried;
        total.differing += c.differing;
        ++cases;
    };
    {
        Harness& h = free_surface();
        for (const char* label : {"2 blocks", "2 x 2 x 2"}) {
            const std::size_t p = find_part(h, label);
            INFO("free surface, partition " << h.parts()[p]);
            const std::unique_ptr<sm::BlockGroup> g = h.make(p, sm::ExchangePath::merged, sm::ExchangeFault::none);
            h.start(*g, p);
            std::vector<std::vector<std::string>> step;
            for (const Record& r : records_of(h, *g))
                if (r.label.rfind(h.step_class() + "/", 0) == 0) step.push_back(r.names);
            REQUIRE(step.size() == 3);
            g->run(1, h.step_class());
            sm::set_exchange_op_history(*g, true);
            g->run(2, h.step_class());
            const std::vector<std::vector<sm::ExchangeOp>> hist = sm::exchange_op_history(*g);
            sm::set_exchange_op_history(*g, false);
            std::vector<std::vector<std::string>> logged = step;
            logged.insert(logged.end(), step.begin(), step.end());
            REQUIRE(hist.size() == logged.size());
            const ChainCount c = check_pack_chain(*g, step, logged, hist, "free surface " + h.parts()[p]);
            CHECK(c.checked > 0);
            for (const auto& pt : hist)
                for (const sm::ExchangeOp& o : pt) CHECK((o.kind != sm::ExchangeOp::read && o.kind != sm::ExchangeOp::write && o.kind != sm::ExchangeOp::host_wait));
            check_flush_gates(concat(hist), hist[0].size(), "free surface chain " + h.parts()[p]);
            add(c);
        }
    }
    {
        Harness& h = thermal();
        const std::size_t p = find_part(h, "2x2x1");
        INFO("thermal, partition " << h.parts()[p]);
        const std::unique_ptr<sm::BlockGroup> g = h.make(p, sm::ExchangePath::merged, sm::ExchangeFault::none);
        h.start(*g, p);
        std::vector<std::vector<std::string>> step;
        for (const Record& r : records_of(h, *g))
            if (r.label.rfind(h.step_class() + "/", 0) == 0) step.push_back(r.names);
        REQUIRE(!step.empty());
        const std::vector<std::vector<std::string>> adhoc = h.extra_records();
        REQUIRE(adhoc.size() == 1);
        g->run(1, h.step_class());
        REQUIRE(h.host_write(*g, 5u));
        sm::set_exchange_op_history(*g, true);
        g->run(2, h.step_class());
        const std::vector<std::vector<sm::ExchangeOp>> hist = sm::exchange_op_history(*g);
        sm::set_exchange_op_history(*g, false);
        std::vector<std::vector<std::string>> logged = adhoc;
        logged.insert(logged.end(), step.begin(), step.end());
        logged.insert(logged.end(), step.begin(), step.end());
        REQUIRE(hist.size() == logged.size());
        const ChainCount c = check_pack_chain(*g, step, logged, hist, "thermal with an ad-hoc record");
        CHECK(c.checked > 0);
        check_flush_gates(concat(hist), hist[0].size(), "thermal chain");
        add(c);
    }
    REQUIRE(cases == 3);
    MESSAGE("pack ops checked " << total.checked << ", of them with a previous record of other receivers " << total.differing << ", with the previous packing point more than one point back " << total.carried);
    WARN_MESSAGE(total.differing > 0, "no point has a previous record with other receivers than its own in these harnesses: the case does not tell 'dependencies from the previous point' from 'from the current table'");
    WARN_MESSAGE(total.carried > 0, "no block skipped a point: (b), the readers that carry over a point without a pack, is not exercised");
}

TEST_CASE("2 x 2 x 1 blocks on two devices, two per device: bit-identical to the single-device per-message run after 7 steps, describe() names both transports, one read and one write per (sender, foreign context), one host wait" * doctest::test_suite("devices2")) {
    std::string reason;
    const std::unique_ptr<TwoDevices> td = two_devices(reason);
    if (!td) {
        MESSAGE("X9 skipped: " << reason << " (set TURBOLBM_TEST_DEVICES to two device names, for example \"RTX 5050,cpu\")");
        return;
    }
    Harness& h = plain();
    const std::vector<std::uint32_t> dob = {0, 0, 1, 1};
    const std::unique_ptr<sm::BlockGroup> ref = td->make("2x2x1", sm::ExchangePath::per_message, {}, 1);
    const std::unique_ptr<sm::BlockGroup> mix = td->make("2x2x1", sm::ExchangePath::merged, dob, 2);
    REQUIRE(ref->size() == 4);
    REQUIRE(mix->size() == 4);
    td->start(*ref, "2x2x1");
    td->start(*mix, "2x2x1");
    const std::string desc = mix->describe();
    CHECK_MESSAGE(desc.find("transport: T2 same context, T1 host-staged") != std::string::npos, desc);
    ref->run(7, "lean");
    mix->run(7, "lean");
    const std::string d = diff_states(ref->raw_states(), mix->raw_states());
    CHECK_MESSAGE(d.empty(), "mixed devices against the single-device per-message run after 7 steps: " << d);

    const std::vector<std::set<std::uint32_t>> recv = receivers_of(*mix, step_record_names(h, *mix));
    sm::set_exchange_op_history(*mix, true);
    mix->run(2, "lean");
    const std::vector<std::vector<sm::ExchangeOp>> hist = sm::exchange_op_history(*mix);
    sm::set_exchange_op_history(*mix, false);
    REQUIRE(hist.size() == 2);
    for (std::size_t pt = 0; pt < 2; ++pt) {
        check_point(hist[pt], recv, dob, "mixed point " + std::to_string(pt + 1));
        CHECK(count_kind(hist[pt], sm::ExchangeOp::read) > 0);
    }
    check_flush_gates(concat(hist), hist[0].size(), "mixed 2x2x1");

    const std::unique_ptr<sm::BlockGroup> two = td->make("2x1x1", sm::ExchangePath::merged, {0, 1}, 2);
    td->start(*two, "2x1x1");
    const std::string d2 = two->describe();
    CHECK_MESSAGE(d2.find("transport: T1 host-staged") != std::string::npos, d2);
    CHECK_MESSAGE(d2.find("T2") == std::string::npos, d2);
    two->run(1, "lean");
    const std::vector<std::set<std::uint32_t>> recv2 = receivers_of(*two, step_record_names(h, *two));
    sm::set_exchange_op_history(*two, true);
    two->run(2, "lean");
    const std::vector<std::vector<sm::ExchangeOp>> h2 = sm::exchange_op_history(*two);
    sm::set_exchange_op_history(*two, false);
    REQUIRE(h2.size() == 2);
    for (std::size_t pt = 0; pt < 2; ++pt) {
        check_point(h2[pt], recv2, {0, 1}, "two devices point " + std::to_string(pt + 1));
        CHECK(count_kind(h2[pt], sm::ExchangeOp::read) == 2);
        CHECK(count_kind(h2[pt], sm::ExchangeOp::write) == 2);
        CHECK(count_kind(h2[pt], sm::ExchangeOp::host_wait) == 1);
    }
}

TEST_CASE("teardown: a 2x2x2 group under merged destroyed right after run(5), with no finish and no read, neither hangs nor crashes (plain and free surface)") {
    for (Harness* h : {&plain(), &free_surface()}) {
        const std::size_t p = find_part(*h, h == &plain() ? "d3q19 one_step 2x2x2" : "2 x 2 x 2");
        INFO("model " << h->name());
        CHECK_NOTHROW([&] {
            std::unique_ptr<sm::BlockGroup> g = h->make(p, sm::ExchangePath::merged, sm::ExchangeFault::none);
            h->start(*g, p);
            g->run(5, h->step_class());
            g.reset();
        }());
    }
}
