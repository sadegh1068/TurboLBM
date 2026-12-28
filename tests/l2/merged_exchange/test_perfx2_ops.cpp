#include <algorithm>
#include <ostream>

#include <doctest/doctest.h>

#include "xm_common.hpp"

using namespace turbolbm_px2;

namespace {

struct Tally {
    std::size_t pack = 0, unpack = 0, read = 0, write = 0, flush = 0, host_wait = 0;
};

Tally tally(const std::vector<sm::ExchangeOp>& ops) {
    Tally t;
    for (const sm::ExchangeOp& o : ops) {
        switch (o.kind) {
            case sm::ExchangeOp::pack: ++t.pack; break;
            case sm::ExchangeOp::unpack: ++t.unpack; break;
            case sm::ExchangeOp::read: ++t.read; break;
            case sm::ExchangeOp::write: ++t.write; break;
            case sm::ExchangeOp::flush: ++t.flush; break;
            case sm::ExchangeOp::host_wait: ++t.host_wait; break;
        }
    }
    return t;
}

std::vector<std::size_t> per_block(const std::vector<sm::ExchangeOp>& ops, sm::ExchangeOp::Kind kind, std::size_t blocks) {
    std::vector<std::size_t> n(blocks, 0);
    for (const sm::ExchangeOp& o : ops)
        if (o.kind == kind) {
            REQUIRE(o.block < blocks);
            ++n[o.block];
        }
    return n;
}

void check_step_a_order(const std::vector<sm::ExchangeOp>& ops, const std::string& what) {
    std::size_t wait_at = ops.size(), first_write = ops.size(), last_read = 0, first_unpack = ops.size();
    std::vector<std::size_t> pack_at(64, ops.size());
    for (std::size_t i = 0; i < ops.size(); ++i) {
        const sm::ExchangeOp& o = ops[i];
        if (o.kind == sm::ExchangeOp::host_wait) wait_at = i;
        if (o.kind == sm::ExchangeOp::write) first_write = std::min(first_write, i);
        if (o.kind == sm::ExchangeOp::read) last_read = std::max(last_read, i);
        if (o.kind == sm::ExchangeOp::unpack) first_unpack = std::min(first_unpack, i);
        if (o.kind == sm::ExchangeOp::pack && o.block < pack_at.size()) pack_at[o.block] = i;
    }
    CHECK_MESSAGE(wait_at > last_read, what << ": the host wait must come after every read (R7)");
    CHECK_MESSAGE(first_write > wait_at, what << ": a write before the host wait would deliver bytes that the read has not finished");
    CHECK_MESSAGE(first_unpack > wait_at, what << ": an unpack before the host wait cannot have its message");
    for (std::size_t i = 0; i < ops.size(); ++i)
        if (ops[i].kind == sm::ExchangeOp::read && ops[i].block < pack_at.size()) CHECK_MESSAGE(pack_at[ops[i].block] < i, what << ": the read of block " << ops[i].block << " comes before its pack");
}

struct Delta {
    be::TransferStats s;
    std::uint64_t messages = 0, bytes = 0;
};

Delta measure(sm::BlockGroup& g, std::uint64_t steps, const std::string& cls) {
    const be::TransferStats s0 = be::test_device().transfer_stats();
    const std::vector<sm::ExchangeCounters> c0 = g.counters();
    g.run(steps, cls);
    const be::TransferStats s1 = be::test_device().transfer_stats();
    const std::vector<sm::ExchangeCounters> c1 = g.counters();
    Delta d;
    d.s.to_host_bytes = s1.to_host_bytes - s0.to_host_bytes;
    d.s.to_device_bytes = s1.to_device_bytes - s0.to_device_bytes;
    d.s.to_host_calls = s1.to_host_calls - s0.to_host_calls;
    d.s.to_device_calls = s1.to_device_calls - s0.to_device_calls;
    d.s.copies_bytes = s1.copies_bytes - s0.copies_bytes;
    for (std::size_t b = 0; b < c0.size(); ++b) {
        d.messages += c1[b].messages - c0[b].messages;
        d.bytes += c1[b].bytes - c0[b].bytes;
    }
    return d;
}

std::pair<std::uint64_t, std::uint64_t> layout_totals(sm::BlockGroup& g, const std::vector<std::string>& names) {
    std::uint64_t messages = 0, bytes = 0;
    for (std::uint32_t b = 0; b < g.size(); ++b)
        for (const turbolbm::domain::Offset& o : g.partition().offsets(b))
            if (g.partition().neighbour(b, o)) {
                const std::uint64_t n = md::message_layout(g.model(b).registry, g.model(b).config, names, o).bytes;
                bytes += n;
                messages += n > 0 ? 1u : 0u;
            }
    return {messages, bytes};
}

}

TEST_CASE("F2 (merged_host_staged): every write waits for exactly the unpacks of the previous point that read its mirror, every unpack for the writes of its senders (plain 2x1x1 and 2x2x2)") {
    for (const char* label : {"d3q19 one_step 2x1x1", "d3q19 one_step 2x2x2"}) {
        Harness& h = plain();
        const std::size_t p = find_part(h, label);
        INFO("partition " << h.parts()[p]);
        const std::unique_ptr<sm::BlockGroup> g = h.make(p, sm::ExchangePath::merged_host_staged, sm::ExchangeFault::none);
        h.start(*g, p);
        g->run(1, h.step_class());
        std::vector<std::string> names;
        for (const Record& r : records_of(h, *g))
            if (r.label.rfind(h.step_class() + "/", 0) == 0) {
                REQUIRE(names.empty());
                names = r.names;
            }
        REQUIRE(!names.empty());
        const std::vector<std::set<std::uint32_t>> recv = receivers_of(*g, names);
        std::vector<std::uint32_t> senders;
        for (std::uint32_t x = 0; x < g->size(); ++x)
            if (!recv[x].empty()) senders.push_back(x);
        REQUIRE(!senders.empty());
        sm::set_exchange_op_history(*g, true);
        g->run(2, h.step_class());
        const std::vector<std::vector<sm::ExchangeOp>> hist = sm::exchange_op_history(*g);
        sm::set_exchange_op_history(*g, false);
        REQUIRE(hist.size() == 2);
        for (std::size_t pt = 0; pt < 2; ++pt) {
            INFO("point " << pt + 1 << " of the two");
            std::vector<const sm::ExchangeOp*> writes;
            for (const sm::ExchangeOp& o : hist[pt])
                if (o.kind == sm::ExchangeOp::write) writes.push_back(&o);
            REQUIRE(writes.size() == senders.size());
            std::vector<std::vector<std::pair<std::uint32_t, int>>> gate(g->size());
            for (std::size_t k = 0; k < senders.size(); ++k) {
                const std::uint32_t x = senders[k];
                INFO("write " << k << " of sender " << x);
                const std::uint32_t wblock = *recv[x].begin();
                CHECK(writes[k]->block == wblock);
                std::set<std::pair<std::uint32_t, int>> want;
                for (const std::uint32_t y : recv[x]) want.insert({y, static_cast<int>(sm::ExchangeOp::unpack)});
                CHECK(as_set(writes[k]->deps) == want);
                CHECK(!writes[k]->deps.empty());
                for (const std::uint32_t y : recv[x]) gate[y].emplace_back(wblock, static_cast<int>(sm::ExchangeOp::write));
            }
            std::vector<bool> seen(g->size(), false);
            for (const sm::ExchangeOp& o : hist[pt]) {
                if (o.kind != sm::ExchangeOp::unpack) continue;
                REQUIRE(o.block < g->size());
                if (!seen[o.block]) {
                    seen[o.block] = true;
                    INFO("first unpack of block " << o.block);
                    std::vector<std::pair<std::uint32_t, int>> got = o.deps, want = gate[o.block];
                    std::sort(got.begin(), got.end());
                    std::sort(want.begin(), want.end());
                    CHECK(got == want);
                    CHECK(!o.deps.empty());
                } else {
                    CHECK(o.deps.empty());
                }
            }
        }
    }
}

TEST_CASE("X6 step A (merged_host_staged): plain 2x2x2 on one device, one exchange point = 8 packs, 8 unpacks, 8 reads, 8 writes, 1 host wait, and the bytes of the messages once each way") {
    Harness& h = plain();
    const std::size_t p = find_part(h, "d3q19 one_step 2x2x2");
    const std::unique_ptr<sm::BlockGroup> a = h.make(p, sm::ExchangePath::per_message, sm::ExchangeFault::none);
    const std::unique_ptr<sm::BlockGroup> b = h.make(p, sm::ExchangePath::merged_host_staged, sm::ExchangeFault::none);
    REQUIRE(a->size() == 8);
    h.start(*a, p);
    h.start(*b, p);
    a->run(1, h.step_class());
    b->run(1, h.step_class());

    std::vector<std::string> step_names;
    for (const Record& r : records_of(h, *b))
        if (r.label.rfind(h.step_class() + "/", 0) == 0) {
            REQUIRE(step_names.empty());
            step_names = r.names;
        }
    REQUIRE(!step_names.empty());
    const auto totals = layout_totals(*a, step_names);
    const std::uint64_t expect_messages = totals.first, expect_bytes = totals.second;
    REQUIRE(expect_bytes > 0);
    CHECK(expect_messages == 144);

    sm::set_exchange_op_log(*b, true);
    const Delta da = measure(*a, 1, h.step_class());
    const Delta db = measure(*b, 1, h.step_class());
    CHECK(da.messages == expect_messages);
    CHECK(da.bytes == expect_bytes);
    CHECK(da.s.to_host_bytes == expect_bytes);
    CHECK(da.s.to_device_bytes == expect_bytes);
    CHECK(da.s.to_host_calls == da.messages);
    CHECK(da.s.to_device_calls == da.messages);

    CHECK(db.messages == da.messages);
    CHECK(db.bytes == da.bytes);
    CHECK(db.s.to_host_bytes == expect_bytes);
    CHECK(db.s.to_device_bytes == expect_bytes);
    CHECK(db.s.to_host_calls == 8);
    CHECK(db.s.to_device_calls == 8);
    CHECK(db.s.copies_bytes == 0);

    const std::vector<sm::ExchangeOp>& ops = sm::last_exchange_ops(*b);
    const Tally t = tally(ops);
    CHECK(t.pack == 8);
    CHECK(t.unpack == 8);
    CHECK(t.read == 8);
    CHECK(t.write == 8);
    CHECK(t.host_wait == 1);
    for (const sm::ExchangeOp::Kind k : {sm::ExchangeOp::pack, sm::ExchangeOp::unpack, sm::ExchangeOp::read}) {
        const std::vector<std::size_t> n = per_block(ops, k, 8);
        for (std::size_t blk = 0; blk < 8; ++blk) CHECK_MESSAGE(n[blk] == 1, "block " << blk << " has " << n[blk] << " operations of one kind, expected 1");
    }
    check_step_a_order(ops, "plain 2x2x2");
}

TEST_CASE("X6 step A (merged_host_staged): free surface on 2x2x2: E1 has 8 packs and 16 unpacks (the sets first, then the fields), E2 and E3 8 + 8; every point 8 reads, 8 writes, 1 host wait") {
    Harness& h = free_surface();
    const std::size_t p = find_part(h, "2 x 2 x 2");
    const std::unique_ptr<sm::BlockGroup> a = h.make(p, sm::ExchangePath::per_message, sm::ExchangeFault::none);
    const std::unique_ptr<sm::BlockGroup> b = h.make(p, sm::ExchangePath::merged_host_staged, sm::ExchangeFault::none);
    REQUIRE(a->size() == 8);
    h.start(*a, p);
    h.start(*b, p);
    a->run(1, h.step_class());
    b->run(1, h.step_class());
    sm::set_exchange_op_history(*b, true);
    const Delta da = measure(*a, 1, h.step_class());
    const Delta db = measure(*b, 1, h.step_class());
    const std::vector<std::vector<sm::ExchangeOp>>& hist = sm::exchange_op_history(*b);
    REQUIRE(hist.size() == 3);
    std::vector<Record> step_records;
    for (const Record& r : records_of(h, *b))
        if (r.label.rfind(h.step_class() + "/", 0) == 0) step_records.push_back(r);
    REQUIRE(step_records.size() == 3);
    const std::vector<std::string> sets = set_names(*b);
    std::size_t unpacks[3] = {0, 0, 0}, with_sets_and_celltype = 0;
    const std::size_t packs[3] = {8, 8, 8};
    for (std::size_t i = 0; i < 3; ++i) {
        const auto& n = step_records[i].names;
        const bool has_set = std::any_of(sets.begin(), sets.end(), [&](const std::string& x) { return std::find(n.begin(), n.end(), x) != n.end(); });
        const bool has_ct = std::find(n.begin(), n.end(), "celltype") != n.end();
        unpacks[i] = has_set && has_ct ? 16 : 8;
        with_sets_and_celltype += has_set && has_ct ? 1u : 0u;
    }
    REQUIRE(with_sets_and_celltype == 1);
    for (std::size_t i = 0; i < 3; ++i) {
        INFO("exchange point " << i + 1 << " of the step");
        const Tally t = tally(hist[i]);
        CHECK(t.pack == packs[i]);
        CHECK(t.unpack == unpacks[i]);
        CHECK(t.read == 8);
        CHECK(t.write == 8);
        CHECK(t.host_wait == 1);
        check_step_a_order(hist[i], "free surface point " + std::to_string(i + 1));
        const std::vector<std::size_t> np = per_block(hist[i], sm::ExchangeOp::pack, 8), nu = per_block(hist[i], sm::ExchangeOp::unpack, 8);
        for (std::size_t blk = 0; blk < 8; ++blk) {
            CHECK_MESSAGE(np[blk] == 1, "block " << blk << " packs " << np[blk] << " times");
            CHECK_MESSAGE(nu[blk] == (unpacks[i] == 16 ? 2u : 1u), "block " << blk << " has " << nu[blk] << " unpack launches");
        }
    }
        sm::set_exchange_op_history(*b, false);
    CHECK(db.messages == da.messages);
    CHECK(db.bytes == da.bytes);
    CHECK(db.s.to_host_calls + (da.messages - 24) == da.s.to_host_calls);
    CHECK(db.s.to_device_calls + (da.messages - 24) == da.s.to_device_calls);
    CHECK(db.s.to_host_bytes == da.s.to_host_bytes);
    CHECK(db.s.to_device_bytes == da.s.to_device_bytes);
}

TEST_CASE("X6: counters() and the exchange counts of every field are equal between the per-message path and both merged paths after the same run, every model and partition") {
    for (Harness* h : all_harnesses()) {
        const std::vector<std::string> parts = h->parts();
        for (std::size_t p = 0; p < parts.size(); ++p)
            for (const sm::ExchangePath path : merged_paths()) {
                INFO("model " << h->name() << ", partition " << parts[p] << ", path " << path_name(path));
                const std::unique_ptr<sm::BlockGroup> a = h->make(p, sm::ExchangePath::per_message, sm::ExchangeFault::none);
                const std::unique_ptr<sm::BlockGroup> b = h->make(p, path, sm::ExchangeFault::none);
                h->start(*a, p);
                h->start(*b, p);
                a->run(3, h->step_class());
                b->run(3, h->step_class());
                if (h->host_write(*a, 3u)) {
                    REQUIRE(h->host_write(*b, 3u));
                    a->run(1, h->step_class());
                    b->run(1, h->step_class());
                }
                const std::vector<sm::ExchangeCounters> ca = a->counters(), cb = b->counters();
                REQUIRE(ca.size() == cb.size());
                std::uint64_t messages = 0;
                for (std::size_t blk = 0; blk < ca.size(); ++blk) {
                    CHECK_MESSAGE(ca[blk].points == cb[blk].points, "block " << blk << " points");
                    CHECK_MESSAGE(ca[blk].messages == cb[blk].messages, "block " << blk << " messages");
                    CHECK_MESSAGE(ca[blk].bytes == cb[blk].bytes, "block " << blk << " bytes");
                    messages += ca[blk].messages;
                }
                CHECK(messages > 0);
                std::size_t fields = 0;
                for (const md::FieldSpec& f : a->model(0).registry.fields.fields()) {
                    CHECK_MESSAGE(a->field_exchanges(f.name) == b->field_exchanges(f.name), "field " << f.name);
                    ++fields;
                }
                CHECK(fields > 0);
                CHECK(a->field_exchanges(set_names(*a).front()) > 0);
            }
    }
}
