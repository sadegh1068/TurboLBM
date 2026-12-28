#include <ostream>

#include <doctest/doctest.h>

#include "xm_common.hpp"

using namespace turbolbm_px2;

TEST_CASE("X3: the message bytes of both merged paths (merged, merged_host_staged) equal those of the per-message path, section ranges only, every record, both parities, every partition of every model") {
    for (Harness* h : all_harnesses()) {
        const std::vector<std::string> parts = h->parts();
        for (std::size_t p = 0; p < parts.size(); ++p) {
            INFO("model " << h->name() << ", partition " << parts[p]);
            const std::unique_ptr<sm::BlockGroup> a = h->make(p, sm::ExchangePath::per_message, sm::ExchangeFault::none);
            std::vector<std::unique_ptr<sm::BlockGroup>> bs;
            for (const sm::ExchangePath path : merged_paths()) bs.push_back(h->make(p, path, sm::ExchangeFault::none));
            REQUIRE(a->size() >= 2);
            h->start(*a, p);
            for (auto& b : bs) h->start(*b, p);
            a->run(2, h->step_class());
            std::vector<sm::RawState> st = a->raw_states();
            scramble_populations(*a, st, 1000u + static_cast<std::uint32_t>(p));
            a->restore(st);
            for (auto& b : bs) b->restore(st);
            const std::vector<Record> records = records_of(*h, *a);
            REQUIRE(records.size() >= 2);
            std::size_t compared = 0, nonzero = 0;
            for (const Record& r : records)
                for (const std::uint32_t pr : {0u, 1u}) {
                    INFO("record " << r.label << " (" << r.names.size() << " parts), parity " << pr << ", finalisation " << r.finalisation);
                    const std::vector<std::pair<std::string, std::uint32_t>> parity = parity_all(*a, pr);
                    const Messages ma = sm::pack_only(*a, std::span<const std::string>(r.names), parity, r.finalisation);
                    REQUIRE_MESSAGE(!ma.empty(), "the reference path packs no message: the case is vacuous");
                    for (std::size_t i = 0; i < bs.size(); ++i) {
                        INFO("path " << path_name(merged_paths()[i]));
                        const Messages mb = sm::pack_only(*bs[i], std::span<const std::string>(r.names), parity, r.finalisation);
                        const std::string d = diff_messages(ma, mb);
                        CHECK_MESSAGE(d.empty(), d);
                    }
                    for (const auto& m : ma)
                        for (const std::byte v : m.second) nonzero += v != std::byte{0} ? 1u : 0u;
                    ++compared;
                }
            CHECK(compared == 2 * records.size());
            CHECK_MESSAGE(nonzero > 0, "every packed byte is zero: the state is vacuous");
        }
    }
}
