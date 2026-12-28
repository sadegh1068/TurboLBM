#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "plic_device_rig.hpp"

using namespace turbolbm::test::m52;
using turbolbm::model::fs::plic_d0_analytic;
using turbolbm::model::fs::plic_volume;

namespace {

const turbolbm::test::Npz& oracle() {
    static const turbolbm::test::Npz z(oracle_path());
    return z;
}

constexpr double kMeanBound = 1e-7;
constexpr double kMaxBound = 1e-5;
constexpr double kAgreeBound = 1e-5;

std::array<float, 3> to_float(const Vec3& n) { return {static_cast<float>(n[0]), static_cast<float>(n[1]), static_cast<float>(n[2])}; }

struct GroupRecords {
    std::vector<float> packed;
    std::vector<std::size_t> index;
};
GroupRecords group_records(const Tgt& t, std::int32_t group) {
    GroupRecords g;
    for (std::size_t i = 0; i < t.V0.size(); ++i) {
        if (t.group[i] != group) continue;
        push_record(g.packed, t.V0[i], t.n[i]);
        g.index.push_back(i);
    }
    return g;
}

ErrorStats errors_vs_volume(const Tgt& t, const GroupRecords& g, const std::vector<float>& d0) {
    ErrorStats s;
    for (std::size_t k = 0; k < g.index.size(); ++k) {
        const std::size_t i = g.index[k];
        s.add(volume_error(static_cast<double>(d0[k]), as_double(t.n[i]), static_cast<double>(t.V0[i])), k);
    }
    return s;
}

}

TEST_CASE("device: test set of 7.5.1 (4096 normals, 1025 volumes incl. 0, 1/2, 1), mean volume error below 1e-7, no NaN") {
    DeviceD0 dev("m52_set751");
    std::mt19937_64 rng(751);
    std::normal_distribution<double> gauss;
    std::vector<Vec3> normals{{1.0, 0.0, 0.0}, {std::sqrt(0.5), std::sqrt(0.5), 0.0}};
    for (int k = 0; k < 510; ++k) {
        Vec3 n{gauss(rng), gauss(rng), gauss(rng)};
        n[rng() % 3] = 0.0;
        normals.push_back(unit(n));
    }
    for (int k = 0; k < 3584; ++k) normals.push_back(unit({gauss(rng), gauss(rng), gauss(rng)}));
    REQUIRE(normals.size() == 4096);

    constexpr int L = 1025;
    ErrorStats all;
    std::size_t block_first = 0;
    constexpr std::size_t block = 512;
    while (block_first < normals.size()) {
        const std::size_t last = std::min(normals.size(), block_first + block);
        std::vector<float> packed;
        packed.reserve((last - block_first) * L * 4);
        for (std::size_t i = block_first; i < last; ++i)
            for (int j = 0; j < L; ++j) push_record(packed, static_cast<float>(j) / 1024.0f, to_float(normals[i]));
        const std::vector<float> d0 = dev.run("tst_plic", packed);
        std::size_t r = 0;
        for (std::size_t i = block_first; i < last; ++i) {
            const Vec3 nf = as_double(to_float(normals[i]));
            for (int j = 0; j < L; ++j, ++r) all.add(volume_error(static_cast<double>(d0[r]), nf, static_cast<double>(j) / 1024.0), r);
        }
        block_first = last;
    }
    INFO("mean " << all.mean() << ", max " << all.max << " over " << all.count << " samples");
    CHECK(all.count == 4096u * L);
    CHECK(all.nonfinite == 0);
    CHECK(all.mean() < kMeanBound);
}

TEST_CASE("device: axis-aligned, face-diagonal and space-diagonal normals with V0 in {0, 1/2, 1} are finite and exact to 1e-6") {
    DeviceD0 dev("m52_axes");
    const float s2 = static_cast<float>(std::sqrt(0.5)), s3 = static_cast<float>(std::sqrt(1.0 / 3.0));
    std::vector<std::array<float, 3>> normals;
    for (const float a : {1.0f, -1.0f}) {
        normals.push_back({a, 0, 0});
        normals.push_back({0, a, 0});
        normals.push_back({0, 0, a});
        for (const float b : {s2, -s2}) {
            normals.push_back({a * s2, b, 0});
            normals.push_back({a * s2, 0, b});
            normals.push_back({0, a * s2, b});
        }
        for (const float b : {s3, -s3})
            for (const float c : {s3, -s3}) normals.push_back({a * s3, b, c});
    }
    std::vector<float> packed;
    for (const auto& n : normals)
        for (const float V0 : {0.0f, 0.5f, 1.0f}) push_record(packed, V0, n);
    const std::vector<float> d0 = dev.run("tst_plic", packed);
    std::size_t r = 0;
    ErrorStats s;
    for (const auto& n : normals) {
        const Vec3 nd = as_double(n);
        const double half_S = 0.5 * l1_norm(nd);
        for (const float V0 : {0.0f, 0.5f, 1.0f}) {
            const double d = static_cast<double>(d0[r]);
            s.add(volume_error(d, nd, V0), r);
            CHECK(std::abs(d - (V0 - 0.5) * 2.0 * half_S) <= 1e-6 * (1.0 + half_S));
            ++r;
        }
    }
    CHECK(s.nonfinite == 0);
    CHECK(s.max <= 1e-6);
}

TEST_CASE("device: targeted set of 7.6.7 (all five cases), maximum volume error at most 1e-5, never non-finite") {
    DeviceD0 dev("m52_targeted");
    const Tgt t = load_tgt(oracle());
    const GroupRecords g = group_records(t, 0);
    REQUIRE(g.index.size() == 8400);
    const std::vector<float> d0 = dev.run("tst_plic", g.packed);
    const ErrorStats s = errors_vs_volume(t, g, d0);
    INFO("max " << s.max << " at sample " << g.index[s.worst] << " (case " << t.cas[g.index[s.worst]] << "), mean " << s.mean());
    CHECK(s.nonfinite == 0);
    CHECK(s.max <= kMaxBound);
    std::array<double, 6> per_case{};
    std::array<std::size_t, 6> count{};
    for (std::size_t k = 0; k < g.index.size(); ++k) {
        const std::size_t i = g.index[k];
        const std::size_t c = static_cast<std::size_t>(t.cas[i]);
        ++count[c];
        per_case[c] = std::max(per_case[c], volume_error(static_cast<double>(d0[k]), as_double(t.n[i]), static_cast<double>(t.V0[i])));
    }
    for (std::size_t c = 1; c <= 5; ++c) {
        CHECK(count[c] > 100);
        CHECK(per_case[c] <= kMaxBound);
    }
}

TEST_CASE("device: subnormal m1 (2^-149 to 2^-120, including 2^-130), step-2 clause m1 < 2^-126, finite and at most 1e-5") {
    DeviceD0 dev("m52_subnormal");
    const Tgt t = load_tgt(oracle());
    const GroupRecords g = group_records(t, 1);
    REQUIRE(g.index.size() == 6720);
    std::size_t subnormal_n1 = 0;
    for (const std::size_t i : g.index) {
        float a = std::min({std::abs(t.n[i][0]), std::abs(t.n[i][1]), std::abs(t.n[i][2])});
        if (a > 0.0f && a < 1.17549435e-38f) ++subnormal_n1;
    }
    CHECK(subnormal_n1 > 3000);
    const std::vector<float> d0 = dev.run("tst_plic", g.packed);
    const ErrorStats s = errors_vs_volume(t, g, d0);
    INFO("max " << s.max << " at sample " << g.index[s.worst]);
    CHECK(s.nonfinite == 0);
    CHECK(s.max <= kMaxBound);
}

TEST_CASE("agreement: device fast SZ against host analytic within 1e-5 in volume on the targeted and the subnormal set") {
    DeviceD0 dev("m52_agree");
    const Tgt t = load_tgt(oracle());
    for (const std::int32_t group : {0, 1}) {
        const GroupRecords g = group_records(t, group);
        const std::vector<float> d0 = dev.run("tst_plic", g.packed);
        double worst = 0.0;
        std::size_t worst_k = 0, bad = 0;
        for (std::size_t k = 0; k < g.index.size(); ++k) {
            const std::size_t i = g.index[k];
            const Vec3 nf = as_double(t.n[i]);
            const double V0 = static_cast<double>(t.V0[i]);
            const double host = plic_d0_analytic(V0, unit(nf));
            const double e = std::abs(plic_volume(static_cast<double>(d0[k]), nf) - plic_volume(host, nf));
            if (!(e <= worst)) {
                worst = e;
                worst_k = k;
            }
            bad += !std::isfinite(e);
        }
        INFO("group " << group << ": max " << worst << " at sample " << g.index[worst_k]);
        CHECK(bad == 0);
        CHECK(worst <= kAgreeBound);
    }
}

TEST_CASE("negative control: the trigonometric step 4 (test-only variant) exceeds 1e-5 on the targeted set, the library does not") {
    DeviceD0 dev("m52_trig");
    const Tgt t = load_tgt(oracle());
    const GroupRecords g = group_records(t, 0);
    const ErrorStats lib = errors_vs_volume(t, g, dev.run("tst_plic", g.packed));
    const ErrorStats trig = errors_vs_volume(t, g, dev.run("tst_plic_trig", g.packed));
    INFO("library max " << lib.max << ", trigonometric variant max " << trig.max << " (numpy FP32: 2.1e-3)");
    CHECK(lib.max <= kMaxBound);
    CHECK(trig.max > kMaxBound);
    std::size_t over = 0;
    const std::vector<float> d0 = dev.run("tst_plic_trig", g.packed);
    for (std::size_t k = 0; k < g.index.size(); ++k) {
        const std::size_t i = g.index[k];
        const double e = volume_error(static_cast<double>(d0[k]), as_double(t.n[i]), static_cast<double>(t.V0[i]));
        over += !(e <= kMaxBound);
    }
    CHECK(over > 20);
}

TEST_CASE("device: d0 is odd in V0 - 1/2 and even in the signs of n, bit for bit (dyadic V0)") {
    DeviceD0 dev("m52_symmetry");
    std::mt19937_64 rng(31);
    std::normal_distribution<double> gauss;
    std::vector<float> a, mirrored, flipped, shifted;
    constexpr int N = 20000;
    for (int k = 0; k < N; ++k) {
        const std::array<float, 3> n = to_float(unit({gauss(rng), gauss(rng), gauss(rng)}));
        const float V0 = static_cast<float>(1 + rng() % 4094) / 4096.0f;
        push_record(a, V0, n);
        push_record(mirrored, 1.0f - V0, n);
        push_record(flipped, V0, {-n[0], n[1], -n[2]});
        push_record(shifted, V0 + 1.0f / 4096.0f, n);
    }
    const std::vector<float> d = dev.run("tst_plic", a), dm = dev.run("tst_plic", mirrored), df = dev.run("tst_plic", flipped), ds = dev.run("tst_plic", shifted);
    std::size_t mirror_mismatch = 0, flip_mismatch = 0, unchanged_by_shift = 0;
    for (int k = 0; k < N; ++k) {
        const auto idx = static_cast<std::size_t>(k);
        mirror_mismatch += std::bit_cast<std::uint32_t>(dm[idx]) != std::bit_cast<std::uint32_t>(-d[idx]) && !(d[idx] == 0.0f && dm[idx] == 0.0f);
        flip_mismatch += std::bit_cast<std::uint32_t>(df[idx]) != std::bit_cast<std::uint32_t>(d[idx]);
        unchanged_by_shift += std::bit_cast<std::uint32_t>(ds[idx]) == std::bit_cast<std::uint32_t>(d[idx]);
    }
    CHECK(mirror_mismatch == 0);
    CHECK(flip_mismatch == 0);
    CHECK(unchanged_by_shift == 0);
}

TEST_CASE("device: small fill levels 1e-10 .. 1e-6 and their complements: d0 within 8 float epsilons (relative) of the double reference, for axis-aligned, diagonal and generic normals") {
    DeviceD0 dev("m52_smallfill");
    const std::vector<Vec3> normals{{1.0, 0.0, 0.0}, {std::sqrt(0.5), std::sqrt(0.5), 0.0}, {1.0 / std::sqrt(3.0), 1.0 / std::sqrt(3.0), 1.0 / std::sqrt(3.0)}, unit({0.2, 0.5, 0.84}), unit({0.01, 0.3, 0.95})};
    std::vector<float> packed;
    std::vector<std::pair<std::size_t, std::size_t>> id;
    std::vector<float> fills;
    for (const double x : {1e-10, 1e-9, 1e-8, 1e-7, 1e-6}) {
        fills.push_back(static_cast<float>(x));
        fills.push_back(static_cast<float>(1.0 - x));
    }
    for (std::size_t i = 0; i < normals.size(); ++i)
        for (std::size_t j = 0; j < fills.size(); ++j) {
            push_record(packed, fills[j], to_float(normals[i]));
            id.emplace_back(i, j);
        }
    const std::vector<float> d0 = dev.run("tst_plic", packed);
    REQUIRE(d0.size() == id.size());
    constexpr double kRel = 8.0 * 1.1920929e-7;
    std::size_t bad = 0;
    double worst = 0.0;
    for (std::size_t k = 0; k < id.size(); ++k) {
        const Vec3 n = unit(as_double(to_float(normals[id[k].first])));
        const double ref = plic_d0_analytic(static_cast<double>(fills[id[k].second]), n);
        const double err = std::abs(static_cast<double>(d0[k]) - ref) / std::max(std::abs(ref), 1e-3);
        worst = std::max(worst, err);
        bad += (std::isfinite(d0[k]) && err <= kRel) ? 0u : 1u;
    }
    INFO("worst relative error of d0: " << worst);
    CHECK(bad == 0);
}
