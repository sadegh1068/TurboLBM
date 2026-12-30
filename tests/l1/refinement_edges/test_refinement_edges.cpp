#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "l1_device.hpp"
#include "model/lattice/lattice.hpp"
#include "sim/refine/coupler.hpp"

namespace be = turbolbm::backend;
namespace rf = turbolbm::sim::refine;

namespace {

constexpr std::uint32_t kNx = 20, kNy = 18, kFx = 2 * 8 + 4, kFy = 2 * 7 + 4;   // the grid, and a patch over the cells [6, 14) x [5, 12) with two ghost cells on each side
constexpr std::uint32_t kLoX = 6, kLoY = 5;
constexpr float kOld = 7.0f;

double eddy(double x, double y) { return 0.01 + 0.0004 * x + 0.0007 * y + 0.00003 * x * y - 0.00001 * y * y; }   // the coupler interpolates second-order polynomials exactly

struct Rig {
    be::Device* dev = &be::test_device();
    std::unique_ptr<be::Queue> q;
    std::unique_ptr<rf::RefinementCoupler> coupler;
    std::unique_ptr<be::Buffer> pop_c, ct_c, pop_f, ct_f, nut_c, nut_c1, nut_f, reg_c, reg_f;   // nut_c, nut_c1: at the start and at the end of the step of the parent grid

    std::unique_ptr<be::Buffer> filled(const std::vector<float>& v) {
        auto b = dev->allocate({v.size() * 4, false, false});
        (void)q->write(*b, 0, v.size() * 4, v.data());
        q->finish();
        return b;
    }
    std::unique_ptr<be::Buffer> kinds(const std::vector<std::uint8_t>& v) {
        auto b = dev->allocate({v.size(), false, false});
        (void)q->write(*b, 0, v.size(), v.data());
        q->finish();
        return b;
    }
    std::vector<float> read(be::Buffer& b, std::size_t n) {
        std::vector<float> v(n);
        (void)q->read(b, 0, n * 4, v.data());
        q->finish();
        return v;
    }

    /* solid: a column of wall cells of the patch grid and of the parent grid */
    Rig(bool wale, bool strain, std::uint32_t solid_f, std::uint32_t solid_c) {
        q = dev->queue();
        rf::CouplerSpec sp;
        sp.lat = &turbolbm::lattice("d2q9");
        sp.kind_mask_c = sp.kind_mask_f = 3;
        sp.les_mode = wale ? rf::LesMode::wale : rf::LesMode::none;
        sp.strain = strain;
        sp.shape_c = {kNx, kNy, 1};
        sp.shape_f = {kFx, kFy, 1};
        sp.lo = {kLoX, kLoY, 0};
        sp.hi = {kLoX + 8, kLoY + 7, 1};
        sp.pad_lo = sp.pad_hi = {2, 2, 0};
        coupler = std::make_unique<rf::RefinementCoupler>(*dev, sp);
        std::vector<float> nut(kNx * kNy);
        std::vector<std::uint8_t> kc(kNx * kNy, 0), kf(kFx * kFy, 0);
        for (std::uint32_t y = 0; y < kNy; ++y)
            for (std::uint32_t x = 0; x < kNx; ++x) {
                nut[x + kNx * y] = static_cast<float>(eddy(x, y));
                if (x == solid_c) kc[x + kNx * y] = 1;
            }
        for (std::uint32_t y = 0; y < kFy; ++y)
            if (solid_f < kFx) kf[solid_f + kFx * y] = 1;
        pop_c = filled(std::vector<float>(9 * kNx * kNy, 0.0f));
        pop_f = filled(std::vector<float>(9 * kFx * kFy, 0.0f));
        ct_c = kinds(kc);
        ct_f = kinds(kf);
        nut_c = filled(nut);
        for (float& v : nut) v *= 3.0f;
        nut_c1 = filled(nut);
        nut_f = filled(std::vector<float>(kFx * kFy, kOld));
        reg_c = filled(std::vector<float>(6 * kNx * kNy, kOld));
        reg_f = filled(std::vector<float>(6 * kFx * kFy, kOld));
    }

    void prolong(bool wale, bool strain, float alpha) {
        for (const int slot : {0, 1}) (void)coupler->snap_coarse(*q, slot, *pop_c, *ct_c, 0, {}, wale ? (slot == 0 ? nut_c.get() : nut_c1.get()) : nullptr);
        (void)coupler->coarse_to_fine(*q, alpha, *pop_f, *ct_f, 0, {}, nullptr, 0, wale ? nut_f.get() : nullptr, strain ? reg_f.get() : nullptr);
        q->finish();
    }
};

bool outermost(std::uint32_t x, std::uint32_t y) { return x == 0 || x == kFx - 1 || y == 0 || y == kFy - 1; }

}

TEST_CASE("the outermost ghost cells of a patch take half the eddy viscosity of the parent grid and the mark of the strain, no other cell does") {
    for (const float alpha : {0.0f, 0.5f}) {
        CAPTURE(alpha);
        Rig r(true, true, 9, kNx);
        r.prolong(true, true, alpha);
        const std::vector<float> nut = r.read(*r.nut_f, kFx * kFy), reg = r.read(*r.reg_f, 6 * kFx * kFy);
        double worst = 0.0;
        std::size_t wrong = 0;
        for (std::uint32_t y = 0; y < kFy; ++y)
            for (std::uint32_t x = 0; x < kFx; ++x) {
                const std::size_t i = x + kFx * y;
                const bool written = outermost(x, y) && x != 9;
                wrong += (nut[i] == kOld) == written;
                wrong += (reg[i] > 1.0e29f) != written;
                if (written) worst = std::max(worst, std::fabs(nut[i] / (0.5 * (1.0 + 2.0 * alpha) * eddy(kLoX + (x - 2.0) / 2 - 0.25, kLoY + (y - 2.0) / 2 - 0.25)) - 1.0));
            }
        CHECK(wrong == 0u);
        CHECK(worst < 1e-5);
    }
}

TEST_CASE("a steep eddy viscosity, whose interpolation goes below zero, gives no negative values in the outermost ghost cells") {
    Rig r(true, false, kFx, kNx);
    std::vector<float> nut(kNx * kNy, 0.01f);
    for (std::uint32_t y = 0; y < kNy; ++y) nut[kLoX + 3 + kNx * y] = 1.0f;
    r.nut_c = r.filled(nut);
    r.nut_c1 = r.filled(nut);
    r.prolong(true, false, 0.5f);
    const std::vector<float> got = r.read(*r.nut_f, kFx * kFy);
    float least = 1.0f, most = 0.0f;
    for (std::uint32_t x = 0; x < kFx; ++x) {
        least = std::min(least, got[x]);
        most = std::max(most, got[x]);
    }
    CHECK(least == 0.0f);   // 0.005 where the column is out of reach: exactly zero only through the limit
    CHECK(most > 0.2f);
}

TEST_CASE("mark_edge marks the fluid cells of the parent grid within two rows of the edge of the patch, no other cell") {
    Rig r(false, true, kFx, 5);
    (void)r.coupler->mark_edge(*r.q, *r.ct_c, *r.reg_c);
    const std::vector<float> reg = r.read(*r.reg_c, 6 * kNx * kNy);
    std::size_t wrong = 0, marked = 0;
    for (std::uint32_t y = 0; y < kNy; ++y)
        for (std::uint32_t x = 0; x < kNx; ++x) {
            const bool near = x >= kLoX - 2 && x < kLoX + 10 && y >= kLoY - 2 && y < kLoY + 9, inside = x >= kLoX + 2 && x < kLoX + 6 && y >= kLoY + 2 && y < kLoY + 5;
            wrong += (reg[x + kNx * y] > 1.0e29f) != (near && !inside && x != 5);
            marked += reg[x + kNx * y] > 1.0e29f;
        }
    CHECK(wrong == 0u);
    CHECK(marked == 12 * 11 - 4 * 3 - 11);
}
