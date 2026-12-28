#include "m6_4b_iface.hpp"

namespace {

using V3 = std::array<double, 3>;
constexpr double kIndex = 1.333;
constexpr std::size_t kHits = 200000;
constexpr double kRTol = 7e-05;

double dot3(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V3 cross3(const V3& a, const V3& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
double len3(const V3& a) { return std::sqrt(dot3(a, a)); }
V3 to_d(const float* a) { return {static_cast<double>(a[0]), static_cast<double>(a[1]), static_cast<double>(a[2])}; }

struct Hit {
    std::array<float, 3> d, n;
};
struct Out {
    std::array<float, 3> on{}, t{}, refl{};
    float c = 0, R = 0;
    int inside = 0, refracted = 0;
};

struct Truth {
    bool inside = false, exempt = false, tir = false;
    double c = 0, k = 0, sin1 = 0, n1 = 1, n2 = 1, R = 0;
    V3 refl{};
};

Truth truth_of(const Hit& h) {
    const V3 d = to_d(h.d.data()), n = to_d(h.n.data());
    Truth t;
    const double c0 = -dot3(d, n);
    t.inside = c0 < 0.0;
    t.c = std::fabs(c0);
    t.n1 = t.inside ? kIndex : 1.0;
    t.n2 = t.inside ? 1.0 : kIndex;
    const double eta = t.n1 / t.n2;
    t.k = 1.0 - eta * eta * (1.0 - t.c * t.c);
    t.tir = t.k <= 0.0;
    t.sin1 = len3(cross3(d, n)) / (len3(d) * len3(n));
    const double r0 = std::pow((t.n1 - t.n2) / (t.n1 + t.n2), 2.0);
    const double cosv = t.inside ? std::sqrt(std::max(t.k, 0.0)) : t.c;
    t.R = t.tir ? 1.0 : r0 + (1.0 - r0) * std::pow(1.0 - cosv, 5.0);
    const double s = t.inside ? -1.0 : 1.0;
    for (int k = 0; k < 3; ++k) t.refl[static_cast<std::size_t>(k)] = d[static_cast<std::size_t>(k)] + 2.0 * t.c * s * n[static_cast<std::size_t>(k)];
    t.exempt = t.c < 1e-6 || (t.inside && std::fabs(t.k) < 2e-4);
    return t;
}

struct Verdict {
    std::size_t nonfinite = 0, wrong_side = 0, snell_bad = 0, len_bad = 0, tir_bad = 0, flag_bad = 0, refl_bad = 0, r_bad = 0;
    std::size_t inside = 0, tir = 0, exempt = 0;
    double worst_snell = 0, worst_r = 0;
};

Verdict judge(const std::vector<Hit>& hits, const std::vector<Out>& out, bool judge_flags) {
    Verdict v;
    for (std::size_t i = 0; i < hits.size(); ++i) {
        const Truth tr = truth_of(hits[i]);
        const Out& o = out[i];
        bool finite = std::isfinite(o.R) && std::isfinite(o.c);
        for (int k = 0; k < 3; ++k) finite = finite && std::isfinite(o.refl[static_cast<std::size_t>(k)]) && std::isfinite(o.on[static_cast<std::size_t>(k)]) && (!o.refracted || std::isfinite(o.t[static_cast<std::size_t>(k)]));
        v.nonfinite += !finite;
        v.inside += tr.inside;
        v.tir += tr.inside && tr.tir;
        if (tr.exempt) {
            ++v.exempt;
            continue;
        }
        if (!finite) continue;
        const bool want_tir = tr.inside && tr.sin1 > 1.0 / kIndex;
        v.tir_bad += (!o.refracted) != want_tir;
        if (judge_flags) v.flag_bad += (o.inside != 0) != tr.inside;
        if (o.refracted && !want_tir) {
            const V3 t = to_d(o.t.data()), n = to_d(hits[i].n.data());
            const double tn = dot3(t, n);
            v.wrong_side += tr.inside ? (tn < -1e-6) : (tn > 1e-6);
            const double sin2 = len3(cross3(t, n)) / (len3(t) * len3(n));
            const double res = std::fabs(tr.n1 * tr.sin1 - tr.n2 * sin2);
            v.worst_snell = std::max(v.worst_snell, res);
            v.snell_bad += res > 2e-5;
            v.len_bad += std::fabs(len3(t) - 1.0) > 1e-5;
        }
        if (judge_flags) {
            double w = 0;
            for (int k = 0; k < 3; ++k) w = std::max(w, std::fabs(static_cast<double>(o.refl[static_cast<std::size_t>(k)]) - tr.refl[static_cast<std::size_t>(k)]));
            v.refl_bad += w > 1e-5;
            const double dr = std::fabs(static_cast<double>(o.R) - tr.R);
            v.worst_r = std::max(v.worst_r, dr);
            v.r_bad += dr > kRTol;
        }
    }
    return v;
}

std::vector<Hit> random_hits() {
    m64b::Rng rng(1333);
    std::vector<Hit> hits(kHits);
    for (Hit& h : hits) {
        h.d = m64a::unit_f(rng.normal(), rng.normal(), rng.normal());
        h.n = m64a::unit_f(rng.normal(), rng.normal(), rng.normal());
    }
    return hits;
}

Out no_flip(const Hit& h) {
    Out o;
    const float c = -(h.d[0] * h.n[0] + h.d[1] * h.n[1] + h.d[2] * h.n[2]);
    const float eta = 1.0f / 1.333f;
    const float k = 1.0f - eta * eta * (1.0f - c * c);
    o.c = c;
    o.on = h.n;
    o.refracted = k > 0.0f;
    const float sk = o.refracted ? std::sqrt(k) : 0.0f;
    for (std::size_t j = 0; j < 3; ++j) {
        o.t[j] = o.refracted ? eta * h.d[j] + (eta * c - sk) * h.n[j] : 0.0f;
        o.refl[j] = h.d[j] + 2.0f * c * h.n[j];
    }
    o.R = 0.0f;
    return o;
}

}

TEST_CASE("optics: 200 000 random hits in FP32: finite, refracted rays on the far side, Snell residual at most 2e-5, total internal reflection exactly beyond the critical angle; control: without the flip no total internal reflection occurs") {
    const std::vector<Hit> hits = random_hits();
    {
        std::vector<Out> bad(hits.size());
        for (std::size_t i = 0; i < hits.size(); ++i) bad[i] = no_flip(hits[i]);
        const Verdict c = judge(hits, bad, false);
        MESSAGE("control without the flip: " << c.inside << " hits from inside, " << c.tir << " beyond the critical angle; wrong-side refracted rays " << c.wrong_side << ", total internal reflection missed " << c.tir_bad << ", exempt " << c.exempt);
        REQUIRE_MESSAGE(c.inside >= 90000, "only " << c.inside << " of " << hits.size() << " hits are from inside");
        REQUIRE_MESSAGE(c.tir >= 50000, "only " << c.tir << " hits from inside are beyond the critical angle");
        REQUIRE_MESSAGE(c.exempt < 100, c.exempt << " hits are exempt");
        CHECK_MESSAGE(c.wrong_side >= 25000, "the judge sees only " << c.wrong_side << " refracted rays sent back into the liquid by the control: the check is too weak");
        CHECK_MESSAGE(c.tir_bad >= 50000, "the judge sees only " << c.tir_bad << " missed total internal reflections in the control: the check is too weak");
    }
    M64B_NEED(M64B_HAVE_OPTICS, "src/render/ray/optics.h (optics_hit, Optics)");
#if M64B_HAVE_OPTICS
    std::vector<Out> got(hits.size());
    for (std::size_t i = 0; i < hits.size(); ++i) {
        turbolbm::render::ray::Optics o{};
        turbolbm::render::ray::optics_hit(hits[i].d.data(), hits[i].n.data(), 1.333f, &o);
        Out& g = got[i];
        for (std::size_t k = 0; k < 3; ++k) {
            g.on[k] = o.n[k];
            g.t[k] = o.t[k];
            g.refl[k] = o.refl[k];
        }
        g.c = o.c;
        g.R = o.R;
        g.inside = o.inside;
        g.refracted = o.refracted;
    }
    const Verdict v = judge(hits, got, true);
    MESSAGE("optics: " << v.inside << " hits from inside, " << v.tir << " beyond the critical angle, " << v.exempt << " exempt; worst Snell residual " << v.worst_snell << ", worst R difference " << v.worst_r);
    CHECK_MESSAGE(v.nonfinite == 0, v.nonfinite << " hits give a non-finite value");
    CHECK_MESSAGE(v.wrong_side == 0, v.wrong_side << " refracted rays are not on the far side of the surface");
    CHECK_MESSAGE(v.snell_bad == 0, v.snell_bad << " hits have a Snell residual above 2e-5 (worst " << v.worst_snell << ")");
    CHECK_MESSAGE(v.len_bad == 0, v.len_bad << " refracted directions are not of unit length within 1e-5");
    CHECK_MESSAGE(v.tir_bad == 0, v.tir_bad << " hits disagree with total internal reflection exactly where sin(theta_1) > 1/1.333");
    CHECK_MESSAGE(v.flag_bad == 0, v.flag_bad << " hits have the wrong orientation flag");
    CHECK_MESSAGE(v.refl_bad == 0, v.refl_bad << " reflected directions differ from d + 2 c n by more than 1e-5");
    CHECK_MESSAGE(v.r_bad == 0, v.r_bad << " Schlick reflectivities differ from the float64 value by more than " << kRTol << " (worst " << v.worst_r << ")");
#endif
}
