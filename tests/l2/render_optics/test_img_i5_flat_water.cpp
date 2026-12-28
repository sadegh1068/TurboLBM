#include "m6_4b_rig.hpp"

namespace {

using namespace turbolbm_m64b;
using turbolbm_m62::V3;

constexpr int kLsb = 1;
constexpr double kExemptShare = 0.007;

#if M62_HAVE_ENGINE

struct RefPixel {
    bool hit = false, exempt = false, near_face = false;
    V3 rgb{0, 0, 0};
    std::uint32_t packed = 0;
    double R = 0;
};

struct Lattice {
    U3 shape;
    const std::vector<float>& f;
    bool inside(int i, int j, int k) const { return i >= 0 && j >= 0 && k >= 0 && i < static_cast<int>(shape[0]) && j < static_cast<int>(shape[1]) && k < static_cast<int>(shape[2]); }
    double at(int i, int j, int k) const { return static_cast<double>(f[static_cast<std::size_t>(i) + static_cast<std::size_t>(shape[0]) * (static_cast<std::size_t>(j) + static_cast<std::size_t>(shape[1]) * static_cast<std::size_t>(k))]); }
};

V3 gradient_ref(const Lattice& L, const V3& x) {
    int c[3];
    for (int a = 0; a < 3; ++a) c[a] = std::min(std::max(static_cast<int>(std::floor(x[static_cast<std::size_t>(a)])), 0), static_cast<int>(L.shape[static_cast<std::size_t>(a)]) - 2);
    double s = 0.0;
    for (int e = 0; e < 2; ++e)
        for (int b = 0; b < 2; ++b)
            for (int a = 0; a < 2; ++a) s += L.at(c[0] + a, c[1] + b, c[2] + e);
    s /= 8.0;
    auto val = [&](int i, int j, int k) { return L.inside(i, j, k) ? L.at(i, j, k) : s; };
    const double fr[3] = {x[0] - c[0], x[1] - c[1], x[2] - c[2]};
    V3 g{0, 0, 0};
    for (int e = 0; e < 2; ++e)
        for (int b = 0; b < 2; ++b)
            for (int a = 0; a < 2; ++a) {
                const int i = c[0] + a, j = c[1] + b, k = c[2] + e;
                const double w = (a ? fr[0] : 1.0 - fr[0]) * (b ? fr[1] : 1.0 - fr[1]) * (e ? fr[2] : 1.0 - fr[2]);
                g[0] += w * -(val(i + 1, j, k) - val(i - 1, j, k)) / 2.0;
                g[1] += w * -(val(i, j + 1, k) - val(i, j - 1, k)) / 2.0;
                g[2] += w * -(val(i, j, k + 1) - val(i, j, k - 1)) / 2.0;
            }
    return g;
}

V3 sky_ref(const rd::RasterScene& rs, const V3& d) {
    const double g = 0.5 * (1.0 + d[2]);
    V3 c;
    for (std::size_t k = 0; k < 3; ++k) c[k] = static_cast<double>(rs.sky.nadir[k]) + g * (static_cast<double>(rs.sky.zenith[k]) - static_cast<double>(rs.sky.nadir[k]));
    return c;
}

std::vector<RefPixel> reference(const rd::RasterScene& rs, const U3& shape, const std::vector<float>& field, double index, bool reflect) {
    using namespace turbolbm_m62;
    const Basis64 b = camera_basis(rs);
    const Lattice L{shape, field};
    std::vector<RefPixel> out(static_cast<std::size_t>(rs.camera.width) * rs.camera.height);
    const double z0 = 15.37;
    const double r0 = std::pow((1.0 - index) / (1.0 + index), 2.0);
    for (std::uint32_t j = 0; j < rs.camera.height; ++j)
        for (std::uint32_t i = 0; i < rs.camera.width; ++i) {
            RefPixel& px = out[static_cast<std::size_t>(j) * rs.camera.width + i];
            const V3 d = ray64(b, i, j);
            const double t_start = b.n / dot(d, b.f);
            V3 col = sky_ref(rs, d);
            if (d[2] < 0.0) {
                const double t = (z0 - b.p[2]) / d[2];
                const V3 x{b.p[0] + t * d[0], b.p[1] + t * d[1], z0};
                if (t > t_start && x[0] >= 0.0 && x[0] <= static_cast<double>(shape[0] - 1) && x[1] >= 0.0 && x[1] <= static_cast<double>(shape[1] - 1)) {
                    px.hit = true;
                    const double fx = x[0] - std::floor(x[0]), fy = x[1] - std::floor(x[1]);
                    px.exempt = std::min(fx, 1.0 - fx) < 1e-3 || std::min(fy, 1.0 - fy) < 1e-3 || std::fabs(fx - fy) < 2e-3 || std::fabs(fx + fy - 1.0) < 2e-3;
                    px.near_face = x[0] < 1.0 || x[0] > static_cast<double>(shape[0] - 2) || x[1] < 1.0 || x[1] > static_cast<double>(shape[1] - 2);
                    V3 g = gradient_ref(L, x);
                    V3 n = {0, 0, 1};
                    const double g2 = dot(g, g);
                    if (g2 > std::ldexp(1.0, -20)) n = mul(g, 1.0 / std::sqrt(g2));
                    else n = mul(d, -1.0);
                    const double c = -dot(d, n);
                    const double eta = 1.0 / index;
                    const double k = 1.0 - eta * eta * (1.0 - c * c);
                    const V3 refl = add(d, mul(n, 2.0 * c));
                    const V3 trans = add(mul(d, eta), mul(n, eta * c - std::sqrt(k)));
                    px.R = r0 + (1.0 - r0) * std::pow(1.0 - c, 5.0);
                    const double w = reflect ? px.R : 0.0;
                    const V3 a = sky_ref(rs, refl), t2 = sky_ref(rs, trans);
                    for (std::size_t q = 0; q < 3; ++q) col[q] = w * a[q] + (1.0 - w) * t2[q];
                }
            }
            px.rgb = col;
            px.packed = pack64(col);
        }
    return out;
}

struct Judged {
    std::size_t compared = 0, bad = 0, mask_bad = 0, exempt = 0, hits = 0;
    int worst = 0;
};
int worst_channel(std::uint32_t a, std::uint32_t b) {
    int w = 0;
    for (int k = 0; k < 3; ++k) w = std::max(w, std::abs(static_cast<int>((a >> (8 * k)) & 255u) - static_cast<int>((b >> (8 * k)) & 255u)));
    return w;
}
Judged judge_frame_i5(const rd::Composite& f, const std::vector<RefPixel>& ref) {
    Judged j;
    for (std::size_t k = 0; k < ref.size(); ++k) {
        j.hits += ref[k].hit;
        if (ref[k].exempt) {
            ++j.exempt;
            continue;
        }
        j.mask_bad += ref[k].hit != (f.depth[k] != 0xFFFFFFFFu);
        if (!ref[k].hit) continue;
        ++j.compared;
        const int w = worst_channel(f.colour[k], ref[k].packed);
        j.worst = std::max(j.worst, w);
        j.bad += w > kLsb;
    }
    return j;
}

#endif

}

TEST_CASE("I5 flat water: the raytraced frame of the plane of I2 at depth 1 agrees with the float64 Schlick mixing of the sky along the reflected and the internal direction within 1 LSB; control: another index and no reflection are seen") {
#if M62_HAVE_ENGINE
    const U3 shape{48, 40, 32};
    const Scene sc = empty_scene(shape);
    const std::vector<float> field = field_plane(shape);
    const rd::RasterScene rs = iso_raster();

    const std::vector<RefPixel> ref = reference(rs, shape, field, 1.333, true);
    std::size_t hits = 0, exempt = 0, near_face = 0;
    double rmin = 1.0, rmax = 0.0;
    int range = 0;
    {
        int lo[3] = {255, 255, 255}, hi[3] = {0, 0, 0};
        for (const RefPixel& p : ref) {
            if (!p.hit) continue;
            ++hits;
            exempt += p.exempt;
            near_face += p.near_face;
            rmin = std::min(rmin, p.R);
            rmax = std::max(rmax, p.R);
            for (int k = 0; k < 3; ++k) {
                const int v = static_cast<int>((p.packed >> (8 * k)) & 255u);
                lo[k] = std::min(lo[k], v);
                hi[k] = std::max(hi[k], v);
            }
        }
        for (int k = 0; k < 3; ++k) range = std::max(range, hi[k] - lo[k]);
    }
    MESSAGE("I5 reference: " << hits << " of " << ref.size() << " pixels hit the plane, " << exempt << " exempt, " << near_face << " within one cell of a face; Schlick R from " << rmin << " to " << rmax << "; largest channel range " << range << " LSB");
    {
        rd::Composite img;
        img.w = rs.camera.width;
        img.h = rs.camera.height;
        img.colour.resize(ref.size());
        img.depth.assign(ref.size(), 0xFFFFFFFFu);
        for (std::size_t k = 0; k < ref.size(); ++k) img.colour[k] = ref[k].packed;
        write_frame_png(output_dir("img_i5_flat_water") / "reference.png", img);
    }
    REQUIRE_MESSAGE(hits >= 4000, "the reference of I5 has only " << hits << " hit pixels");
    REQUIRE_MESSAGE(static_cast<double>(exempt) <= kExemptShare * static_cast<double>(ref.size()), exempt << " pixels are exempt, above " << 100.0 * kExemptShare << " % of the frame");
    REQUIRE_MESSAGE(rmax - rmin >= 0.05, "the reflectivity of the hit pixels spans only " << rmin << " .. " << rmax);
    REQUIRE_MESSAGE(range >= 20, "the colours of the reference vary by only " << range << " LSB");
    REQUIRE_MESSAGE(near_face >= 20, "only " << near_face << " hit pixels lie within one cell of a face: the tilted normals are not exercised");

    const RayRun dev = run_shaded_frame(sc, field, {1, 1, 1}, rs, kIso, 1, 1.333f);
    const Judged j = judge_frame_i5(dev.frame, ref);
    {
        std::ofstream csv(output_dir("img_i5_flat_water") / "i5.csv");
        csv << "i,j,ref_hit,ref_r,ref_g,ref_b,dev_hit,dev_r,dev_g,dev_b,exempt,diff_lsb\n";
        for (std::size_t k = 0; k < ref.size(); ++k) {
            const std::uint32_t pr = ref[k].packed, pd = dev.frame.colour[k];
            csv << k % dev.frame.w << "," << k / dev.frame.w << "," << ref[k].hit << "," << (pr & 255u) << "," << ((pr >> 8) & 255u) << "," << ((pr >> 16) & 255u) << "," << (dev.frame.depth[k] != 0xFFFFFFFFu) << "," << (pd & 255u) << ","
                << ((pd >> 8) & 255u) << "," << ((pd >> 16) & 255u) << "," << int(ref[k].exempt) << "," << worst_channel(pr, pd) << "\n";
        }
        write_frame_png(output_dir("img_i5_flat_water") / "device.png", dev.frame);
    }
    MESSAGE("I5: " << j.compared << " hit pixels compared, " << j.bad << " above " << kLsb << " LSB (worst " << j.worst << "), hit mask differs in " << j.mask_bad << " non-exempt pixels, " << j.exempt << " exempt");
    CHECK_MESSAGE(covered_pixels(dev.frame) >= 4000, "the rays hit only " << covered_pixels(dev.frame) << " pixels");
    CHECK_MESSAGE(j.mask_bad == 0, j.mask_bad << " non-exempt pixels differ in the hit mask");
    CHECK_MESSAGE(j.bad == 0, j.bad << " of " << j.compared << " hit pixels differ from the float64 colour by more than " << kLsb << " LSB per channel (worst " << j.worst << ")");

    const Judged c1 = judge_frame_i5(dev.frame, reference(rs, shape, field, 1.2, true));
    const Judged c2 = judge_frame_i5(dev.frame, reference(rs, shape, field, 1.333, false));
    MESSAGE("I5 control: index 1.2: " << c1.bad << " pixels above " << kLsb << " LSB (worst " << c1.worst << "); no reflection: " << c2.bad << " (worst " << c2.worst << ")");
    CHECK_MESSAGE(c1.bad >= 1000, "the comparison does not see another refractive index (" << c1.bad << " pixels above the threshold): the control is too weak");
    CHECK_MESSAGE(c2.bad >= 100, "the comparison does not see a missing reflected term (" << c2.bad << " pixels above the threshold): the control is too weak");
#else
    M62_NEED_ENGINE();
#endif
}
