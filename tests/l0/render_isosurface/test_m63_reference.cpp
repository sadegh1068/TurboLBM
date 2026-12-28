#include <filesystem>

#include "m6_3_common.hpp"
#include "m6_3_host.hpp"

using namespace turbolbm_m63;

namespace {

const U3 kShape{48, 40, 32};
constexpr double kExemptShare = 0.06;

std::filesystem::path out_dir() {
    const std::filesystem::path d = std::filesystem::current_path() / "test-output" / "m6_3_reference";
    std::error_code ec;
    std::filesystem::create_directories(d, ec);
    return d;
}

std::vector<HostTri> mesh_of(const Scene& sc, const std::vector<float>& f, bool substitute = true) { return host_mesh(sc.shape, {false, false, false}, f, sc.kind, kIso, substitute); }

double triangle_area(const HostTri& t) {
    const V3 p0{t.v[0], t.v[1], t.v[2]}, p1{t.v[3], t.v[4], t.v[5]}, p2{t.v[6], t.v[7], t.v[8]};
    return 0.5 * norm(cross(sub(p1, p0), sub(p2, p0)));
}

}

TEST_CASE("I2 reference analysis: the mesh of the plane lies on z = 15.37 and the analytic and the mesh references agree") {
    const Scene sc = empty_scene(kShape);
    const std::vector<HostTri> mesh = mesh_of(sc, field_plane(kShape));
    CHECK(mesh.size() == 2u * 47u * 39u);
    double worst_z = 0, area = 0;
    for (const HostTri& t : mesh) {
        for (int k = 0; k < 3; ++k) worst_z = std::max(worst_z, std::abs(static_cast<double>(t.v[3 * k + 2]) - 15.37));
        area += triangle_area(t);
    }
    CHECK_MESSAGE(worst_z <= 1e-5, "worst |z - 15.37| of a mesh vertex " << worst_z);
    CHECK(std::abs(area - 47.0 * 39.0) <= 1e-3);
    const rd::RasterScene rs = iso_raster();
    const RefImage by_mesh = reference_image(rs, mesh, kSurfaceColour);
    const RefImage by_plane = reference_plane(rs, kShape, 15.37, kSurfaceColour);
    write_frame_csv((out_dir() / "plane.csv").string(), nullptr, by_plane);
    const Verdict v = judge(frame_of_ref(by_mesh), by_plane, 1e-5, 1);
    MESSAGE("I2 reference: covered " << v.covered << " of " << v.pixels << ", exempt " << v.exempt << " (share " << v.exempt_share << "), mask " << v.mask_bad << ", worst depth " << v.worst_depth << ", colour " << v.worst_colour);
    CHECK(v.covered >= 3000);
    CHECK(v.sky_pixels >= 3000);
    CHECK(v.exempt_share <= kExemptShare);
    CHECK(v.mask_bad == 0);
    CHECK(v.depth_bad == 0);
    CHECK(v.colour_bad == 0);
}

TEST_CASE("I3 reference analysis: the mesh of the sphere is within 0.05 cells of r = 12.3, the silhouettes agree, the scene sees enough") {
    const Scene sc = empty_scene(kShape);
    const std::vector<HostTri> mesh = mesh_of(sc, field_sphere(kShape));
    double worst = 0;
    for (const HostTri& t : mesh)
        for (int k = 0; k < 3; ++k) {
            const double r = norm(sub(V3{t.v[3 * k], t.v[3 * k + 1], t.v[3 * k + 2]}, V3{kSphereC[0], kSphereC[1], kSphereC[2]}));
            worst = std::max(worst, std::abs(r - kSphereR));
        }
    MESSAGE("I3 reference: " << mesh.size() << " triangles, worst vertex distance from the sphere " << worst);
    CHECK(mesh.size() > 3000);
    CHECK_MESSAGE(worst <= 0.05, "the mesh itself leaves the sphere by " << worst << " cells: the depth threshold 0.05 cannot hold for any renderer");
    const rd::RasterScene rs = iso_raster();
    const RefImage ref = reference_image(rs, mesh, kSurfaceColour);
    const Basis64 b = camera_basis(rs);
    const V3 c{kSphereC[0], kSphereC[1], kSphereC[2]};
    std::size_t covered = 0, mask_diff = 0, inside1px = 0;
    double worst_depth_mesh = 0, worst_depth_front = 0;
    std::set<std::int32_t> hit;
    for (std::uint32_t j = 0; j < rs.camera.height; ++j)
        for (std::uint32_t i = 0; i < rs.camera.width; ++i) {
            const std::size_t k = static_cast<std::size_t>(j) * rs.camera.width + i;
            const V3 d = ray64(b, i, j);
            const V3 oc = sub(b.p, c);
            const double bq = dot(oc, d), cq = dot(oc, oc) - kSphereR * kSphereR, disc = bq * bq - cq;
            const bool analytic = disc >= 0;
            covered += ref.kind[k] == 1;
            if (!ref.exempt[k]) mask_diff += analytic != (ref.kind[k] == 1);
            if (analytic) {
                const double t = -bq - std::sqrt(disc);
                const double axis_dist = std::sqrt(std::max(0.0, dot(oc, oc) - bq * bq));
                const double px = 2.0 * b.h * std::max(t, 1.0) / rs.camera.height;
                if (kSphereR - axis_dist > px && ref.kind[k] == 1) {
                    ++inside1px;
                    worst_depth_mesh = std::max(worst_depth_mesh, std::abs(ref.depth[k] - t));
                    const V3 n = mul(sub(add(b.p, mul(d, t)), c), 1.0 / kSphereR);
                    if (-dot(d, n) >= 0.5) worst_depth_front = std::max(worst_depth_front, std::abs(ref.depth[k] - t));
                }
            }
            if (ref.tri[k] >= 0) hit.insert(ref.tri[k]);
        }
    write_frame_csv((out_dir() / "sphere.csv").string(), nullptr, ref);
    MESSAGE("I3 reference: covered " << covered << ", pixels more than 1 px inside the silhouette " << inside1px << ", silhouette mask differences " << mask_diff << ", worst mesh depth against the sphere " << worst_depth_mesh
                                     << " (where the ray meets the surface at 60 degrees or steeper: " << worst_depth_front << "), triangles hit " << hit.size());
    CHECK(covered >= 1500);
    CHECK(inside1px >= 1000);
    CHECK(hit.size() >= 1000);
    CHECK_MESSAGE(worst_depth_front <= 0.07, "the reference mesh differs from the analytic sphere by " << worst_depth_front << " cells in depth where the ray is not grazing");
    CHECK(worst_depth_mesh <= 0.11);
    CHECK_MESSAGE(static_cast<double>(mask_diff) <= 0.01 * static_cast<double>(covered), "analytic and mesh silhouette differ in " << mask_diff << " of " << covered << " covered pixels");
    const Verdict v = judge(frame_of_ref(ref), ref, 1e-9, 0);
    CHECK(v.exempt_share <= kExemptShare);
    CHECK(v.colours.size() >= 50);
    CHECK(v.colour_bad == 0);
    CHECK(v.mask_bad == 0);
}

TEST_CASE("reference analysis: the wall box and the sphere in one frame (substitute, occlusion)") {
    const Scene sc = wall_sphere_scene();
    const std::vector<float> field = wall_sphere_field(sc);
    const std::vector<HostTri> with = mesh_of(sc, field, true);
    const std::vector<HostTri> without = mesh_of(sc, field, false);
    std::size_t differs = with.size() != without.size() ? 1 : 0;
    for (std::size_t k = 0; k < std::min(with.size(), without.size()) && differs < 100; ++k) differs += with[k].v != without[k].v;
    MESSAGE("wall sphere: " << with.size() << " triangles with the wall substitute, " << without.size() << " without; differing triangles (at most 100 counted) " << differs);
    CHECK(differs >= 50);
    const rd::RasterScene rs = iso_raster();
    const RefImage ref = reference_image(rs, with, kSurfaceColour, wall_sphere_boxes());
    const RefImage open = reference_image(rs, with, kSurfaceColour);
    std::size_t occluded = 0, surf = 0, boxp = 0;
    for (std::size_t k = 0; k < ref.kind.size(); ++k) {
        occluded += (open.kind[k] == 1 && ref.kind[k] == 2 && !ref.exempt[k]);
        surf += ref.kind[k] == 1;
        boxp += ref.kind[k] == 2;
    }
    write_frame_csv((out_dir() / "wall_sphere.csv").string(), nullptr, ref);
    MESSAGE("wall sphere reference: surface pixels " << surf << ", box pixels " << boxp << ", sphere pixels hidden by the box " << occluded);
    CHECK(surf >= 800);
    CHECK(boxp >= 800);
    CHECK(occluded >= 800);
    const rd::Composite exact = frame_of_ref(ref);
    const Verdict a = judge(exact, open, 1e-5, 1);
    CHECK(a.depth_bad + a.colour_bad + a.mask_bad >= 200);
    const RefImage raw = reference_image(rs, mesh_of(sc, field, false), kSurfaceColour, wall_sphere_boxes());
    const Verdict b = judge(exact, raw, 1e-5, 1);
    CHECK(b.depth_bad + b.colour_bad + b.mask_bad >= 50);
    const Verdict v = judge(frame_of_ref(ref), ref, 1e-9, 0);
    CHECK(v.exempt_share <= kExemptShare);
    CHECK(v.mask_bad == 0);
}

TEST_CASE("I2 I3 reference control: the judge reports a moved depth key, a changed colour and a flipped mask bit") {
    const Scene sc = empty_scene(kShape);
    const rd::RasterScene rs = iso_raster();
    const RefImage ref = reference_image(rs, mesh_of(sc, field_sphere(kShape)), kSurfaceColour);
    const rd::Composite good = frame_of_ref(ref);
    const Verdict v0 = judge(good, ref, 1e-5, 1);
    CHECK(v0.depth_bad == 0);
    CHECK(v0.colour_bad == 0);
    CHECK(v0.mask_bad == 0);
    std::size_t cov = ref.kind.size(), sky = ref.kind.size();
    for (std::size_t k = 0; k < ref.kind.size(); ++k) {
        if (!ref.exempt[k] && ref.kind[k] == 1 && cov == ref.kind.size()) cov = k;
        if (!ref.exempt[k] && ref.kind[k] == 0 && sky == ref.kind.size()) sky = k;
    }
    REQUIRE(cov < ref.kind.size());
    REQUIRE(sky < ref.kind.size());
    rd::Composite f = good;
    f.depth[cov] = key_of_float(static_cast<float>(ref.depth[cov] * (1.0 + 2e-5)));
    CHECK(judge(f, ref, 1e-5, 1).depth_bad == 1);
    f = good;
    f.colour[cov] = (f.colour[cov] & 0xFFFFFF00u) | (((f.colour[cov] & 0xFF) + 2u) & 0xFFu);
    CHECK(judge(f, ref, 1e-5, 1).colour_bad == 1);
    f = good;
    f.depth[sky] = key_of_float(10.0f);
    CHECK(judge(f, ref, 1e-5, 1).mask_bad == 1);
}

TEST_CASE("reference analysis: the fields of the triangle test cover all 256 configurations and the ambiguous faces") {
    const std::array<bool, 3> open{false, false, false};
    std::array<std::uint32_t, 256> hist{};
    const Scene rsc = random_scene(kShape);
    const std::vector<HostTri> rmesh = host_mesh(kShape, open, field_random(kShape, 20261124), rsc.kind, kIso, true, &hist);
    std::size_t missing = 0;
    for (std::uint32_t h : hist) missing += h == 0;
    MESSAGE("random field: " << rmesh.size() << " triangles, configurations never met: " << missing);
    CHECK(missing == 0);
    const Scene sc = empty_scene(kShape);
    const std::vector<HostTri> smesh = host_mesh(kShape, open, field_saddle(kShape), sc.kind, kIso, true, &hist);
    std::size_t diag_cells = 0, cells = 0;
    for (unsigned cfg = 0; cfg < 256; ++cfg) {
        bool diag = false;
        for (int f = 0; f < 6; ++f) {
            const m63::FaceGeom& g = m63::faces()[static_cast<std::size_t>(f)];
            int nc = 0;
            for (int i = 0; i < 4; ++i) nc += ((cfg >> g.corner[i]) & 1u) != ((cfg >> g.corner[(i + 1) & 3]) & 1u);
            diag = diag || nc == 4;
        }
        cells += hist[cfg];
        if (diag) diag_cells += hist[cfg];
    }
    MESSAGE("saddle field: " << smesh.size() << " triangles in " << cells << " dual cells, " << diag_cells << " of them with an ambiguous face");
    CHECK(diag_cells >= 500);
    CHECK(smesh.size() >= 100000);
    const std::vector<HostTri> tmesh = host_mesh(kShape, open, field_tilted_plane(kShape), sc.kind, kIso, true);
    CHECK(tmesh.size() >= 3000);
}

TEST_CASE("I2 I3 reference control: the controls of the device tests hold on the references (plane moved by 0.01 cells, sphere at the isovalue 0.52)") {
    const Scene sc = empty_scene(kShape);
    const rd::RasterScene rs = iso_raster();
    const RefImage plane = reference_plane(rs, kShape, 15.37, kSurfaceColour);
    const RefImage moved = reference_plane(rs, kShape, 15.38, kSurfaceColour);
    const Verdict p = judge(frame_of_ref(plane), moved, 1e-5, 1);
    CHECK(p.depth_bad + p.mask_bad >= 500);
    const std::vector<float> field = field_sphere(kShape);
    const RefImage sphere = reference_image(rs, mesh_of(sc, field), kSurfaceColour);
    const RefImage shrunk = reference_image(rs, host_mesh(kShape, {false, false, false}, field, sc.kind, 0.52f), kSurfaceColour);
    const Verdict q = judge(frame_of_ref(sphere), shrunk, 1e-5, 1);
    CHECK(q.depth_bad + q.mask_bad >= 500);
}

TEST_CASE("reference analysis: the order of the wall substitute is visible in FP32 on the random scene") {
    const Scene sc = random_scene(kShape);
    const std::vector<float> field = field_random(kShape, 20261124);
    const std::array<bool, 3> open{false, false, false};
    const std::vector<HostTri> fwd = host_mesh(kShape, open, field, sc.kind, kIso, true);
    const std::vector<HostTri> rev = host_mesh(kShape, open, field, sc.kind, kIso, true, nullptr, false, true);
    REQUIRE(fwd.size() == rev.size());
    std::size_t wall_tris = 0, differ = 0;
    for (std::size_t k = 0; k < fwd.size(); ++k) {
        wall_tris += fwd[k].near_wall;
        differ += fwd[k].v != rev[k].v;
    }
    MESSAGE("random scene: " << wall_tris << " triangles in wall-adjacent dual cells, " << differ << " of them differ between the forward and the reverse sum");
    CHECK(wall_tris >= 20);
    CHECK(differ >= 1);
}
