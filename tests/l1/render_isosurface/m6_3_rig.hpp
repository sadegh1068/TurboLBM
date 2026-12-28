#pragma once

#include <map>

#include "render/mc/mc_ownership.hpp"

#include "../../l0/render_isosurface/m6_3_host.hpp"
#include "../../l0/render_isosurface/m6_3_iface.hpp"
#include "../render_walls/m6_2_rig.hpp"

namespace turbolbm_m63 {

#if M62_HAVE_ENGINE

using Cuts = std::array<std::vector<std::uint32_t>, 3>;

inline std::unique_ptr<sa::Engine> make_iso_engine(const Scene& sc, const std::vector<float>& iso, const U3& blocks, const std::array<bool, 3>& periodic = {false, false, false}, bool halo_requests = true,
                                                   const Cuts* cuts = nullptr) {
    be::Device* dev = &be::test_device();
    md::ModelConfig cfg = turbolbm_m61b::plain_config(sc.shape);
    if (halo_requests) M61B_NEED_HALO_REQUESTS(cfg);
    std::unique_ptr<sa::Engine> eng;
    if (cuts != nullptr) {
        turbolbm::sim::BlockGroupConfig g;
        g.partition.global = cfg.block.owned;
        g.partition.cuts = *cuts;
        g.partition.periodic = periodic;
        g.partition.devices = 1;
        g.model = cfg;
        eng = sa::make_group_engine(std::span<be::Device* const>(&dev, 1), turbolbm_m61b::modules(), std::move(g));
    } else {
        eng = sa::make_engine(blocks, periodic, std::span<be::Device* const>(&dev, 1), turbolbm_m61b::modules(), cfg, turbolbm::sim::DriverOptions{});
    }
    const md::BitGroup* kind = eng->celltypes().find("kind");
    REQUIRE(kind != nullptr);
    const std::size_t width = md::elem_bytes(eng->celltypes().elem());
    std::uint32_t code[5];
    for (int k = 0; k < 5; ++k) code[k] = kind->code(kind_name(static_cast<Kind>(k)));
    std::vector<std::byte> ct(sc.cells() * width, std::byte{0});
    for (std::size_t i = 0; i < sc.cells(); ++i) std::memcpy(&ct[i * width], &code[sc.kind[i]], width);
    const std::vector<float> rho(sc.cells(), 1.0f), u(3 * sc.cells(), 0.0f);
    REQUIRE(iso.size() == sc.cells());
    eng->upload_initial("celltype", ct);
    eng->upload_initial("rho", turbolbm_m61b::bytes_of(rho));
    eng->upload_initial("u", turbolbm_m61b::bytes_of(u));
    eng->upload_initial("iso", turbolbm_m61b::bytes_of(iso));
    eng->setup();
    return eng;
}

struct IsoRun {
    rd::Composite frame;
    std::vector<std::vector<TriRec>> records;
    std::vector<BlockBox> blocks;
};

inline IsoRun render_iso(sa::Engine& eng, const rd::RasterScene& rs, const std::string& iso_field, bool want_records) {
    sa::ProbeFrameOptions opt;
    opt.width = rs.camera.width;
    opt.height = rs.camera.height;
    opt.every = 1;
    opt.iso_field = iso_field;
    set_raster(opt, rs);
    sa::ImageOutputs out(eng, opt);
    IsoRun r;
    r.frame = composite_of(out);
    if (want_records) r.records = iso_records(out);
    for (const auto& p : eng.partition()) r.blocks.push_back({p.offset, p.owned});
    return r;
}

inline IsoRun run_iso_scene(const Scene& sc, const std::vector<float>& iso, const U3& blocks, rd::RasterScene rs, float isovalue, bool want_records, const std::array<bool, 3>& periodic = {false, false, false}, const Cuts* cuts = nullptr) {
    enable_iso(rs, isovalue, kSurfaceColour, want_records);
    std::unique_ptr<sa::Engine> eng = make_iso_engine(sc, iso, blocks, periodic, true, cuts);
    return render_iso(*eng, rs, "iso", want_records);
}

struct TriCompare {
    std::size_t host = 0, device = 0, missing = 0, extra = 0, duplicates = 0, vertex_bad = 0, exact_checked = 0, wall_checked = 0;
};
inline TriCompare compare_triangles(const std::vector<HostTri>& host, const std::vector<std::vector<TriRec>>& device) {
    TriCompare c;
    std::map<std::pair<std::uint32_t, std::uint32_t>, const TriRec*> dev;
    for (const auto& blk : device)
        for (const TriRec& t : blk) {
            ++c.device;
            if (!dev.emplace(std::make_pair(t.cell, t.index), &t).second) ++c.duplicates;
        }
    std::set<std::pair<std::uint32_t, std::uint32_t>> seen;
    for (const HostTri& h : host) {
        ++c.host;
        const auto key = std::make_pair(h.cell, h.index);
        seen.insert(key);
        const auto it = dev.find(key);
        if (it == dev.end()) { ++c.missing; continue; }
        const TriRec& d = *it->second;
        ++(h.near_wall ? c.wall_checked : c.exact_checked);
        bool same = true;
        for (int k = 0; k < 9; ++k) same = same && std::memcmp(&h.v[static_cast<std::size_t>(k)], &d.v[static_cast<std::size_t>(k)], 4) == 0;
        c.vertex_bad += !same;
    }
    for (const auto& kv : dev)
        if (!seen.count(kv.first)) ++c.extra;
    return c;
}

inline std::string blocks_label(const U3& b) { return std::to_string(b[0]) + "x" + std::to_string(b[1]) + "x" + std::to_string(b[2]); }

inline std::size_t frames_differ(const rd::Composite& a, const rd::Composite& b) {
    REQUIRE(a.colour.size() == b.colour.size());
    std::size_t n = 0;
    for (std::size_t k = 0; k < a.colour.size(); ++k) n += (a.colour[k] != b.colour[k] || a.depth[k] != b.depth[k]);
    return n;
}

inline void write_frame_outputs(const std::string& test, const std::string& name, const rd::Composite& f, const RefImage& ref) {
    const std::filesystem::path dir = output_dir(test);
    write_frame_csv((dir / (name + ".csv")).string(), &f, ref);
    write_frame_png(dir / (name + ".png"), f);
}

inline std::size_t bad_keys(const rd::Composite& f, const rd::RasterScene& rs) { return bad_depth_keys(f, rs.camera.near_distance); }

#endif

}
