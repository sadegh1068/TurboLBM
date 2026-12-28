#pragma once

#include <hdf5.h>
#include <toml++/toml.hpp>

#include <map>
#include <set>

#include "../../l0/image_output/m6_6b_iface.hpp"
#include "m59_rig.hpp"

namespace turbolbm_m66b {

namespace ol = turbolbm;
using Shape = std::array<std::uint32_t, 3>;

inline fs::path out(const std::string& name) {
    turbolbm_api::out_dir("m6_6b_" + name);
    fs::path p = fs::current_path() / "test-output" / "m6_6b" / name;
    std::error_code ec;
    fs::remove_all(p, ec);
    fs::create_directories(p);
    return p;
}

inline turbolbm_m59::World drop(Shape blocks = {1, 1, 1}) {
    turbolbm_m59::World w;
    w.blocks = blocks;
    return w;
}
inline ol::Options drop_options(const turbolbm_m59::World& w) {
    ol::Options o = turbolbm_m59::options_of(w);
    o.health = false;
    return o;
}
inline ol::Simulation drop_sim(const turbolbm_m59::World& w) {
    ol::Simulation s(drop_options(w));
    turbolbm_m59::declare(s, w);
    return s;
}

#if M66B_HAVE_DECL
inline ol::Simulation drop_with_images(const turbolbm_m59::World& w, const std::vector<ol::Images>& outs, const fs::path& ckpt_root = {}) {
    ol::Simulation s = drop_sim(w);
    for (const ol::Images& i : outs) declare_images(s, i);
    if (!ckpt_root.empty()) s.checkpoint(ckpt_root, 1000000);
    return s;
}

inline ol::Simulation plain_sim() {
    ol::Options o = turbolbm_api::opts({16, 12, 12}, "D3Q19", 0.1);
    o.health = false;
    ol::Thermal t;
    t.tau = 0.8;
    o.thermal = t;
    o.particles.push_back(ol::Particles{});
    ol::Simulation s(o);
    for (const char* f : {"x-", "x+", "y-", "y+", "z-", "z+"}) s.boundary(f, turbolbm_api::fc_periodic());
    return s;
}
#endif

inline toml::table manifest(const fs::path& root) {
    const fs::path p = root / "run_manifest.toml";
    REQUIRE_MESSAGE(fs::exists(p), "missing " << p.string());
    return toml::parse_file(p.string());
}
inline std::string manifest_str(const toml::table& t, std::string_view path) { return t.at_path(path).value_or(std::string("<absent>")); }
inline bool manifest_has(const toml::table& t, std::string_view path) { return static_cast<bool>(t.at_path(path)); }

inline std::vector<std::uint8_t> read_bytes(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
inline std::map<std::string, std::vector<std::uint8_t>> files_of(const fs::path& dir) {
    std::map<std::string, std::vector<std::uint8_t>> m;
    if (!fs::exists(dir)) return m;
    for (const auto& e : fs::directory_iterator(dir))
        if (e.is_regular_file()) m[e.path().filename().string()] = read_bytes(e.path());
    return m;
}
inline std::set<std::string> names_of(const fs::path& dir) {
    std::set<std::string> s;
    for (const auto& kv : files_of(dir)) s.insert(kv.first);
    return s;
}

struct Datasets {
    std::map<std::string, std::vector<std::byte>> data;
};
inline herr_t collect_cb(hid_t obj, const char* name, const H5O_info2_t* info, void* op) {
    auto* d = static_cast<Datasets*>(op);
    if (info->type != H5O_TYPE_DATASET) return 0;
    const hid_t ds = H5Dopen2(obj, name, H5P_DEFAULT);
    const hid_t sp = H5Dget_space(ds), ty = H5Dget_type(ds);
    const hssize_t n = H5Sget_simple_extent_npoints(sp);
    std::vector<std::byte> b(static_cast<std::size_t>(n) * H5Tget_size(ty));
    if (!b.empty()) H5Dread(ds, ty, H5S_ALL, H5S_ALL, H5P_DEFAULT, b.data());
    d->data[name] = std::move(b);
    H5Tclose(ty);
    H5Sclose(sp);
    H5Dclose(ds);
    return 0;
}
inline Datasets datasets(const fs::path& file) {
    Datasets d;
    const hid_t f = H5Fopen(file.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE_MESSAGE(f >= 0, file.string());
    H5Ovisit3(f, H5_INDEX_NAME, H5_ITER_NATIVE, collect_cb, &d, H5O_INFO_BASIC);
    H5Fclose(f);
    return d;
}

struct OwnedCtx {
    Datasets* out;
    std::array<std::uint32_t, 3> pad, owned, padded;
};
inline herr_t collect_owned_cb(hid_t obj, const char* name, const H5O_info2_t* info, void* op) {
    auto* c = static_cast<OwnedCtx*>(op);
    if (info->type != H5O_TYPE_DATASET) return 0;
    const hid_t ds = H5Dopen2(obj, name, H5P_DEFAULT);
    const hid_t sp = H5Dget_space(ds), ty = H5Dget_type(ds);
    const std::size_t es = H5Tget_size(ty);
    const int rank = H5Sget_simple_extent_ndims(sp);
    std::vector<hsize_t> dims(static_cast<std::size_t>(rank));
    H5Sget_simple_extent_dims(sp, dims.data(), nullptr);
    const hssize_t n = H5Sget_simple_extent_npoints(sp);
    std::vector<std::byte> all(static_cast<std::size_t>(n) * es);
    if (!all.empty()) H5Dread(ds, ty, H5S_ALL, H5S_ALL, H5P_DEFAULT, all.data());
    if (rank == 4 && dims[1] == c->padded[2] && dims[2] == c->padded[1] && dims[3] == c->padded[0]) {
        std::vector<std::byte> own;
        for (hsize_t k = 0; k < dims[0]; ++k)
            for (std::uint32_t z = c->pad[2]; z < c->pad[2] + c->owned[2]; ++z)
                for (std::uint32_t y = c->pad[1]; y < c->pad[1] + c->owned[1]; ++y) {
                    const std::size_t at = ((static_cast<std::size_t>(k) * dims[1] + z) * dims[2] + y) * dims[3] + c->pad[0];
                    own.insert(own.end(), all.begin() + static_cast<std::ptrdiff_t>(at * es), all.begin() + static_cast<std::ptrdiff_t>((at + c->owned[0]) * es));
                }
        c->out->data[name] = std::move(own);
    } else {
        c->out->data[name] = std::move(all);
    }
    H5Tclose(ty);
    H5Sclose(sp);
    H5Dclose(ds);
    return 0;
}
inline Datasets owned_datasets(const fs::path& file) {
    Datasets d;
    const hid_t f = H5Fopen(file.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE_MESSAGE(f >= 0, file.string());
    const auto attr3 = [&](const char* n) {
        std::array<std::uint32_t, 3> v{};
        const hid_t a = H5Aopen(f, n, H5P_DEFAULT);
        REQUIRE_MESSAGE(a >= 0, "attribute " << n);
        H5Aread(a, H5T_NATIVE_UINT32, v.data());
        H5Aclose(a);
        return v;
    };
    OwnedCtx c{&d, attr3("pad"), attr3("owned"), attr3("padded")};
    H5Ovisit3(f, H5_INDEX_NAME, H5_ITER_NATIVE, collect_owned_cb, &c, H5O_INFO_BASIC);
    H5Fclose(f);
    return d;
}

struct State {
    std::uint64_t t = 0;
    std::map<std::string, std::vector<std::byte>> fields;
};
inline State state_of(ol::Simulation& s) {
    State k;
    k.t = s.time();
    for (const char* f : {"fill_level", "mass", "excess_mass", "rho", "u"}) k.fields[f] = s.field_host(f).bytes;
    return k;
}
inline bool same_state(const State& a, const State& b, const std::string& what) {
    bool ok = a.t == b.t;
    CHECK_MESSAGE(a.t == b.t, what << ": step " << a.t << " vs " << b.t);
    for (const auto& kv : a.fields) {
        const bool eq = turbolbm_api::same_bytes(kv.second, b.fields.at(kv.first));
        CHECK_MESSAGE(eq, what << ": field " << kv.first << " differs in " << turbolbm_api::count_diff(kv.second, b.fields.at(kv.first)) << " bytes, first at " << turbolbm_api::first_diff(kv.second, b.fields.at(kv.first)));
        ok = ok && eq;
    }
    return ok;
}

}
