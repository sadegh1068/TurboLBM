#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "base/error.hpp"
#include "l1_device.hpp"
#include "model/boundary_open/open_ref.hpp"
#include "model/gen_storage/f16c_soft.hpp"
#include "model/gen_storage/f16s_soft.hpp"
#include "model/gen_streaming/addressing.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"
#include "turbolbm/turbolbm.hpp"
#include "sim/api/impl.hpp"

namespace turbolbm_obc2 {

namespace ol = turbolbm;
namespace md = turbolbm::model;
namespace ob = turbolbm::model::open_bc;
namespace fs = std::filesystem;

inline const double kCs2 = 1.0 / 3.0;

template <class C>
inline bool set_open_members(C& c, double sigma, std::optional<double> length, double mach, std::optional<double> tangential_rate) {
    if constexpr (requires { c.sigma; c.length; c.mach; c.tangential_rate; }) {
        c.sigma = sigma;
        c.length = length;
        c.mach = mach;
        c.tangential_rate = tangential_rate;
        return true;
    } else {
        return false;
    }
}

inline ol::FaceCondition open_face(double sigma = 0.25, std::optional<double> length = std::nullopt, double mach = 0.0, double density = 1.0, std::optional<double> tangential_rate = std::nullopt) {
    ol::FaceCondition c;
    c.kind = "CharacteristicBoundary";
    c.density = density;
    if (!set_open_members(c, sigma, length, mach, tangential_rate))
        FAIL("interface missing: turbolbm::FaceCondition::sigma, length, mach, tangential_rate (include/turbolbm/turbolbm.hpp, OPEN-17)");
    return c;
}

inline ol::FaceCondition cond(const char* kind, std::array<double, 3> velocity = {0, 0, 0}, double density = 1.0) {
    ol::FaceCondition c;
    c.kind = kind;
    c.velocity = velocity;
    c.density = density;
    return c;
}

using Faces = std::vector<std::pair<std::string, ol::FaceCondition>>;
inline const char* const kFaceName[6] = {"x-", "x+", "y-", "y+", "z-", "z+"};

inline Faces open_faces(std::initializer_list<const char*> names, const ol::FaceCondition& c) {
    Faces f;
    for (const char* n : names) f.emplace_back(n, c);
    return f;
}
inline Faces twin_jet_faces(const ol::FaceCondition& c) { return open_faces({"x-", "x+", "y-", "y+"}, c); }
inline Faces six_faces(const ol::FaceCondition& c) { return open_faces({"x-", "x+", "y-", "y+", "z-", "z+"}, c); }

struct Box {
    std::array<std::uint32_t, 3> shape{24, 16, 8};
    std::string lattice = "D3Q19";
    std::string storage = "f32";
    std::string streaming;
    double tau0 = 0.6;
    std::optional<double> viscosity;
    double smagorinsky = 0.0;
    Faces faces;
    std::string rho = "";
    std::string u = "";
    std::map<std::string, double> constants;
    std::function<void(ol::Simulation&)> extra;
};

inline ol::Options options_of(const Box& b) {
    turbolbm::backend::test_cache_root();
    ol::Options o;
    o.shape = b.shape;
    o.lattice = b.lattice;
    o.collision.kind = "SRT";
    o.collision.viscosity = b.viscosity ? *b.viscosity : (b.tau0 - 0.5) / 3.0;
    o.storage = b.storage;
    o.devices = "cpu";
    o.streaming = b.streaming;
    return o;
}

inline ol::Simulation make(const Box& b) {
    ol::Simulation sim(options_of(b));
    if (b.smagorinsky > 0.0) sim.add_subgrid("smagorinsky", b.smagorinsky);
    for (const auto& f : b.faces) sim.boundary(f.first, f.second);
    if (b.extra) b.extra(sim);
    if (!b.rho.empty()) sim.init("rho", b.rho, b.constants);
    if (!b.u.empty()) sim.init("u", b.u, b.constants);
    return sim;
}

struct Field {
    std::array<std::uint32_t, 3> shape{};
    std::uint32_t comps = 1;
    std::vector<float> v;
    std::size_t cells() const { return static_cast<std::size_t>(shape[0]) * shape[1] * shape[2]; }
    std::size_t at(std::uint32_t c, std::uint32_t i, std::uint32_t j, std::uint32_t k) const { return c * cells() + i + static_cast<std::size_t>(shape[0]) * (j + static_cast<std::size_t>(shape[1]) * k); }
    float operator()(std::uint32_t c, std::uint32_t i, std::uint32_t j, std::uint32_t k) const { return v[at(c, i, j, k)]; }
};

inline Field read_field(ol::Simulation& sim, const std::string& name) {
    const ol::FieldArray a = sim.field_host(name);
    REQUIRE(a.bytes.size() == sizeof(float) * a.shape[0] * a.shape[1] * a.shape[2] * a.components);
    Field f;
    f.shape = a.shape;
    f.comps = a.components;
    f.v.resize(a.bytes.size() / sizeof(float));
    std::memcpy(f.v.data(), a.bytes.data(), a.bytes.size());
    return f;
}

inline std::uint32_t bits(float f) { return std::bit_cast<std::uint32_t>(f); }
inline std::uint64_t bits(double f) { return std::bit_cast<std::uint64_t>(f); }

struct Raw {
    md::BlockGeometry g;
    const turbolbm::Lattice* lat = nullptr;
    std::uint64_t step = 0;
    unsigned parity = 0;
    md::Elem storage = md::Elem::f32;
    std::size_t elem_bytes = 4;
    std::vector<std::byte> f;
    std::vector<float> incoming;
    std::uint64_t N = 0;

    float elem(std::uint64_t a) const {
        if (elem_bytes == 4) {
            float x;
            std::memcpy(&x, f.data() + a * 4, 4);
            return x;
        }
        std::uint16_t h;
        std::memcpy(&h, f.data() + a * 2, 2);
        return std::bit_cast<float>(storage == md::Elem::f16s ? md::f16s_soft_decode(h) : md::f16c_soft_decode(h));
    }
    float in(int k, std::uint64_t n) const { return incoming[static_cast<std::size_t>(k) * N + n]; }
};

inline Raw read_raw(ol::Simulation& sim, const std::string& storage, bool two_array = false) {
    sim.finalize();
    auto& impl = ol::SimulationTestAccess::impl(sim);
    const std::vector<turbolbm::sim::RawState> states = impl.engine->raw_states();
    REQUIRE(states.size() == 1u);
    const turbolbm::sim::RawState& st = states[0];
    Raw r;
    r.step = st.step;
    r.g = impl.engine->registry().block();
    r.lat = &turbolbm::lattice([&]() -> std::string { std::string l = impl.opt.lattice; for (char& c : l) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c))); return l; }());
    r.storage = storage == "f16s" ? md::Elem::f16s : storage == "f16c" ? md::Elem::f16c : md::Elem::f32;
    r.elem_bytes = r.storage == md::Elem::f32 ? 4 : 2;
    bool found = false;
    for (const auto& p : st.parity)
        if (p.first == "f") {
            r.parity = p.second;
            found = true;
        }
    REQUIRE(found);
    for (const auto& f : st.fields)
        if (f.first == "f") r.f = f.second;
    REQUIRE(!r.f.empty());
    r.N = r.g.cells_padded();
    const int q = r.lat->q;
    r.incoming.assign(static_cast<std::size_t>(q) * r.N, 0.0f);
    for (std::uint64_t n = 0; n < r.N; ++n)
        for (int k = 0; k < q; ++k) {
            std::uint64_t a;
            if (!two_array) a = md::load_address(r.g, *r.lat, n, k, r.parity);
            else a = (r.parity ? static_cast<std::uint64_t>(q) * r.N : 0ull) + static_cast<std::uint64_t>(k) * r.N + md::neighbour_index(r.g, *r.lat, n, r.lat->opp[static_cast<std::size_t>(k)]);
            REQUIRE(a * r.elem_bytes + r.elem_bytes <= r.f.size());
            r.incoming[static_cast<std::size_t>(k) * r.N + n] = r.elem(a);
        }
    return r;
}

struct Mom {
    double rho = 1.0, u[3] = {0, 0, 0};
};
inline Mom moments_in(const Raw& r, std::uint64_t n) {
    Mom m;
    double j[3] = {0, 0, 0};
    double s = 0.0;
    for (int k = 0; k < r.lat->q; ++k) {
        const double g = r.in(k, n);
        s += g;
        for (int a = 0; a < 3; ++a) j[a] += r.lat->c[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)] * g;
    }
    m.rho = 1.0 + s;
    for (int a = 0; a < 3; ++a) m.u[a] = j[a] / m.rho;
    return m;
}

inline std::uint64_t cell_index(const std::array<std::uint32_t, 3>& shape, std::uint32_t i, std::uint32_t j, std::uint32_t k) { return i + static_cast<std::uint64_t>(shape[0]) * (j + static_cast<std::uint64_t>(shape[1]) * k); }

inline std::size_t nonzero_slots(const Raw& r) {
    std::size_t n = 0;
    const std::size_t total = r.f.size() / r.elem_bytes;
    for (std::size_t a = 0; a < total; ++a)
        if (r.elem(a) != 0.0f) ++n;
    return n;
}

struct Planes {
    bool lo[3] = {false, false, false}, hi[3] = {false, false, false};
    bool open(int a) const { return lo[a] || hi[a]; }
};
inline Planes planes_of(const Faces& faces) {
    Planes p;
    for (const auto& f : faces) {
        if (f.second.kind != "CharacteristicBoundary") continue;
        for (int a = 0; a < 3; ++a) {
            if (f.first == kFaceName[2 * a]) p.lo[a] = true;
            if (f.first == kFaceName[2 * a + 1]) p.hi[a] = true;
        }
    }
    return p;
}
inline const ob::Face kFace[6] = {ob::Face::xm, ob::Face::xp, ob::Face::ym, ob::Face::yp, ob::Face::zm, ob::Face::zp};

inline std::vector<int> faces_of_cell(const Planes& p, const std::array<std::uint32_t, 3>& shape, std::array<std::uint32_t, 3> c) {
    std::vector<int> v;
    for (int a = 0; a < 3; ++a) {
        if (p.lo[a] && c[static_cast<std::size_t>(a)] == 0u) v.push_back(2 * a);
        if (p.hi[a] && c[static_cast<std::size_t>(a)] + 1u == shape[static_cast<std::size_t>(a)]) v.push_back(2 * a + 1);
    }
    return v;
}

inline fs::path out_dir(const std::string& test) {
    const fs::path p = fs::current_path() / "test-output" / test;
    std::error_code ec;
    fs::create_directories(p, ec);
    return p;
}

class Csv {
public:
    Csv(const fs::path& p, const std::string& header) : out_(p, std::ios::binary) {
        REQUIRE_MESSAGE(out_.good(), "cannot write " << p.string());
        out_ << header << "\n";
    }
    template <class... A>
    void row(A... a) {
        bool first = true;
        ((out_ << (first ? "" : ",") << a, first = false), ...);
        out_ << "\n";
    }

private:
    std::ofstream out_;
};

inline std::uint32_t crc32_of(const std::vector<std::uint8_t>& d) {
    static std::uint32_t table[256];
    static bool init = false;
    if (!init) {
        for (std::uint32_t n = 0; n < 256; ++n) {
            std::uint32_t c = n;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[n] = c;
        }
        init = true;
    }
    std::uint32_t c = 0xFFFFFFFFu;
    for (const std::uint8_t b : d) c = table[(c ^ b) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

struct NpzArray {
    std::string name;
    std::vector<std::uint64_t> shape;
    std::vector<float> f32;
    std::vector<std::uint8_t> u8;
};

inline void write_npz(const fs::path& path, const std::vector<NpzArray>& arrays) {
    std::vector<std::uint8_t> out;
    struct Entry {
        std::string name;
        std::uint32_t crc, size, offset;
    };
    std::vector<Entry> entries;
    const auto put16 = [&](std::vector<std::uint8_t>& v, std::uint32_t x) { v.push_back(x & 0xFF); v.push_back((x >> 8) & 0xFF); };
    const auto put32 = [&](std::vector<std::uint8_t>& v, std::uint32_t x) { put16(v, x & 0xFFFF); put16(v, x >> 16); };
    for (const NpzArray& a : arrays) {
        std::string shape = "(";
        for (std::size_t i = 0; i < a.shape.size(); ++i) shape += std::to_string(a.shape[i]) + (a.shape.size() == 1 || i + 1 < a.shape.size() ? "," : "");
        shape += ")";
        std::string dict = std::string("{'descr': '") + (a.f32.empty() ? "|u1" : "<f4") + "', 'fortran_order': False, 'shape': " + shape + ", }";
        while ((10 + dict.size() + 1) % 64 != 0) dict += ' ';
        dict += '\n';
        std::vector<std::uint8_t> npy = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
        put16(npy, static_cast<std::uint32_t>(dict.size()));
        npy.insert(npy.end(), dict.begin(), dict.end());
        if (!a.f32.empty()) {
            const std::uint8_t* p = reinterpret_cast<const std::uint8_t*>(a.f32.data());
            npy.insert(npy.end(), p, p + a.f32.size() * 4);
        } else {
            npy.insert(npy.end(), a.u8.begin(), a.u8.end());
        }
        Entry e{a.name + ".npy", crc32_of(npy), static_cast<std::uint32_t>(npy.size()), static_cast<std::uint32_t>(out.size())};
        put32(out, 0x04034b50u);
        put16(out, 20);
        put16(out, 0);
        put16(out, 0);
        put16(out, 0);
        put16(out, 0x21);
        put32(out, e.crc);
        put32(out, e.size);
        put32(out, e.size);
        put16(out, static_cast<std::uint32_t>(e.name.size()));
        put16(out, 0);
        out.insert(out.end(), e.name.begin(), e.name.end());
        out.insert(out.end(), npy.begin(), npy.end());
        entries.push_back(e);
    }
    const std::uint32_t cd_start = static_cast<std::uint32_t>(out.size());
    for (const Entry& e : entries) {
        put32(out, 0x02014b50u);
        put16(out, 20);
        put16(out, 20);
        put16(out, 0);
        put16(out, 0);
        put16(out, 0);
        put16(out, 0x21);
        put32(out, e.crc);
        put32(out, e.size);
        put32(out, e.size);
        put16(out, static_cast<std::uint32_t>(e.name.size()));
        put16(out, 0);
        put16(out, 0);
        put16(out, 0);
        put16(out, 0);
        put32(out, 0);
        put32(out, e.offset);
        out.insert(out.end(), e.name.begin(), e.name.end());
    }
    const std::uint32_t cd_size = static_cast<std::uint32_t>(out.size()) - cd_start;
    put32(out, 0x06054b50u);
    put16(out, 0);
    put16(out, 0);
    put16(out, static_cast<std::uint32_t>(entries.size()));
    put16(out, static_cast<std::uint32_t>(entries.size()));
    put32(out, cd_size);
    put32(out, cd_start);
    put16(out, 0);
    std::ofstream f(path, std::ios::binary);
    REQUIRE_MESSAGE(f.good(), "cannot write " << path.string());
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
}

inline const char* const kWavesRho = "1 + 0.01*sin(2*pi*x/8)*cos(2*pi*y/8)";
inline const char* const kWavesU = "0.05 + 0.05*cos(2*pi*y/8), 0.05*sin(2*pi*x/8), 0";

}
