#include "sim/io/checkpoint/checkpoint.hpp"

#include <hdf5.h>

#include <toml++/toml.hpp>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <variant>
#include <system_error>
#include <utility>

#include "base/error.hpp"
#include "base/util.hpp"
#include "model/modules/registry.hpp"
#include "sim/io/checkpoint/config_toml.hpp"
#include "sim/lagrangian/particle_set.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace turbolbm::sim::ckpt {

namespace {

namespace fs = std::filesystem;
using model::Elem;
using model::FieldKind;
using model::FieldSpec;
using model::Persistence;

static_assert(std::endian::native == std::endian::little, "checkpoint datasets are written from the raw bytes of a little-endian host");

constexpr const char* kFormat = "turbolbm-checkpoint";
constexpr std::int32_t kVersion = 4;   // 1: one grid, 2: with refined patches, 4: with adaptive tiles; 3 is not used

std::int32_t version_of(const Meta& meta) { return meta.patches.empty() ? 1 : meta.adaptive ? 4 : 2; }
std::string patch_file(std::uint32_t index) { return "patch_" + std::to_string(index) + ".h5"; }

[[noreturn]] void fail(ErrorKind kind, const std::string& message) { throw Error(kind, message); }
[[noreturn]] void refuse(const std::string& message) { fail(ErrorKind::InvalidArgument, "IO-19: " + message); }
[[noreturn]] void io_read(const std::string& message) { fail(ErrorKind::Io, "IO-19: " + message); }

void quiet() {
    static const bool once = (H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr), true);
    (void)once;
}

class Hid {
public:
    Hid() = default;
    Hid(hid_t id, herr_t (*close)(hid_t), const std::string& what, ErrorKind kind) : id_(id), close_(close) {
        if (id < 0) fail(kind, what);
    }
    ~Hid() {
        if (id_ >= 0) close_(id_);
    }
    Hid(Hid&& o) noexcept : id_(o.id_), close_(o.close_) { o.id_ = -1; }
    Hid& operator=(Hid&& o) noexcept {
        if (this != &o) {
            if (id_ >= 0) close_(id_);
            id_ = o.id_;
            close_ = o.close_;
            o.id_ = -1;
        }
        return *this;
    }
    Hid(const Hid&) = delete;
    Hid& operator=(const Hid&) = delete;
    hid_t get() const { return id_; }
    void close(const std::string& what) {
        if (id_ < 0) return;
        const herr_t r = close_(id_);
        id_ = -1;
        if (r < 0) fail(ErrorKind::Io, what);
    }

private:
    hid_t id_ = -1;
    herr_t (*close_)(hid_t) = nullptr;
};

Hid file_h(hid_t id, const std::string& what, ErrorKind k) { return Hid(id, &H5Fclose, what, k); }
Hid group_h(hid_t id, const std::string& what, ErrorKind k) { return Hid(id, &H5Gclose, what, k); }
Hid dset_h(hid_t id, const std::string& what, ErrorKind k) { return Hid(id, &H5Dclose, what, k); }
Hid space_h(hid_t id, const std::string& what, ErrorKind k) { return Hid(id, &H5Sclose, what, k); }
Hid type_h(hid_t id, const std::string& what, ErrorKind k) { return Hid(id, &H5Tclose, what, k); }
Hid attr_h(hid_t id, const std::string& what, ErrorKind k) { return Hid(id, &H5Aclose, what, k); }

void put_attr(hid_t obj, const char* name, hid_t type, int rank, const hsize_t* dims, const void* data, const std::string& ctx) {
    const std::string what = "IO-22: cannot write the attribute '" + std::string(name) + "' of " + ctx;
    const Hid space = rank == 0 ? space_h(H5Screate(H5S_SCALAR), what, ErrorKind::Io) : space_h(H5Screate_simple(rank, dims, nullptr), what, ErrorKind::Io);
    const Hid a = attr_h(H5Acreate2(obj, name, type, space.get(), H5P_DEFAULT, H5P_DEFAULT), what, ErrorKind::Io);
    if (H5Awrite(a.get(), type, data) < 0) fail(ErrorKind::Io, what);
}

void put_string(hid_t obj, const char* name, const std::string& s, const std::string& ctx) {
    const std::string what = "IO-22: cannot write the attribute '" + std::string(name) + "' of " + ctx;
    const Hid t = type_h(H5Tcopy(H5T_C_S1), what, ErrorKind::Io);
    if (H5Tset_size(t.get(), s.size() + 1) < 0 || H5Tset_strpad(t.get(), H5T_STR_NULLTERM) < 0) fail(ErrorKind::Io, what);
    put_attr(obj, name, t.get(), 0, nullptr, s.c_str(), ctx);
}

void put_u32x3(hid_t obj, const char* name, const std::array<std::uint32_t, 3>& v, const std::string& ctx) {
    const hsize_t dims = 3;
    put_attr(obj, name, H5T_STD_U32LE, 1, &dims, v.data(), ctx);
}

bool has_attr(hid_t obj, const char* name) { return H5Aexists(obj, name) > 0; }

Hid open_attr(hid_t obj, const char* name, const std::string& ctx) {
    if (!has_attr(obj, name)) io_read(ctx + " misses the attribute '" + name + "'");
    return attr_h(H5Aopen(obj, name, H5P_DEFAULT), "IO-19: cannot open the attribute '" + std::string(name) + "' of " + ctx, ErrorKind::Io);
}

std::string get_string(hid_t obj, const char* name, const std::string& ctx) {
    const Hid a = open_attr(obj, name, ctx);
    const std::string what = "IO-19: cannot read the attribute '" + std::string(name) + "' of " + ctx;
    const Hid t = type_h(H5Aget_type(a.get()), what, ErrorKind::Io);
    if (H5Tget_class(t.get()) != H5T_STRING) io_read("the attribute '" + std::string(name) + "' of " + ctx + " is not a string");
    if (H5Tis_variable_str(t.get()) > 0) {
        const Hid mt = type_h(H5Tcopy(H5T_C_S1), what, ErrorKind::Io);
        H5Tset_size(mt.get(), H5T_VARIABLE);
        const Hid sp = space_h(H5Aget_space(a.get()), what, ErrorKind::Io);
        char* p = nullptr;
        if (H5Aread(a.get(), mt.get(), &p) < 0) fail(ErrorKind::Io, what);
        std::string out = p != nullptr ? p : "";
        H5Treclaim(mt.get(), sp.get(), H5P_DEFAULT, &p);
        return out;
    }
    const std::size_t n = H5Tget_size(t.get());
    std::vector<char> buf(n + 1, '\0');
    if (H5Aread(a.get(), t.get(), buf.data()) < 0) fail(ErrorKind::Io, what);
    return std::string(buf.data(), std::min(n, std::strlen(buf.data())));
}

template <class T>
T get_scalar(hid_t obj, const char* name, hid_t mem, const std::string& ctx) {
    const Hid a = open_attr(obj, name, ctx);
    const std::string what = "IO-19: cannot read the attribute '" + std::string(name) + "' of " + ctx;
    const Hid sp = space_h(H5Aget_space(a.get()), what, ErrorKind::Io);
    if (H5Sget_simple_extent_npoints(sp.get()) != 1) io_read("the attribute '" + std::string(name) + "' of " + ctx + " is not a scalar");
    T v{};
    if (H5Aread(a.get(), mem, &v) < 0) fail(ErrorKind::Io, what);
    return v;
}

std::array<std::uint32_t, 3> get_u32x3(hid_t obj, const char* name, const std::string& ctx) {
    const Hid a = open_attr(obj, name, ctx);
    const std::string what = "IO-19: cannot read the attribute '" + std::string(name) + "' of " + ctx;
    const Hid sp = space_h(H5Aget_space(a.get()), what, ErrorKind::Io);
    if (H5Sget_simple_extent_npoints(sp.get()) != 3) io_read("the attribute '" + std::string(name) + "' of " + ctx + " does not have 3 entries");
    std::array<std::uint32_t, 3> v{};
    if (H5Aread(a.get(), H5T_NATIVE_UINT32, v.data()) < 0) fail(ErrorKind::Io, what);
    return v;
}

std::string_view kind_name(FieldKind k) {
    switch (k) {
        case FieldKind::scalar: return "scalar";
        case FieldKind::vector: return "vector";
        case FieldKind::ddf: return "ddf";
        case FieldKind::sparse: return "sparse";
        case FieldKind::lagrangian: return "lagrangian";
    }
    return "?";
}

hid_t file_type(Elem e) {
    switch (e) {
        case Elem::f32: return H5T_IEEE_F32LE;
        case Elem::f64: return H5T_IEEE_F64LE;
        case Elem::f16s:
        case Elem::f16c:
        case Elem::u16: return H5T_STD_U16LE;
        case Elem::u8: return H5T_STD_U8LE;
        case Elem::u32: return H5T_STD_U32LE;
        case Elem::i32: return H5T_STD_I32LE;
        case Elem::i64: return H5T_STD_I64LE;
        case Elem::u64: return H5T_STD_U64LE;
    }
    return H5T_STD_U8LE;
}

std::string ckpt_name(std::uint64_t step) {
    char b[32];
    std::snprintf(b, sizeof b, "ckpt_%012llu", static_cast<unsigned long long>(step));
    return b;
}

std::optional<std::uint64_t> ckpt_step(const std::string& name) {
    if (name.size() != 17 || name.compare(0, 5, "ckpt_") != 0) return std::nullopt;
    std::uint64_t v = 0;
    for (std::size_t i = 5; i < 17; ++i) {
        if (name[i] < '0' || name[i] > '9') return std::nullopt;
        v = v * 10 + static_cast<std::uint64_t>(name[i] - '0');
    }
    return v;
}

std::string name_of(const fs::path& p) { return utf8(p.filename()); }

bool is_temporary(const fs::path& name) { return utf8(name).rfind(".tmp", 0) == 0; }

bool is_ours(const std::string& name) {
    for (const char* prefix : {".tmp_replaced_", ".tmp_"}) {
        const std::size_t n = std::strlen(prefix);
        if (name.compare(0, n, prefix) == 0) return ckpt_step(name.substr(n)).has_value();
    }
    return false;
}

void flush_to_disk(const fs::path& file) {
    const std::string what = "IO-22: cannot flush " + utf8(file) + " to disk";
#ifdef _WIN32
    const HANDLE h = CreateFileW(file.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) fail(ErrorKind::Io, what);
    const BOOL ok = FlushFileBuffers(h);
    CloseHandle(h);
    if (!ok) fail(ErrorKind::Io, what);
#else
    const int fd = ::open(file.c_str(), O_RDONLY);
    if (fd < 0) fail(ErrorKind::Io, what);
    const int r = ::fsync(fd);
    ::close(fd);
    if (r != 0) fail(ErrorKind::Io, what);
#endif
}

std::string join_lines(const std::vector<std::string>& v) {
    std::string s;
    for (std::size_t i = 0; i < v.size(); ++i) s += (i ? "\n" : "") + v[i];
    return s;
}

std::vector<std::string> split_lines(const std::string& s) {
    std::vector<std::string> v;
    if (s.empty()) return v;
    std::size_t from = 0;
    for (;;) {
        const std::size_t at = s.find('\n', from);
        v.push_back(s.substr(from, at == std::string::npos ? std::string::npos : at - from));
        if (at == std::string::npos) break;
        from = at + 1;
    }
    return v;
}

model::BlockGeometry geometry_of(const BlockPlace& p) { return model::BlockGeometry{p.owned, p.split, p.halo}; }
std::array<std::uint32_t, 3> padded_of(const BlockPlace& p) { return p.halo == 0 ? p.owned : geometry_of(p).padded(); }   // a level without tiles has the extent 0, which no block has

void write_dataset(Hid& out, hid_t loc, const std::string& name, hid_t type, std::span<const hsize_t> dims, std::span<const std::byte> bytes) {
    const std::string what = "IO-22: cannot write the dataset '" + name + "'";
    const Hid space = space_h(H5Screate_simple(static_cast<int>(dims.size()), dims.data(), nullptr), what, ErrorKind::Io);
    Hid ds = dset_h(H5Dcreate2(loc, name.c_str(), type, space.get(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), what, ErrorKind::Io);
    if (!bytes.empty() && H5Dwrite(ds.get(), type, H5S_ALL, H5S_ALL, H5P_DEFAULT, bytes.data()) < 0) fail(ErrorKind::Io, what);
    out = std::move(ds);
}

void write_block_file(const fs::path& file, std::uint32_t block, const BlockPlace& place, std::uint64_t step, const RawState& st, const model::FieldRegistry& reg, std::int32_t version, const PatchMeta* tiles = nullptr) {
    const std::string ctx = "block file " + name_of(file);
    const std::string what = "IO-22: cannot create " + ctx;
    const Hid fapl = Hid(H5Pcreate(H5P_FILE_ACCESS), &H5Pclose, what, ErrorKind::Io);
    if (H5Pset_fclose_degree(fapl.get(), H5F_CLOSE_SEMI) < 0) fail(ErrorKind::Io, what);
    Hid f = file_h(H5Fcreate(utf8(file).c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, fapl.get()), what, ErrorKind::Io);
    const model::BlockGeometry geo = geometry_of(place);
    const std::array<std::uint32_t, 3> padded = padded_of(place);
    if (st.brick[0] != 0 || st.plain_order) fail(ErrorKind::Internal, "IO-22: a checkpoint of a block of bricks: the file has the cells in the plain order");

    put_string(f.get(), "format", kFormat, ctx);
    put_attr(f.get(), "format_version", H5T_STD_I32LE, 0, nullptr, &version, ctx);
    put_attr(f.get(), "block", H5T_STD_U32LE, 0, nullptr, &block, ctx);
    put_attr(f.get(), "step", H5T_STD_U64LE, 0, nullptr, &step, ctx);
    put_u32x3(f.get(), "owned", place.owned, ctx);
    put_u32x3(f.get(), "offset", place.offset, ctx);
    put_u32x3(f.get(), "padded", padded, ctx);
    put_u32x3(f.get(), "pad", geo.pad(), ctx);
    std::vector<std::string> order;
    for (const auto& fl : st.fields) order.push_back(fl.first);
    put_string(f.get(), "field_order", join_lines(order), ctx);
    put_string(f.get(), "prepared", join_lines(st.prepared), ctx);

    Hid fields = group_h(H5Gcreate2(f.get(), "/fields", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), what, ErrorKind::Io);
    for (const auto& [name, bytes] : st.fields) {
        const FieldSpec* spec = reg.find(name);
        if (spec == nullptr) fail(ErrorKind::InvalidArgument, "IO-22: the state holds the field '" + name + "', which the registry does not know");
        const std::string fctx = "field '" + name + "'";
        const std::size_t eb = model::elem_bytes(spec->elem);
        std::vector<hsize_t> dims;
        std::uint64_t want = 0;
        if (spec->kind == FieldKind::sparse || spec->kind == FieldKind::lagrangian) {
            const std::uint64_t per_entry = static_cast<std::uint64_t>(spec->components) * eb;
            if (per_entry == 0 || bytes.size() % per_entry != 0) fail(ErrorKind::InvalidArgument, "IO-22: " + fctx + " holds " + std::to_string(bytes.size()) + " bytes, not a whole number of entries of " + std::to_string(per_entry) + " bytes");
            dims = {spec->components, bytes.size() / per_entry};
            want = bytes.size();
        } else {
            dims = {static_cast<hsize_t>(spec->copies) * spec->components, padded[2], padded[1], padded[0]};
            want = dims[0] * dims[1] * dims[2] * dims[3] * eb;
        }
        if (bytes.size() != want) fail(ErrorKind::InvalidArgument, "IO-22: " + fctx + " holds " + std::to_string(bytes.size()) + " bytes, the layout needs " + std::to_string(want));
        Hid ds;
        write_dataset(ds, fields.get(), name, file_type(spec->elem), dims, bytes);
        put_string(ds.get(), "element", std::string(elem_name(spec->elem)), fctx);
        put_string(ds.get(), "kind", std::string(kind_name(spec->kind)), fctx);
        put_attr(ds.get(), "components", H5T_STD_U32LE, 0, nullptr, &spec->components, fctx);
        put_attr(ds.get(), "copies", H5T_STD_U32LE, 0, nullptr, &spec->copies, fctx);
        if (spec->kind == FieldKind::ddf) {
            const auto p = std::find_if(st.parity.begin(), st.parity.end(), [&](const auto& x) { return x.first == name; });
            if (p == st.parity.end()) fail(ErrorKind::InvalidArgument, "IO-22: the state has no parity for the population field '" + name + "'");
            put_attr(ds.get(), "parity", H5T_STD_U8LE, 0, nullptr, &p->second, fctx);
        }
        if (spec->persistence == Persistence::derived) {
            const auto v = std::find_if(st.valid.begin(), st.valid.end(), [&](const auto& x) { return x.first == name; });
            const std::int64_t t = v != st.valid.end() && v->second ? static_cast<std::int64_t>(*v->second) : -1;
            put_attr(ds.get(), "valid_time", H5T_STD_I64LE, 0, nullptr, &t, fctx);
        }
        ds.close("IO-22: cannot close the dataset '" + name + "' of " + ctx);
    }
    fields.close("IO-22: cannot close /fields of " + ctx);

    Hid lists = group_h(H5Gcreate2(f.get(), "/user_lists", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), what, ErrorKind::Io);
    for (const UserListState& u : st.user_lists) {
        const hsize_t dims = u.cells.size();
        Hid ds;
        write_dataset(ds, lists.get(), u.field, H5T_STD_U64LE, std::span<const hsize_t>(&dims, 1), std::as_bytes(std::span<const std::uint64_t>(u.cells)));
        ds.close("IO-22: cannot close the user list '" + u.field + "' of " + ctx);
    }
    lists.close("IO-22: cannot close /user_lists of " + ctx);
    if (st.particles) {
        const std::vector<std::uint8_t> image = lagrangian::serialise(*st.particles);
        const hsize_t dims = image.size();
        Hid ds;
        write_dataset(ds, f.get(), "particles", H5T_STD_U8LE, std::span<const hsize_t>(&dims, 1), std::as_bytes(std::span<const std::uint8_t>(image)));
        ds.close("IO-22: cannot close the particle record of " + ctx);
    }
    if (tiles != nullptr) {
        const hsize_t n = tiles->wall_tiles.size(), bytes = tiles->wall_words.size();
        Hid ids, words;
        write_dataset(ids, f.get(), "wall_tiles", H5T_STD_U32LE, std::span<const hsize_t>(&n, 1), std::as_bytes(std::span<const std::uint32_t>(tiles->wall_tiles)));
        ids.close("IO-22: cannot close the wall tiles of " + ctx);
        write_dataset(words, f.get(), "wall_words", H5T_STD_U8LE, std::span<const hsize_t>(&bytes, 1), tiles->wall_words);
        words.close("IO-22: cannot close the wall cell types of " + ctx);
    }
    if (H5Fflush(f.get(), H5F_SCOPE_LOCAL) < 0) fail(ErrorKind::Io, "IO-22: cannot flush " + ctx);
    f.close("IO-22: cannot close " + ctx);
}

std::string section(const std::string& name, const std::string& body, const std::string& what) {
    toml::table parsed;
    try {
        parsed = toml::parse(body);
    } catch (const toml::parse_error& e) {
        fail(ErrorKind::InvalidArgument, "IO-19: " + what + " is not valid TOML: " + std::string(e.description()));
    }
    if (parsed.empty()) return "[" + name + "]\n\n";
    toml::table root;
    root.insert(name, std::move(parsed));
    std::ostringstream o;
    o << root << "\n";
    return o.str();
}

std::string manifest_text(const Meta& meta) {
    std::string o = "[checkpoint]\nformat = " + quote_toml(kFormat) + "\nformat_version = " + std::to_string(version_of(meta)) + "\ncode_version = " + quote_toml(meta.code_version) + "\nstep = " + std::to_string(meta.step) +
                    "\nblocks = " + std::to_string(meta.partition.size()) + (meta.patches.empty() ? std::string() : "\npatches = " + std::to_string(meta.patches.size())) + "\nfiles = [";
    for (std::size_t b = 0; b < meta.partition.size(); ++b) o += (b ? ", " : "") + quote_toml("block_" + std::to_string(b) + ".h5");
    for (const PatchMeta& p : meta.patches) o += ", " + quote_toml(patch_file(p.index));
    o += "]\n\n[model]\n" + to_toml(meta.config) + "\n[grid]\nshape = [" + std::to_string(meta.shape[0]) + ", " + std::to_string(meta.shape[1]) + ", " + std::to_string(meta.shape[2]) + "]\n\n";
    const auto triple = [](const auto& v) { return "[" + std::to_string(v[0]) + ", " + std::to_string(v[1]) + ", " + std::to_string(v[2]) + "]"; };
    for (const BlockPlace& p : meta.partition) {
        const auto flag = [&](std::size_t a) { return std::string(p.split[a] ? "true" : "false"); };
        o += "[[block]]\nindex = " + std::to_string(p.index) + "\nowned = " + triple(p.owned) + "\noffset = " + triple(p.offset) + "\nsplit = [" + flag(0) + ", " + flag(1) + ", " + flag(2) + "]\nhalo = " + std::to_string(p.halo) + "\n\n";
    }
    o += section("celltype", meta.celltype_table, "the cell-type table");
    for (const PatchMeta& p : meta.patches) {
        o += "[[patch]]\nindex = " + std::to_string(p.index) + "\nparent = " + std::to_string(p.parent) + "\nlevel = " + std::to_string(p.level) + "\nlo = " + triple(p.lo) + "\nhi = " + triple(p.hi) +
             "\nshape = " + triple(p.shape) + "\nstep = " + std::to_string(p.step) + "\nfile = " + quote_toml(patch_file(p.index)) + (meta.adaptive ? "\nwall_tiles = " + std::to_string(p.wall_tiles.size()) : std::string()) + "\n\n[patch.model]\n" + to_toml(p.config) + "\n";
        std::string ct = p.celltype_table;
        for (std::size_t at = ct.find("[[group]]"); at != std::string::npos; at = ct.find("[[group]]", at + 1)) ct.replace(at, 9, "[[patch.celltype.group]]");
        o += ct;
    }
    o += section("front_end", meta.front_end_table, "the front-end table");
    return o;
}

std::vector<std::pair<std::uint64_t, fs::path>> complete_checkpoints(const fs::path& root) {
    std::vector<std::pair<std::uint64_t, fs::path>> v;
    std::error_code ec;
    for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
        const auto step = ckpt_step(name_of(it->path()));
        if (step && it->is_directory(ec)) v.emplace_back(*step, it->path());
    }
    std::sort(v.begin(), v.end());
    return v;
}

std::vector<std::pair<std::uint64_t, fs::path>> set_aside_checkpoints(const fs::path& root) {
    std::vector<std::pair<std::uint64_t, fs::path>> v;
    std::error_code ec;
    for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = name_of(it->path());
        if (name.rfind(".tmp_replaced_", 0) != 0) continue;
        const auto step = ckpt_step(name.substr(14));
        if (step && it->is_directory(ec)) v.emplace_back(*step, it->path());
    }
    return v;
}

void recover_set_aside(const fs::path& root) {
    std::error_code ec;
    for (const auto& [step, p] : set_aside_checkpoints(root)) {
        const fs::path target = root / name_of(p).substr(14);
        if (!fs::exists(target, ec)) {
            fs::rename(p, target, ec);
            if (ec) fail(ErrorKind::Io, "IO-22: cannot put the set-aside checkpoint " + utf8(p) + " back");
        }
    }
}

Meta read_manifest(const fs::path& file);

}

std::string celltype_to_toml(const model::CelltypeLayout& layout) {
    std::string o;
    for (const model::BitGroup& g : layout.groups()) {
        o += "[[group]]\nname = " + quote_toml(g.name) + "\noffset = " + std::to_string(g.offset) + "\nwidth = " + std::to_string(g.width) + "\nvalues = [";
        for (std::size_t i = 0; i < g.values.size(); ++i) o += (i ? ", " : "") + quote_toml(g.values[i]);
        o += "]\n\n";
    }
    return o;
}

void refuse_used_root(const std::filesystem::path& root) {
    std::error_code ec;
    std::vector<std::uint64_t> steps;
    for (const auto& [step, dir] : complete_checkpoints(root)) steps.push_back(step);
    for (const auto& [step, dir] : set_aside_checkpoints(root))
        if (!fs::exists(root / ckpt_name(step), ec)) steps.push_back(step);
    if (steps.empty()) return;
    fail(ErrorKind::InvalidArgument, "IO-22: the checkpoint folder " + utf8(root) + " already holds " + std::to_string(steps.size()) + " checkpoint(s) of another run, the newest at step " + std::to_string(*std::max_element(steps.begin(), steps.end())) +
                                         "; restart from this folder to continue that run, choose another folder, or empty this one");
}

std::filesystem::path write(const std::filesystem::path& root, const Meta& meta, std::span<const RawState> states, const model::FieldRegistry& registry, std::uint32_t keep, const WriteHook& hook,
                            std::span<const RawState> patch_states, std::span<const model::FieldRegistry* const> patch_registries) {
    if (keep < 1) fail(ErrorKind::InvalidArgument, "IO-22: keep must be at least 1");
    if (states.empty() || states.size() != meta.partition.size()) fail(ErrorKind::InvalidArgument, "IO-22: " + std::to_string(states.size()) + " block states for a partition of " + std::to_string(meta.partition.size()) + " blocks");
    for (const RawState& s : states)
        if (s.step != meta.step) fail(ErrorKind::InvalidArgument, "IO-22: a block state is at step " + std::to_string(s.step) + ", the checkpoint at step " + std::to_string(meta.step));
    if (patch_states.size() != meta.patches.size() || patch_registries.size() != meta.patches.size())
        fail(ErrorKind::InvalidArgument, "IO-31: " + std::to_string(patch_states.size()) + " patch states and " + std::to_string(patch_registries.size()) + " registries for " + std::to_string(meta.patches.size()) + " refined patches");
    if (!meta.patches.empty() && meta.partition.size() != 1) fail(ErrorKind::InvalidArgument, "IO-31: a refined checkpoint holds the root patch as one block");
    for (std::size_t i = 0; i < meta.patches.size(); ++i) {
        if (patch_registries[i] == nullptr) fail(ErrorKind::InvalidArgument, "IO-31: no registry for refined patch " + std::to_string(meta.patches[i].index));
        if (patch_states[i].step != meta.patches[i].step)
            fail(ErrorKind::InvalidArgument, "IO-31: the state of refined patch " + std::to_string(meta.patches[i].index) + " is at step " + std::to_string(patch_states[i].step) + ", its [[patch]] entry at step " + std::to_string(meta.patches[i].step));
    }
    const std::int32_t version = version_of(meta);
    quiet();
    const std::string name = ckpt_name(meta.step);
    const fs::path tmp = root / (".tmp_" + name);
    const fs::path final_dir = root / name;
    try {
        fs::create_directories(root);
        recover_set_aside(root);
        fs::remove_all(tmp);
        fs::create_directories(tmp);
        {
            std::ofstream out(tmp / "checkpoint.toml", std::ios::binary | std::ios::trunc);
            out << manifest_text(meta);
            out.close();
            if (!out) fail(ErrorKind::Io, "IO-22: cannot write checkpoint.toml in " + utf8(tmp));
        }
        try {
            (void)read_manifest(tmp / "checkpoint.toml");
        } catch (const Error& e) {
            fail(e.kind(), std::string("IO-22: the checkpoint.toml just written cannot be read back: ") + e.what());
        }
        for (std::size_t b = 0; b < states.size(); ++b) {
            write_block_file(tmp / ("block_" + std::to_string(b) + ".h5"), static_cast<std::uint32_t>(b), meta.partition[b], meta.step, states[b], registry, version);
            if (hook) hook("block_file_written");
        }
        for (std::size_t i = 0; i < meta.patches.size(); ++i) {
            const PatchMeta& p = meta.patches[i];
            write_block_file(tmp / patch_file(p.index), p.index, BlockPlace{p.index, p.shape, {0, 0, 0}, {false, false, false}, 0}, p.step, patch_states[i], *patch_registries[i], version, meta.adaptive ? &p : nullptr);
            if (hook) hook("block_file_written");
        }
        flush_to_disk(tmp / "checkpoint.toml");
        for (std::size_t b = 0; b < states.size(); ++b) flush_to_disk(tmp / ("block_" + std::to_string(b) + ".h5"));
        for (const PatchMeta& p : meta.patches) flush_to_disk(tmp / patch_file(p.index));
        if (hook) hook("before_rename");
        fs::path replaced;
        if (fs::exists(final_dir)) {
            replaced = root / (".tmp_replaced_" + name);
            fs::remove_all(replaced);
            fs::rename(final_dir, replaced);
            if (hook) hook("after_set_aside");
        }
        try {
            fs::rename(tmp, final_dir);
        } catch (...) {
            std::error_code ec;
            if (!replaced.empty()) fs::rename(replaced, final_dir, ec);
            throw;
        }
    } catch (const Error&) {
        throw;
#ifdef _WIN32
    } catch (const fs::filesystem_error& e) {
        fail(ErrorKind::Io, "IO-22: the checkpoint of step " + std::to_string(meta.step) + " could not be written: " + e.code().message() + ": " + utf8(e.path1()));
#endif
    } catch (const std::exception& e) {
        fail(ErrorKind::Io, "IO-22: the checkpoint of step " + std::to_string(meta.step) + " could not be written: " + e.what());
    }

    std::error_code ec;
    for (const auto& [step, dir] : complete_checkpoints(root))
        if (step > meta.step) fs::remove_all(dir, ec);
    const auto done = complete_checkpoints(root);
    std::size_t excess = done.size() > keep ? done.size() - keep : 0;
    for (const auto& [step, dir] : done) {
        if (excess == 0) break;
        if (step == meta.step) continue;
        fs::remove_all(dir, ec);
        --excess;
    }
    std::vector<fs::path> leftovers;
    for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec))
        if (is_ours(name_of(it->path())) && it->is_directory(ec)) leftovers.push_back(it->path());
    for (const fs::path& p : leftovers) fs::remove_all(p, ec);
    return final_dir;
}

namespace {

std::string slurp(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    if (!in) io_read("cannot open " + utf8(file));
    std::string s((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (in.bad()) io_read("cannot read " + utf8(file));
    return s;
}

const toml::node& need(const toml::table& t, const char* key, const std::string& where) {
    const toml::node* n = t.get(key);
    if (n == nullptr) refuse(where + " misses '" + key + "'");
    return *n;
}

const toml::table& need_table(const toml::table& t, const char* key, const std::string& where) {
    const toml::table* n = need(t, key, where).as_table();
    if (n == nullptr) refuse(where + "." + key + " is not a table");
    return *n;
}

std::int64_t need_int(const toml::table& t, const char* key, const std::string& where) {
    const toml::node& n = need(t, key, where);
    if (!n.is_integer()) refuse(where + "." + key + " is not an integer");
    return *n.value<std::int64_t>();
}

std::string need_string(const toml::table& t, const char* key, const std::string& where) {
    const toml::node& n = need(t, key, where);
    if (!n.is_string()) refuse(where + "." + key + " is not a string");
    return *n.value<std::string>();
}

std::array<std::uint32_t, 3> need_u3(const toml::table& t, const char* key, const std::string& where) {
    const toml::array* a = need(t, key, where).as_array();
    if (a == nullptr || a->size() != 3) refuse(where + "." + key + " is not an array of 3 integers");
    std::array<std::uint32_t, 3> v{};
    for (std::size_t i = 0; i < 3; ++i) {
        const auto x = (*a)[i].value<std::int64_t>();
        if (!(*a)[i].is_integer() || *x < 0 || *x > 0xffffffffll) refuse(where + "." + key + " holds a value that is not an unsigned 32-bit integer");
        v[i] = static_cast<std::uint32_t>(*x);
    }
    return v;
}

std::array<bool, 3> need_b3(const toml::table& t, const char* key, const std::string& where) {
    const toml::array* a = need(t, key, where).as_array();
    if (a == nullptr || a->size() != 3) refuse(where + "." + key + " is not an array of 3 booleans");
    std::array<bool, 3> v{};
    for (std::size_t i = 0; i < 3; ++i) {
        if (!(*a)[i].is_boolean()) refuse(where + "." + key + " holds a value that is not a boolean");
        v[i] = *(*a)[i].value<bool>();
    }
    return v;
}

std::string table_text(const toml::table* t) {
    if (t == nullptr) return {};
    std::ostringstream o;
    o << *t;
    return o.str();
}

Meta read_manifest(const fs::path& file) {
    if (!fs::exists(file)) io_read("the checkpoint has no " + utf8(file.filename()));
    toml::table t;
    try {
        t = toml::parse(slurp(file));
    } catch (const toml::parse_error& e) {
        refuse(utf8(file.filename()) + " is not valid TOML: " + std::string(e.description()));
    }
    const toml::table& c = need_table(t, "checkpoint", "checkpoint.toml");
    if (need_string(c, "format", "[checkpoint]") != kFormat) refuse("the format of " + utf8(file) + " is '" + need_string(c, "format", "[checkpoint]") + "', not '" + kFormat + "'");
    const std::int64_t version = need_int(c, "format_version", "[checkpoint]");
    if (version > kVersion) refuse("format_version " + std::to_string(version) + " is newer than the version " + std::to_string(kVersion) + " this code reads");
    if (version < 1 || version == 3) refuse("format_version " + std::to_string(version) + " is not valid");
    Meta m;
    m.code_version = need_string(c, "code_version", "[checkpoint]");
    const std::int64_t step = need_int(c, "step", "[checkpoint]");
    const std::int64_t blocks = need_int(c, "blocks", "[checkpoint]");
    if (step < 0 || blocks < 1) refuse("[checkpoint] has a negative step or no block");
    m.step = static_cast<std::uint64_t>(step);
    m.config = from_toml_table(need_table(t, "model", "checkpoint.toml"));
    m.shape = need_u3(need_table(t, "grid", "checkpoint.toml"), "shape", "[grid]");
    const toml::array* bl = need(t, "block", "checkpoint.toml").as_array();
    if (bl == nullptr || bl->size() != static_cast<std::size_t>(blocks)) refuse("[[block]] does not have the " + std::to_string(blocks) + " entries of [checkpoint].blocks");
    for (std::size_t b = 0; b < bl->size(); ++b) {
        const toml::table* e = (*bl)[b].as_table();
        if (e == nullptr) refuse("[[block]] holds an entry that is not a table");
        const std::string where = "[[block]] " + std::to_string(b);
        BlockPlace p;
        p.index = static_cast<std::uint32_t>(need_int(*e, "index", where));
        p.owned = need_u3(*e, "owned", where);
        p.offset = need_u3(*e, "offset", where);
        p.split = need_b3(*e, "split", where);
        p.halo = static_cast<std::uint32_t>(need_int(*e, "halo", where));
        if (p.index != b) refuse(where + " has the index " + std::to_string(p.index));
        m.partition.push_back(p);
    }
    m.config.block = blocks == 1 ? geometry_of(m.partition[0]) : model::BlockGeometry{m.shape, {}, 0};
    if (const toml::node* n = t.get("celltype")) {
        if (!n->is_table()) refuse("[celltype] is not a table");
        m.celltype_table = table_text(n->as_table());
    }
    if (const toml::node* n = t.get("front_end")) {
        if (!n->is_table()) refuse("[front_end] is not a table");
        m.front_end_table = table_text(n->as_table());
    }
    const toml::node* pn = t.get("patch");
    m.adaptive = version == 4;
    if (version < 2 && (pn != nullptr || c.contains("patches"))) refuse("a checkpoint of format_version " + std::to_string(version) + " has refined patches ([[patch]] or [checkpoint].patches)");
    if (version >= 2) {
        const std::int64_t patches = need_int(c, "patches", "[checkpoint]");
        const toml::array* pa = pn != nullptr ? pn->as_array() : nullptr;
        if (patches < 1 || blocks != 1 || pa == nullptr || pa->size() != static_cast<std::size_t>(patches)) refuse("[[patch]] does not have the " + std::to_string(patches) + " entries of [checkpoint].patches with one root block");
        for (std::size_t i = 0; i < pa->size(); ++i) {
            const toml::table* e = (*pa)[i].as_table();
            if (e == nullptr) refuse("[[patch]] holds an entry that is not a table");
            const std::string where = "[[patch]] " + std::to_string(i);
            PatchMeta p;
            p.index = static_cast<std::uint32_t>(need_int(*e, "index", where));
            p.parent = static_cast<std::uint32_t>(need_int(*e, "parent", where));
            p.level = static_cast<std::uint32_t>(need_int(*e, "level", where));
            p.lo = need_u3(*e, "lo", where);
            p.hi = need_u3(*e, "hi", where);
            p.shape = need_u3(*e, "shape", where);
            const std::int64_t ps = need_int(*e, "step", where);
            if (p.index != i + 1 || p.parent >= p.index || p.level < 1 || p.level > 30 || ps < 0) refuse(where + " has an index, parent, level or step out of range");
            p.step = static_cast<std::uint64_t>(ps);
            if (p.step != m.step << p.level) refuse(where + " is at step " + std::to_string(p.step) + ", not the root step " + std::to_string(m.step) + " times 2^" + std::to_string(p.level));
            if (need_string(*e, "file", where) != patch_file(p.index)) refuse(where + " names the file '" + need_string(*e, "file", where) + "', not " + patch_file(p.index));
            if (m.adaptive) {
                const std::int64_t walls = need_int(*e, "wall_tiles", where);
                if (walls < 0) refuse(where + " has a negative number of wall_tiles");
                p.wall_count = static_cast<std::uint64_t>(walls);
            }
            p.config = from_toml_table(need_table(*e, "model", where));
            p.config.block = model::BlockGeometry{p.shape, {false, false, false}, 0};
            if (const toml::node* ct = e->get("celltype")) {
                if (!ct->is_table()) refuse(where + ": celltype is not a table");
                p.celltype_table = table_text(ct->as_table());
            }
            m.patches.push_back(std::move(p));
        }
    }
    return m;
}

herr_t collect_names(hid_t, const char* name, const H5L_info2_t*, void* data) {
    static_cast<std::vector<std::string>*>(data)->push_back(name);
    return 0;
}

RawState read_block_file(const fs::path& file, std::uint32_t block, const BlockPlace& place, std::uint64_t step, std::int32_t expected_version, PatchMeta* tiles = nullptr) {
    const std::string ctx = "block file " + name_of(file);
    if (!fs::exists(file)) io_read("the checkpoint has no " + ctx);
    const Hid f = file_h(H5Fopen(utf8(file).c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), "IO-19: cannot open " + ctx, ErrorKind::Io);
    const hid_t root = f.get();
    if (get_string(root, "format", ctx) != kFormat) refuse("the format of " + ctx + " is not '" + kFormat + "'");
    const std::int32_t version = get_scalar<std::int32_t>(root, "format_version", H5T_NATIVE_INT32, ctx);
    if (version > kVersion || version < 1) refuse("format_version " + std::to_string(version) + " of " + ctx + " is not readable by this code (version " + std::to_string(kVersion) + ")");
    if (version != expected_version) refuse(ctx + " has format_version " + std::to_string(version) + ", checkpoint.toml format_version " + std::to_string(expected_version));
    if (get_scalar<std::uint32_t>(root, "block", H5T_NATIVE_UINT32, ctx) != block) refuse(ctx + " belongs to another block");
    RawState st;
    st.step = get_scalar<std::uint64_t>(root, "step", H5T_NATIVE_UINT64, ctx);
    if (st.step != step) refuse(ctx + " is at step " + std::to_string(st.step) + ", checkpoint.toml at step " + std::to_string(step));
    const model::BlockGeometry geo = geometry_of(place);
    if (get_u32x3(root, "owned", ctx) != place.owned || get_u32x3(root, "offset", ctx) != place.offset || get_u32x3(root, "padded", ctx) != padded_of(place) || get_u32x3(root, "pad", ctx) != geo.pad())
        refuse("the geometry of " + ctx + " differs from [[block]] of checkpoint.toml");
    const std::vector<std::string> order = split_lines(get_string(root, "field_order", ctx));
    st.prepared = split_lines(get_string(root, "prepared", ctx));

    const Hid fields = group_h(H5Gopen2(root, "/fields", H5P_DEFAULT), "IO-19: " + ctx + " has no group /fields", ErrorKind::Io);
    for (const std::string& name : order) {
        const std::string fctx = "field '" + name + "' of " + ctx;
        const Hid ds = dset_h(H5Dopen2(fields.get(), name.c_str(), H5P_DEFAULT), "IO-19: " + fctx + " is missing", ErrorKind::Io);
        const Hid sp = space_h(H5Dget_space(ds.get()), "IO-19: cannot read " + fctx, ErrorKind::Io);
        const hssize_t n = H5Sget_simple_extent_npoints(sp.get());
        const Hid ft = type_h(H5Dget_type(ds.get()), "IO-19: cannot read " + fctx, ErrorKind::Io);
        if (H5Tget_size(ft.get()) > 1 && H5Tget_order(ft.get()) != H5T_ORDER_LE) refuse(fctx + " is not stored little endian");
        const std::optional<Elem> elem = model::elem_from(get_string(ds.get(), "element", fctx));
        if (!elem || model::elem_bytes(*elem) != H5Tget_size(ft.get())) refuse("the element attribute of " + fctx + " does not match its type");
        const bool is_float = *elem == Elem::f32 || *elem == Elem::f64;
        const bool is_signed = *elem == Elem::i32 || *elem == Elem::i64;
        if (H5Tget_class(ft.get()) != (is_float ? H5T_FLOAT : H5T_INTEGER) || (!is_float && (H5Tget_sign(ft.get()) == H5T_SGN_2) != is_signed))
            refuse("the type of " + fctx + " is not the " + std::string(elem_name(*elem)) + " of its element attribute (class, size and sign are checked)");
        const std::string kind = get_string(ds.get(), "kind", fctx);
        const std::uint32_t components = get_scalar<std::uint32_t>(ds.get(), "components", H5T_NATIVE_UINT32, fctx);
        const std::uint32_t copies = get_scalar<std::uint32_t>(ds.get(), "copies", H5T_NATIVE_UINT32, fctx);
        std::vector<hsize_t> dims(static_cast<std::size_t>(std::max(H5Sget_simple_extent_ndims(sp.get()), 0)));
        if (!dims.empty()) H5Sget_simple_extent_dims(sp.get(), dims.data(), nullptr);
        const std::array<std::uint32_t, 3> pd = padded_of(place);
        if (kind == "scalar" || kind == "vector" || kind == "ddf") {
            if (dims != std::vector<hsize_t>{static_cast<hsize_t>(copies) * components, pd[2], pd[1], pd[0]})
                refuse("the dimensions of " + fctx + " are not (copies x components, N'z, N'y, N'x) = (" + std::to_string(static_cast<std::uint64_t>(copies) * components) + ", " + std::to_string(pd[2]) + ", " + std::to_string(pd[1]) + ", " + std::to_string(pd[0]) + ")");
            if (kind == "scalar" && components != 1) refuse("the field " + fctx + " is a scalar with " + std::to_string(components) + " components");
        } else if (kind == "sparse" || kind == "lagrangian") {
            if (dims.size() != 2 || dims[0] != components) refuse("the dimensions of " + fctx + " are not (components, entries)");
        } else {
            refuse("the kind '" + kind + "' of " + fctx + " is unknown");
        }
        if (has_attr(ds.get(), "parity") != (kind == "ddf")) refuse(fctx + (kind == "ddf" ? " is a population field without a parity" : " has a parity but is not a population field"));
        const Hid nt = type_h(H5Tget_native_type(ft.get(), H5T_DIR_ASCEND), "IO-19: cannot read " + fctx, ErrorKind::Io);
        std::vector<std::byte> bytes(static_cast<std::size_t>(n) * H5Tget_size(nt.get()));
        if (!bytes.empty() && H5Dread(ds.get(), nt.get(), H5S_ALL, H5S_ALL, H5P_DEFAULT, bytes.data()) < 0) io_read("cannot read the data of " + fctx);
        if (has_attr(ds.get(), "parity")) st.parity.emplace_back(name, get_scalar<std::uint8_t>(ds.get(), "parity", H5T_NATIVE_UINT8, fctx));
        if (has_attr(ds.get(), "valid_time")) {
            const std::int64_t v = get_scalar<std::int64_t>(ds.get(), "valid_time", H5T_NATIVE_INT64, fctx);
            st.valid.emplace_back(name, v < 0 ? std::nullopt : std::optional<std::uint64_t>(static_cast<std::uint64_t>(v)));
        }
        st.fields.emplace_back(name, std::move(bytes));
    }

    const Hid lists = group_h(H5Gopen2(root, "/user_lists", H5P_DEFAULT), "IO-19: " + ctx + " has no group /user_lists", ErrorKind::Io);
    std::vector<std::string> names;
    if (H5Literate2(lists.get(), H5_INDEX_NAME, H5_ITER_INC, nullptr, collect_names, &names) < 0) io_read("cannot list /user_lists of " + ctx);
    const auto rank = [&](const std::string& n) { return static_cast<std::size_t>(std::find(order.begin(), order.end(), n) - order.begin()); };
    std::stable_sort(names.begin(), names.end(), [&](const std::string& a, const std::string& b) { return rank(a) < rank(b); });
    for (const std::string& name : names) {
        const std::string lctx = "user list '" + name + "' of " + ctx;
        const Hid ds = dset_h(H5Dopen2(lists.get(), name.c_str(), H5P_DEFAULT), "IO-19: cannot open " + lctx, ErrorKind::Io);
        const Hid sp = space_h(H5Dget_space(ds.get()), "IO-19: cannot read " + lctx, ErrorKind::Io);
        UserListState u;
        u.field = name;
        u.cells.resize(static_cast<std::size_t>(H5Sget_simple_extent_npoints(sp.get())));
        if (!u.cells.empty() && H5Dread(ds.get(), H5T_NATIVE_UINT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, u.cells.data()) < 0) io_read("cannot read " + lctx);
        st.user_lists.push_back(std::move(u));
    }
    if (tiles != nullptr) {
        const auto load = [&](const char* name, hid_t type, auto& out) {
            const std::string wctx = "dataset '" + std::string(name) + "' of " + ctx;
            const Hid ds = dset_h(H5Dopen2(root, name, H5P_DEFAULT), "IO-19: cannot open the " + wctx, ErrorKind::Io);
            const Hid sp = space_h(H5Dget_space(ds.get()), "IO-19: cannot read the " + wctx, ErrorKind::Io);
            out.resize(static_cast<std::size_t>(H5Sget_simple_extent_npoints(sp.get())));
            if (!out.empty() && H5Dread(ds.get(), type, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data()) < 0) io_read("cannot read the " + wctx);
        };
        load("wall_tiles", H5T_NATIVE_UINT32, tiles->wall_tiles);
        load("wall_words", H5T_NATIVE_UINT8, tiles->wall_words);
        if (tiles->wall_tiles.size() != tiles->wall_count) refuse(ctx + " has " + std::to_string(tiles->wall_tiles.size()) + " wall_tiles, checkpoint.toml says " + std::to_string(tiles->wall_count));
    }
    if (H5Lexists(root, "particles", H5P_DEFAULT) > 0) {
        const std::string pctx = "particle record of " + ctx;
        const Hid ds = dset_h(H5Dopen2(root, "particles", H5P_DEFAULT), "IO-19: cannot open the " + pctx, ErrorKind::Io);
        const Hid sp = space_h(H5Dget_space(ds.get()), "IO-19: cannot read the " + pctx, ErrorKind::Io);
        std::vector<std::uint8_t> image(static_cast<std::size_t>(H5Sget_simple_extent_npoints(sp.get())));
        if (!image.empty() && H5Dread(ds.get(), H5T_NATIVE_UINT8, H5S_ALL, H5S_ALL, H5P_DEFAULT, image.data()) < 0) io_read("cannot read the " + pctx);
        try {
            st.particles = lagrangian::deserialise(image);
        } catch (const Error& e) {
            refuse("the " + pctx + " is damaged: " + e.what());
        }
    }
    return st;
}

}

Loaded read(const std::filesystem::path& path) {
    quiet();
    std::error_code ec;
    if (!fs::exists(path, ec)) io_read("the checkpoint path " + utf8(path) + " does not exist");
    if (!fs::is_directory(path, ec)) io_read("the checkpoint path " + utf8(path) + " is not a directory");
    fs::path p = path;
    if (!p.has_filename()) p = p.parent_path();
    if (is_temporary(p.filename())) refuse(utf8(p) + " is the temporary directory of an unfinished write and is never read");
    fs::path dir = p;
    std::optional<fs::path> older;
    if (!ckpt_step(name_of(p)) && !fs::exists(p / "checkpoint.toml", ec)) {
        recover_set_aside(p);
        const auto done = complete_checkpoints(p);
        if (done.empty()) io_read("there is no complete checkpoint (ckpt_<step>) in " + utf8(p));
        dir = done.back().second;
        if (done.size() > 1) older = done[done.size() - 2].second;
    }
    try {
        Loaded l;
        l.dir = dir;
        l.meta = read_manifest(dir / "checkpoint.toml");
        for (std::uint32_t b = 0; b < l.meta.partition.size(); ++b) l.states.push_back(read_block_file(dir / ("block_" + std::to_string(b) + ".h5"), b, l.meta.partition[b], l.meta.step, version_of(l.meta)));
        for (PatchMeta& pm : l.meta.patches)
            l.patch_states.push_back(read_block_file(dir / patch_file(pm.index), pm.index, BlockPlace{pm.index, pm.shape, {0, 0, 0}, {false, false, false}, 0}, pm.step, version_of(l.meta), l.meta.adaptive ? &pm : nullptr));
        return l;
    } catch (const Error& e) {
        if (!older) throw;
        fail(e.kind(), std::string(e.what()) + " (the newest checkpoint of the root is not usable; the older complete checkpoint " + utf8(*older) + " was not used, there is no fall-back: read it by its path to restart from it)");
    }
}

void check_same_storage(const model::ModelConfig& wanted, const Meta& meta) {
    const auto text = [](const model::ModelConfig& c, const std::string& set) { return c.storage.count(set) != 0 ? std::string(elem_name(c.storage.at(set))) : std::string("absent"); };
    std::vector<std::string> sets;
    for (const auto& kv : wanted.storage) sets.push_back(kv.first);
    for (const auto& kv : meta.config.storage) sets.push_back(kv.first);
    for (const std::string& set : sets)
        if (text(wanted, set) != text(meta.config, set))
            fail(ErrorKind::InvalidArgument, "IO-21: conversion on load is not supported yet (population set '" + set + "' is stored as " + text(meta.config, set) + ", the model asks for " + text(wanted, set) + ")");
}

namespace {
std::vector<std::string> compared_modules(const model::ModelConfig& c) {
    std::vector<std::string> v = c.modules;
    std::erase(v, std::string("observe.force_wall"));
    return v;
}

void check_same_config_impl(const model::ModelConfig& loaded, const model::ModelConfig& current, const std::set<std::string>& resolved_equal) {
    const auto differs = [](const std::string& key) { refuse("the model configuration differs from the checkpoint in '" + key + "'"); };
    if (compared_modules(loaded) != compared_modules(current)) differs("modules");
    if (loaded.streaming != current.streaming) differs("streaming");
    if (loaded.wall != current.wall) differs("wall");
    const bool same_instances = loaded.instances.size() == current.instances.size() &&
                                std::equal(loaded.instances.begin(), loaded.instances.end(), current.instances.begin(), [](const auto& a, const auto& b) { return a.name == b.name && a.sets == b.sets; });
    if (!same_instances) differs("instances");
    if (loaded.flavours != current.flavours) differs("flavours");
    if (loaded.derived_outputs != current.derived_outputs) differs("derived_outputs");
    if (loaded.shape != current.shape) differs("shape");
    if (loaded.f16s != current.f16s) differs("f16s");
    if (loaded.deterministic != current.deterministic) differs("deterministic");
    if (loaded.stochastic_rounding != current.stochastic_rounding) differs("stochastic_rounding");
    for (const auto& [name, p] : loaded.params) {
        if (resolved_equal.count(name) != 0) continue;
        const auto it = current.params.find(name);
        if (it == current.params.end() || it->second.fold != p.fold || it->second.v.size() != p.v.size()) differs("params." + name);
        for (std::size_t i = 0; i < p.v.size(); ++i)
            if (std::bit_cast<std::uint64_t>(it->second.v[i]) != std::bit_cast<std::uint64_t>(p.v[i])) {
                if (name == "T_ref")
                    refuse("the model configuration differs from the checkpoint in 'params.T_ref' (EXT-36, IO-29): the stored thermal populations are shifted by w T_ref, another reference would reinterpret them");
                differs("params." + name);
            }
    }
    for (const auto& kv : current.params)
        if (loaded.params.count(kv.first) == 0 && resolved_equal.count(kv.first) == 0) differs("params." + kv.first);
}
}

void check_same_config(const model::ModelConfig& loaded, const model::ModelConfig& current) { check_same_config_impl(loaded, current, {}); }

void check_same_config(const model::ModelConfig& loaded, const model::ModelConfig& current, const model::ModuleRegistry& modules) {
    std::set<std::string> equal;
    if (compared_modules(loaded) == compared_modules(current))
        for (const std::string& mn : loaded.modules) {
            const model::Module* m = modules.find(mn);
            if (m == nullptr) continue;
            for (const model::SetDecl& sd : m->sets) {
                const auto* ref = std::get_if<std::string>(&sd.reference);
                if (ref == nullptr) continue;
                const double a = model::resolved_reference(sd, *m, loaded), b = model::resolved_reference(sd, *m, current);
                if (std::bit_cast<std::uint64_t>(a) != std::bit_cast<std::uint64_t>(b))
                    refuse("the model configuration differs from the checkpoint in the shifting reference '" + ref->substr(2) + "' of population set '" + sd.name + "' (EXT-36, IO-29): resolved " +
                           std::to_string(a) + " against " + std::to_string(b) + "; the stored shifted populations would be reinterpreted");
                equal.insert(ref->substr(2));
            }
        }
    check_same_config_impl(loaded, current, equal);
}

namespace {
std::string node_text(const toml::node& n) {
    std::ostringstream o;
    n.visit([&](const auto& v) { o << v; });
    return o.str();
}
}

void check_same_celltype(const model::CelltypeLayout& current, const Meta& meta) {
    const auto groups_of = [](const std::string& text, const char* what) {
        toml::table t;
        try {
            t = toml::parse(text);
        } catch (const toml::parse_error& e) {
            refuse(std::string(what) + " cell-type table is not valid TOML: " + std::string(e.description()));
        }
        std::map<std::string, toml::table> g;
        if (const toml::array* a = t["group"].as_array())
            for (const toml::node& n : *a)
                if (const toml::table* e = n.as_table(); e != nullptr && e->get("name") != nullptr && e->get("name")->is_string()) g[*e->get("name")->value<std::string>()] = *e;
        return g;
    };
    const auto stored = groups_of(meta.celltype_table, "the stored");
    const auto wanted = groups_of(celltype_to_toml(current), "the model's");
    for (const model::BitGroup& g : current.groups()) {
        const auto it = stored.find(g.name);
        if (it == stored.end()) refuse("cell-type group '" + g.name + "' of the model is missing in the checkpoint");
        const toml::table& s = it->second;
        const toml::table& w = wanted.at(g.name);
        for (const char* key : {"offset", "width", "values"}) {
            const toml::node* a = s.get(key);
            const toml::node* b = w.get(key);
            if (a == nullptr || b == nullptr || node_text(*a) != node_text(*b)) refuse("cell-type group '" + g.name + "' differs from the checkpoint in '" + key + "'");
        }
    }
    for (const auto& kv : stored)
        if (wanted.count(kv.first) == 0) refuse("cell-type group '" + kv.first + "' of the checkpoint is not in the model");
}

}
