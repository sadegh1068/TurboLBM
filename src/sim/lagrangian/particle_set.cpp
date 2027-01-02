#include <algorithm>
#include <cstring>
#include <string>

#include "backend/probe.hpp"
#include "base/error.hpp"
#include "base/util.hpp"
#include "model/gen_particles/services.hpp"
#include "sim/lagrangian/particle_set.hpp"

namespace turbolbm::sim::lagrangian {

namespace be = turbolbm::backend;
using turbolbm::model::kParticleGroup;
using turbolbm::model::kParticleScanChunk;
using turbolbm::model::ParticleLayout;
using turbolbm::model::particle_layout;

namespace {

struct Soa {
    std::size_t n = 0;
    std::vector<std::uint64_t> id;
    std::array<std::vector<std::int32_t>, 3> index;
    std::array<std::vector<float>, 3> offset, force, u_prev;
    std::vector<std::uint8_t> active, kind, valid;

    explicit Soa(std::size_t count = 0) : n(count), id(count), active(count), kind(count), valid(count) {
        for (int c = 0; c < 3; ++c) {
            index[c].resize(count);
            offset[c].resize(count);
            force[c].resize(count);
            u_prev[c].resize(count);
        }
    }
};

Soa to_soa(std::span<const ParticleRecord> v) {
    Soa s(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        const ParticleRecord& r = v[i];
        s.id[i] = r.id;
        for (int c = 0; c < 3; ++c) {
            s.index[c][i] = r.index[c];
            s.offset[c][i] = r.offset[c];
            s.force[c][i] = r.force[c];
            s.u_prev[c][i] = r.u_prev[c];
        }
        s.active[i] = r.active;
        s.kind[i] = r.kind;
        s.valid[i] = r.u_prev_valid;
    }
    return s;
}

Soa to_soa(std::span<const GhostRecord> v) {
    Soa s(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        const GhostRecord& r = v[i];
        s.id[i] = r.id;
        for (int c = 0; c < 3; ++c) {
            s.index[c][i] = r.index[c];
            s.offset[c][i] = r.offset[c];
            s.force[c][i] = r.force[c];
        }
        s.active[i] = 1;
    }
    return s;
}

std::vector<ParticleRecord> to_records(const Soa& s) {
    std::vector<ParticleRecord> v(s.n);
    for (std::size_t i = 0; i < s.n; ++i) {
        ParticleRecord& r = v[i];
        r.id = s.id[i];
        for (int c = 0; c < 3; ++c) {
            r.index[c] = s.index[c][i];
            r.offset[c] = s.offset[c][i];
            r.force[c] = s.force[c][i];
            r.u_prev[c] = s.u_prev[c][i];
        }
        r.active = s.active[i];
        r.kind = s.kind[i];
        r.u_prev_valid = s.valid[i];
    }
    return v;
}

std::vector<GhostRecord> to_ghosts(const Soa& s) {
    std::vector<GhostRecord> v(s.n);
    for (std::size_t i = 0; i < s.n; ++i) {
        GhostRecord& r = v[i];
        r.id = s.id[i];
        for (int c = 0; c < 3; ++c) {
            r.index[c] = s.index[c][i];
            r.offset[c] = s.offset[c][i];
            r.force[c] = s.force[c][i];
        }
    }
    return v;
}

}

struct ParticleSet::Impl {
    be::Device& dev;
    std::uint32_t cap;
    std::unique_ptr<be::Queue> q_own;
    be::Queue* q;
    std::unique_ptr<be::Program> prog;
    std::unique_ptr<be::Buffer> cur, alt;
    std::unique_ptr<be::Buffer> stage;
    std::uint32_t stage_cap = 0;
    std::unique_ptr<be::Buffer> state_buf;
    std::unique_ptr<be::Buffer> ctr, flags, scan, sums;
    std::unique_ptr<be::Buffer> ids_buf, force_buf;
    std::uint32_t ids_cap = 0, force_cap = 0;
    std::unique_ptr<be::Buffer> bin_counts, bin_start, bin_sums, bin_slots, bin_tmp;
    std::uint64_t bin_slot_cap = 0;
    BinGrid grid{};
    std::uint64_t bin_cells = 0;
    bool binned = false;
    bool carries_force = false; // a particle of the kind force was stored; never cleared, except by a restore
    bool had_ghosts = false;    // the same for copies of such particles from another block, which are stored without their kind
    std::uint32_t owned = 0, ghosts = 0;
    std::uint64_t next_id = 0;
    bool any_id = false;
    std::uint64_t max_id = 0;
    struct Sampler {
        SampleSpec spec;
        std::uint32_t slots = 0;
        std::unique_ptr<be::Buffer> buf;
        std::uint64_t used = 0;
        struct Meta {
            std::uint64_t step;
            std::uint32_t bound;
            bool stale;
        };
        std::vector<Meta> pending;
    };
    std::vector<Sampler> samplers;
    std::function<void()> guard;
    void check() const { if (guard) guard(); }
    std::unique_ptr<be::Buffer> e2_geo, e2_cc, e2_tot, e2_base, e2_out, pre;
    std::vector<std::int32_t> e2_geo_host;
    std::uint64_t e2_cc_cap = 0, e2_out_cap = 0;
    std::uint32_t e2_nb = 0, e2_nchunks = 0, e2_use_pre = 0;
    bool owned_stale = false;
    void sync() {
        if (!owned_stale) return;
        const std::uint32_t kept = read_u32(*ctr, 0, 1)[0];
        owned = kept;
        owned_stale = false;
    }

    Impl(be::Device& d, std::uint32_t capacity, be::Queue* shared) : dev(d), cap(capacity), q_own(shared == nullptr ? d.queue() : nullptr), q(shared != nullptr ? shared : q_own.get()) {
        if (capacity == 0) throw Error(ErrorKind::InvalidArgument, "EXT-44: the particle capacity must be at least 1");
        prog = dev.build(std::string(be::portability_prologue()) + turbolbm::model::particle_services_source(), turbolbm::model::particle_services_signatures(), be::BuildOptions{});
        const std::uint64_t bytes = particle_layout(cap).total;
        cur = dev.allocate(be::BufferDesc{bytes});
        alt = dev.allocate(be::BufferDesc{bytes});
        state_buf = dev.allocate(be::BufferDesc{9 * 8});
        ctr = dev.allocate(be::BufferDesc{16});
        flags = dev.allocate(be::BufferDesc{4ull * cap});
        scan = dev.allocate(be::BufferDesc{4ull * cap});
        sums = dev.allocate(be::BufferDesc{4ull * (cap / kParticleScanChunk + 2)});
        const std::uint64_t zero[9] = {};
        q->write(*state_buf, 0, sizeof zero, zero);
        q->finish();
    }

    void launch(const char* name, std::uint64_t items) {
        be::Launch l;
        l.dims = 1;
        l.global = {std::max<std::uint64_t>(round_up(items, kParticleGroup), kParticleGroup), 1, 1};
        l.local = {kParticleGroup, 1, 1};
        (void)q->launch(prog->kernel(name), l);
    }
    void launch_one(const char* name) { (void)q->launch(prog->kernel(name), be::Launch{}); }

    void exclusive_scan(be::Buffer& in, be::Buffer& out, be::Buffer& partial, std::uint32_t n) {
        if (n == 0) return;
        const std::uint32_t groups = (n + kParticleScanChunk - 1) / kParticleScanChunk;
        be::Kernel& a = prog->kernel("ps_scan_chunk");
        a.set("in", in);
        a.set("out", out);
        a.set("sums", partial);
        a.set("n", n);
        a.set("chunk", kParticleScanChunk);
        a.set("groups", groups);
        launch("ps_scan_chunk", groups);
        be::Kernel& b = prog->kernel("ps_scan_sums");
        b.set("sums", partial);
        b.set("groups", groups);
        launch_one("ps_scan_sums");
        be::Kernel& c = prog->kernel("ps_scan_add");
        c.set("out", out);
        c.set("sums", partial);
        c.set("n", n);
        c.set("chunk", kParticleScanChunk);
        launch("ps_scan_add", n);
    }

    void write_soa(be::Buffer& b, std::uint32_t capacity, std::uint64_t slot0, const Soa& s) {
        if (s.n == 0) return;
        if (std::find(s.kind.begin(), s.kind.end(), std::uint8_t{1}) != s.kind.end()) carries_force = true;
        const ParticleLayout L = particle_layout(capacity);
        const std::uint64_t n = s.n;
        (void)q->write(b, L.id + 8 * slot0, 8 * n, s.id.data());
        for (std::uint64_t c = 0; c < 3; ++c) {
            (void)q->write(b, L.index + 4ull * capacity * c + 4 * slot0, 4 * n, s.index[c].data());
            (void)q->write(b, L.offset + 4ull * capacity * c + 4 * slot0, 4 * n, s.offset[c].data());
            (void)q->write(b, L.force + 4ull * capacity * c + 4 * slot0, 4 * n, s.force[c].data());
            (void)q->write(b, L.u_prev + 4ull * capacity * c + 4 * slot0, 4 * n, s.u_prev[c].data());
        }
        (void)q->write(b, L.active + slot0, n, s.active.data());
        (void)q->write(b, L.kind + slot0, n, s.kind.data());
        (void)q->write(b, L.valid + slot0, n, s.valid.data());
        q->finish();
    }

    Soa read_soa(be::Buffer& b, std::uint64_t slot0, std::uint64_t n) const {
        Soa s(static_cast<std::size_t>(n));
        if (n == 0) return s;
        const ParticleLayout L = particle_layout(cap);
        q->read(b, L.id + 8 * slot0, 8 * n, s.id.data()).wait();
        for (std::uint64_t c = 0; c < 3; ++c) {
            q->read(b, L.index + 4ull * cap * c + 4 * slot0, 4 * n, s.index[c].data()).wait();
            q->read(b, L.offset + 4ull * cap * c + 4 * slot0, 4 * n, s.offset[c].data()).wait();
            q->read(b, L.force + 4ull * cap * c + 4 * slot0, 4 * n, s.force[c].data()).wait();
            q->read(b, L.u_prev + 4ull * cap * c + 4 * slot0, 4 * n, s.u_prev[c].data()).wait();
        }
        q->read(b, L.active + slot0, n, s.active.data()).wait();
        q->read(b, L.kind + slot0, n, s.kind.data()).wait();
        q->read(b, L.valid + slot0, n, s.valid.data()).wait();
        return s;
    }

    [[noreturn]] void overflow(const char* what, std::uint64_t owned_after, std::uint64_t ghosts_after) const {
        throw Error(ErrorKind::Configuration, std::string("EXT-44: ") + what + ": owned " + std::to_string(owned_after) + " plus ghost " + std::to_string(ghosts_after) + " particles exceed the capacity " +
                                                  std::to_string(cap) + " of the block (no silent loss, no reallocation during the run; raise the parameter capacity)");
    }

    [[noreturn]] void refuse_ids(const std::string& what) const { throw Error(ErrorKind::InvalidArgument, "EXT-48: " + what); }

    void note_max(std::uint64_t id) {
        if (!any_id || id > max_id) max_id = id;
        any_id = true;
        if (next_id <= max_id) next_id = max_id + 1;
    }

    void add_records(std::span<const ParticleRecord> v) {
        if (static_cast<std::uint64_t>(owned) + v.size() + ghosts > cap) overflow("storing particles", static_cast<std::uint64_t>(owned) + v.size(), ghosts);
        if (v.empty()) return;
        Soa moved;
        if (ghosts > 0) moved = read_soa(*cur, owned, ghosts);
        write_soa(*cur, cap, owned, to_soa(v));
        owned += static_cast<std::uint32_t>(v.size());
        if (ghosts > 0) write_soa(*cur, cap, owned, moved);
        binned = false;
    }

    std::vector<std::uint64_t> read_u64(be::Buffer& b, std::uint64_t first, std::uint64_t n) const {
        std::vector<std::uint64_t> v(static_cast<std::size_t>(n));
        if (n > 0) q->read(b, 8 * first, 8 * n, v.data()).wait();
        return v;
    }
    std::vector<std::uint32_t> read_u32(be::Buffer& b, std::uint64_t first, std::uint64_t n) const {
        std::vector<std::uint32_t> v(static_cast<std::size_t>(n));
        if (n > 0) q->read(b, 4 * first, 4 * n, v.data()).wait();
        return v;
    }
};

ParticleSet::ParticleSet(be::Device& device, std::uint32_t capacity) : p_(std::make_unique<Impl>(device, capacity, nullptr)) {}
ParticleSet::ParticleSet(be::Device& device, std::uint32_t capacity, be::Queue& queue) : p_(std::make_unique<Impl>(device, capacity, &queue)) {}
ParticleSet::~ParticleSet() = default;

std::vector<std::uint64_t> ParticleSet::create(std::span<const ParticleRecord> records) {
    Impl& s = *p_;
    s.sync();
    if (static_cast<std::uint64_t>(s.owned) + records.size() + s.ghosts > s.cap) s.overflow("creating particles", static_cast<std::uint64_t>(s.owned) + records.size(), s.ghosts);
    std::vector<ParticleRecord> v(records.begin(), records.end());
    std::vector<std::uint64_t> ids(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        v[i].id = s.next_id + i;
        ids[i] = v[i].id;
    }
    if (!v.empty() && s.any_id && v.front().id <= s.max_id) s.refuse_ids("the next id " + std::to_string(v.front().id) + " is not above the largest id " + std::to_string(s.max_id) + " (set_state with a next_id below the stored ids)");
    s.add_records(v);
    if (!v.empty()) s.note_max(v.back().id);
    return ids;
}

void ParticleSet::add(std::span<const ParticleRecord> records) {
    Impl& s = *p_;
    s.sync();
    if (static_cast<std::uint64_t>(s.owned) + records.size() + s.ghosts > s.cap) s.overflow("storing particles", static_cast<std::uint64_t>(s.owned) + records.size(), s.ghosts);
    for (std::size_t i = 1; i < records.size(); ++i)
        if (!(records[i - 1].id < records[i].id)) s.refuse_ids("the ids of added particles must be strictly ascending, got " + std::to_string(records[i - 1].id) + " then " + std::to_string(records[i].id));
    if (!records.empty() && s.any_id && records.front().id <= s.max_id)
        s.refuse_ids("the first added id " + std::to_string(records.front().id) + " is not above the largest stored id " + std::to_string(s.max_id));
    s.add_records(records);
    if (!records.empty()) s.note_max(records.back().id);
}

void ParticleSet::merge_arrivals(std::span<const ParticleRecord> arrivals, std::span<const GhostRecord> ghosts) {
    Impl& s = *p_;
    s.sync();
    const std::uint64_t owned_after = static_cast<std::uint64_t>(s.owned) + arrivals.size();
    if (owned_after + ghosts.size() > s.cap) s.overflow("exchange E2 unpack", owned_after, ghosts.size());
    for (std::size_t i = 1; i < arrivals.size(); ++i)
        if (!(arrivals[i - 1].id < arrivals[i].id)) throw Error(ErrorKind::InvalidArgument, "EXT-44: the arrivals of an exchange must be in strictly ascending id");
    const std::uint32_t na = static_cast<std::uint32_t>(arrivals.size());
    if (na > 0) {
        if (na > s.stage_cap) {
            s.stage = s.dev.allocate(be::BufferDesc{particle_layout(na).total});
            s.stage_cap = na;
        }
        s.write_soa(*s.stage, s.stage_cap, 0, to_soa(arrivals));
        be::Kernel& k = s.prog->kernel("ps_merge");
        k.set("src", *s.cur);
        k.set("sc", s.cap);
        k.set("stage", *s.stage);
        k.set("tc", s.stage_cap);
        k.set("dst", *s.alt);
        k.set("dc", s.cap);
        k.set("nown", s.owned);
        k.set("narr", na);
        k.set("dups", *s.ctr);
        const std::uint32_t zero[2] = {0, 0};
        s.q->write(*s.ctr, 4, 8, zero);
        s.launch("ps_merge", static_cast<std::uint64_t>(s.owned) + na);
        const std::vector<std::uint32_t> flags = s.read_u32(*s.ctr, 1, 2);
        if (flags[0] > 0) s.refuse_ids(std::to_string(flags[0]) + " arrival(s) carry the id of an owned particle; the merge is refused and the set is unchanged");
        if (flags[1] != 0)
            throw Error(ErrorKind::Internal, "EXT-44: exchange E2: the owned particles of the block are not in ascending id; the merge of the arrivals is refused and the set is unchanged");
        std::swap(s.cur, s.alt);
        s.owned += na;
        s.note_max(arrivals.back().id);
    }
    s.write_soa(*s.cur, s.cap, s.owned, to_soa(ghosts));
    s.ghosts = static_cast<std::uint32_t>(ghosts.size());
    if (s.ghosts > 0) s.had_ghosts = true;
    s.binned = false;
}

void ParticleSet::set_active(std::span<const std::uint64_t> ids, bool active) {
    Impl& s = *p_;
    s.sync();
    if (ids.empty() || s.owned == 0) return;
    std::vector<std::uint64_t> sorted(ids.begin(), ids.end());
    std::sort(sorted.begin(), sorted.end());
    const std::uint32_t n = static_cast<std::uint32_t>(sorted.size());
    if (n > s.ids_cap) {
        s.ids_buf = s.dev.allocate(be::BufferDesc{8ull * n});
        s.ids_cap = n;
    }
    s.q->write(*s.ids_buf, 0, 8ull * n, sorted.data());
    be::Kernel& k = s.prog->kernel("ps_set_active");
    k.set("b", *s.cur);
    k.set("cap", s.cap);
    k.set("ids", *s.ids_buf);
    k.set("nids", n);
    k.set("nown", s.owned);
    k.set("value", static_cast<std::uint32_t>(active ? 1 : 0));
    s.launch("ps_set_active", s.owned);
    s.q->finish();
    s.binned = false;
}

void ParticleSet::set_force(std::span<const std::uint64_t> ids, std::span<const std::array<float, 3>> forces) {
    Impl& s = *p_;
    if (ids.size() != forces.size()) throw Error(ErrorKind::InvalidArgument, "IO-26: set_force: " + std::to_string(ids.size()) + " ids, " + std::to_string(forces.size()) + " forces");
    if (ids.empty()) return;
    for (const std::uint64_t id : ids)
        if (id >= s.next_id) throw Error(ErrorKind::InvalidArgument, "IO-26: set_force: no particle has the id " + std::to_string(id) + " (the next id is " + std::to_string(s.next_id) + ")");
    std::vector<std::size_t> order(ids.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return ids[a] < ids[b]; });
    std::vector<std::uint64_t> sorted;
    std::vector<std::uint32_t> bits;
    for (std::size_t k = 0; k < order.size(); ++k) {
        const std::size_t i = order[k];
        const bool last = k + 1 == order.size() || ids[order[k + 1]] != ids[i];
        if (!last) continue;
        sorted.push_back(ids[i]);
        for (std::size_t c = 0; c < 3; ++c) {
            std::uint32_t u = 0;
            std::memcpy(&u, &forces[i][c], 4);
            bits.push_back(u);
        }
    }
    const std::uint32_t n = static_cast<std::uint32_t>(sorted.size());
    if (s.owned == 0) return;
    if (n > s.ids_cap) {
        s.ids_buf = s.dev.allocate(be::BufferDesc{8ull * n});
        s.ids_cap = n;
    }
    if (n > s.force_cap) {
        s.force_buf = s.dev.allocate(be::BufferDesc{12ull * n});
        s.force_cap = n;
    }
    s.q->write(*s.ids_buf, 0, 8ull * n, sorted.data());
    s.q->write(*s.force_buf, 0, 12ull * n, bits.data());
    be::Kernel& k = s.prog->kernel("ps_set_force");
    k.set("b", *s.cur);
    k.set("cap", s.cap);
    k.set("ids", *s.ids_buf);
    k.set("nids", n);
    k.set("fbits", *s.force_buf);
    k.set("nown", s.owned);
    s.launch("ps_set_force", s.owned);
    s.q->finish();
    s.binned = false;
}

void ParticleSet::compact_device() {
    Impl& s = *p_;
    be::Kernel& mark = s.prog->kernel("ps_mark_active");
    mark.set("b", *s.cur);
    mark.set("cap", s.cap);
    mark.set("flags", *s.flags);
    mark.set("nown", s.owned);
    s.launch("ps_mark_active", s.owned);
    s.exclusive_scan(*s.flags, *s.scan, *s.sums, s.owned);
    be::Kernel& info = s.prog->kernel("ps_compact_info");
    info.set("scan", *s.scan);
    info.set("flags", *s.flags);
    info.set("ctr", *s.ctr);
    info.set("nown", s.owned);
    s.launch_one("ps_compact_info");
    be::Kernel& sc = s.prog->kernel("ps_compact_scatter");
    sc.set("src", *s.cur);
    sc.set("dst", *s.alt);
    sc.set("cap", s.cap);
    sc.set("flags", *s.flags);
    sc.set("scan", *s.scan);
    sc.set("ctr", *s.ctr);
    sc.set("nown", s.owned);
    sc.set("nghost", s.ghosts);
    s.launch("ps_compact_scatter", static_cast<std::uint64_t>(s.owned) + s.ghosts);
    std::swap(s.cur, s.alt);
    s.binned = false;
}

std::uint32_t ParticleSet::compact() {
    Impl& s = *p_;
    s.sync();
    if (s.owned == 0) return 0;
    compact_device();
    s.q->finish();
    const std::uint32_t kept = s.read_u32(*s.ctr, 0, 1)[0];
    const std::uint32_t removed = s.owned - kept;
    s.owned = kept;
    return removed;
}

namespace {

constexpr std::uint32_t kE2Chunk = 64;

void unpack_record(const std::uint32_t* w, ParticleRecord& r) {
    r.id = static_cast<std::uint64_t>(w[0]) | (static_cast<std::uint64_t>(w[1]) << 32);
    for (int c = 0; c < 3; ++c) {
        std::memcpy(&r.index[c], &w[2 + c], 4);
        std::memcpy(&r.offset[c], &w[5 + c], 4);
        std::memcpy(&r.force[c], &w[8 + c], 4);
        std::memcpy(&r.u_prev[c], &w[11 + c], 4);
    }
    r.active = static_cast<std::uint8_t>(w[14] & 0xffu);
    r.kind = static_cast<std::uint8_t>((w[14] >> 8) & 0xffu);
    r.u_prev_valid = static_cast<std::uint8_t>((w[14] >> 16) & 0xffu);
}

void unpack_ghost(const std::uint32_t* w, GhostRecord& r) {
    r.id = static_cast<std::uint64_t>(w[0]) | (static_cast<std::uint64_t>(w[1]) << 32);
    for (int c = 0; c < 3; ++c) {
        std::memcpy(&r.index[c], &w[2 + c], 4);
        std::memcpy(&r.offset[c], &w[5 + c], 4);
        std::memcpy(&r.force[c], &w[8 + c], 4);
    }
}

}

E2Counts ParticleSet::e2_count(const E2Geometry& g) {
    Impl& s = *p_;
    s.sync();
    const std::uint32_t nb = g.blocks[0] * g.blocks[1] * g.blocks[2];
    std::vector<std::int32_t> w(14);
    for (int a = 0; a < 3; ++a) {
        w[a] = g.domain[a];
        w[3 + a] = g.periodic[a] ? 1 : 0;
        w[6 + a] = static_cast<std::int32_t>(g.blocks[a]);
        if (g.starts[a].size() != g.blocks[a] + 1ull) throw Error(ErrorKind::Internal, "EXT-44: the E2 geometry has " + std::to_string(g.starts[a].size()) + " block starts on axis " + std::to_string(a) + " for " + std::to_string(g.blocks[a]) + " blocks");
    }
    w[9] = static_cast<std::int32_t>(g.self);
    w[10] = g.reach_lo;
    w[11] = g.reach_hi;
    w[12] = g.ghosts ? 1 : 0;
    w[13] = static_cast<std::int32_t>(nb);
    for (int a = 0; a < 3; ++a) w.insert(w.end(), g.starts[a].begin(), g.starts[a].end());
    if (!s.e2_geo || w != s.e2_geo_host) {
        s.e2_geo = s.dev.allocate(be::BufferDesc{4ull * w.size()});
        s.q->write(*s.e2_geo, 0, 4ull * w.size(), w.data());
        s.q->finish();
        s.e2_geo_host = w;
    }
    const std::uint32_t nbt = 2 * nb + 2;
    E2Counts c;
    c.migrate.assign(nb, 0);
    c.ghost.assign(nb, 0);
    s.e2_nb = nb;
    s.e2_use_pre = g.ghosts_before_advection ? 1u : 0u;
    s.e2_nchunks = (s.owned + kE2Chunk - 1) / kE2Chunk;
    if (s.owned == 0) return c;
    if (!s.pre) s.pre = s.dev.allocate(be::BufferDesc{24ull * s.cap});
    if (!s.e2_cc || s.e2_cc_cap < static_cast<std::uint64_t>(s.e2_nchunks) * nbt) {
        s.e2_cc_cap = static_cast<std::uint64_t>(s.e2_nchunks) * nbt;
        s.e2_cc = s.dev.allocate(be::BufferDesc{4 * s.e2_cc_cap});
    }
    if (!s.e2_tot || s.e2_tot->size() < 4ull * nbt) {
        s.e2_tot = s.dev.allocate(be::BufferDesc{4ull * nbt});
        s.e2_base = s.dev.allocate(be::BufferDesc{4ull * nbt});
    }
    {
        be::Kernel& k = s.prog->kernel("ps_e2_count");
        k.set("b", *s.cur);
        k.set("pre", *s.pre);
        k.set("cap", s.cap);
        k.set("geo", *s.e2_geo);
        k.set("cc", *s.e2_cc);
        k.set("nown", s.owned);
        k.set("nchunks", s.e2_nchunks);
        k.set("use_pre", s.e2_use_pre);
        s.launch("ps_e2_count", s.e2_nchunks);
    }
    {
        be::Kernel& k = s.prog->kernel("ps_e2_scan");
        k.set("cc", *s.e2_cc);
        k.set("tot", *s.e2_tot);
        k.set("nchunks", s.e2_nchunks);
        k.set("nbt", nbt);
        s.launch("ps_e2_scan", nbt);
    }
    {
        be::Kernel& k = s.prog->kernel("ps_e2_base");
        k.set("tot", *s.e2_tot);
        k.set("base", *s.e2_base);
        k.set("nb", nb);
        s.launch_one("ps_e2_base");
    }
    const std::vector<std::uint32_t> tot = s.read_u32(*s.e2_tot, 0, nbt);
    for (std::uint32_t d = 0; d < nb; ++d) {
        c.migrate[d] = tot[d];
        c.ghost[d] = tot[nb + d];
    }
    c.kept = tot[2 * nb];
    c.inactive = tot[2 * nb + 1];
    return c;
}

E2Records ParticleSet::e2_extract(const E2Counts& c) {
    Impl& s = *p_;
    const std::uint32_t nb = s.e2_nb;
    E2Records r;
    r.migrate.resize(nb);
    r.ghost.resize(nb);
    if (s.owned == 0) return r;
    std::uint64_t total = 0;
    for (std::uint32_t d = 0; d < nb; ++d) total += static_cast<std::uint64_t>(c.migrate[d]) + c.ghost[d];
    if (!s.e2_out || s.e2_out_cap < total) {
        s.e2_out_cap = std::max<std::uint64_t>(total, 64);
        s.e2_out = s.dev.allocate(be::BufferDesc{64ull * s.e2_out_cap});
    }
    {
        be::Kernel& k = s.prog->kernel("ps_e2_fill");
        k.set("b", *s.cur);
        k.set("dst", *s.alt);
        k.set("pre", *s.pre);
        k.set("cap", s.cap);
        k.set("geo", *s.e2_geo);
        k.set("cc", *s.e2_cc);
        k.set("base", *s.e2_base);
        k.set("out", *s.e2_out);
        k.set("nown", s.owned);
        k.set("nchunks", s.e2_nchunks);
        k.set("use_pre", s.e2_use_pre);
        s.launch("ps_e2_fill", s.e2_nchunks);
    }
    std::swap(s.cur, s.alt);
    s.owned = c.kept;
    s.ghosts = 0;
    s.binned = false;
    if (total == 0) return r;
    std::vector<std::uint32_t> words(16 * total);
    s.q->read(*s.e2_out, 0, 64 * total, words.data()).wait();
    std::uint64_t at = 0;
    for (std::uint32_t d = 0; d < nb; ++d) {
        r.migrate[d].resize(c.migrate[d]);
        for (std::uint32_t i = 0; i < c.migrate[d]; ++i) unpack_record(&words[16 * (at++)], r.migrate[d][i]);
    }
    for (std::uint32_t d = 0; d < nb; ++d) {
        r.ghost[d].resize(c.ghost[d]);
        for (std::uint32_t i = 0; i < c.ghost[d]; ++i) unpack_ghost(&words[16 * (at++)], r.ghost[d][i]);
    }
    return r;
}

void ParticleSet::keep_positions() {
    Impl& s = *p_;
    if (!s.pre) s.pre = s.dev.allocate(be::BufferDesc{24ull * s.cap});
    (void)s.q->copy(*s.cur, 8ull * s.cap, *s.pre, 0, 24ull * s.cap);
}

backend::Event ParticleSet::e2_single() {
    Impl& s = *p_;
    if (s.ghosts != 0) throw Error(ErrorKind::Internal, "EXT-44: e2_single on a set with ghost copies");
    if (s.owned > 0) {
        compact_device();
        s.owned_stale = true;
    }
    be::Kernel& z = s.prog->kernel("ps_fill_zero");
    z.set("a", *s.flags);
    z.set("n", std::uint32_t{0});
    return s.q->launch(z, be::Launch{});
}

void ParticleSet::bin(const BinGrid& grid, BinOptions options) {
    Impl& s = *p_;
    const std::uint64_t cells = static_cast<std::uint64_t>(grid.extent[0]) * grid.extent[1] * grid.extent[2];
    if (cells == 0 || cells >= 0xffffffffull) throw Error(ErrorKind::InvalidArgument, "EXT-44: the bin grid has " + std::to_string(cells) + " cells");
    std::uint64_t mult = 1;
    for (int a = 0; a < 3; ++a)
        if (grid.periodic[a] && grid.domain[a] > 0) mult *= (grid.extent[a] + static_cast<std::uint64_t>(grid.domain[a]) - 1) / static_cast<std::uint64_t>(grid.domain[a]);
    const std::uint64_t slot_cap = static_cast<std::uint64_t>(s.cap) * mult;
    if (!s.bin_counts || cells != s.bin_cells || slot_cap != s.bin_slot_cap) {
        s.bin_counts = s.dev.allocate(be::BufferDesc{4 * (cells + 1)});
        s.bin_start = s.dev.allocate(be::BufferDesc{4 * (cells + 1)});
        s.bin_sums = s.dev.allocate(be::BufferDesc{4 * ((cells + 1) / kParticleScanChunk + 2)});
        s.bin_slots = s.dev.allocate(be::BufferDesc{4ull * slot_cap});
        s.bin_tmp = s.dev.allocate(be::BufferDesc{4ull * slot_cap});
        s.bin_cells = cells;
        s.bin_slot_cap = slot_cap;
    }
    s.grid = grid;
    const std::uint32_t ncells = static_cast<std::uint32_t>(cells);
    const std::uint32_t ntotal = s.owned + s.ghosts;
    auto zero_counts = [&] {
        be::Kernel& z = s.prog->kernel("ps_fill_zero");
        z.set("a", *s.bin_counts);
        z.set("n", ncells + 1);
        s.launch("ps_fill_zero", ncells + 1ull);
    };
    auto set_grid = [&](be::Kernel& k) {
        k.set("lx", grid.lo[0]);
        k.set("ly", grid.lo[1]);
        k.set("lz", grid.lo[2]);
        k.set("ex", grid.extent[0]);
        k.set("ey", grid.extent[1]);
        k.set("ez", grid.extent[2]);
        k.set("dx", grid.domain[0]);
        k.set("dy", grid.domain[1]);
        k.set("dz", grid.domain[2]);
        k.set("pmask", static_cast<std::uint32_t>((grid.periodic[0] ? 1u : 0u) | (grid.periodic[1] ? 2u : 0u) | (grid.periodic[2] ? 4u : 0u)));
        k.set("highest", static_cast<std::uint32_t>(options.highest_storage_cell_only ? 1u : 0u));
    };
    zero_counts();
    {
        be::Kernel& k = s.prog->kernel("ps_bin_count");
        k.set("b", *s.cur);
        k.set("cap", s.cap);
        k.set("counts", *s.bin_counts);
        k.set("ntotal", ntotal);
        set_grid(k);
        s.launch("ps_bin_count", ntotal);
    }
    s.exclusive_scan(*s.bin_counts, *s.bin_start, *s.bin_sums, ncells + 1);
    zero_counts();
    {
        be::Kernel& k = s.prog->kernel("ps_bin_scatter");
        k.set("b", *s.cur);
        k.set("cap", s.cap);
        k.set("start", *s.bin_start);
        k.set("cursor", *s.bin_counts);
        k.set("slots", *s.bin_slots);
        k.set("ntotal", ntotal);
        set_grid(k);
        s.launch("ps_bin_scatter", ntotal);
    }
    if (options.sort_by_id) {
        be::Kernel& k = s.prog->kernel("ps_bin_sort");
        k.set("b", *s.cur);
        k.set("cap", s.cap);
        k.set("start", *s.bin_start);
        k.set("slots", *s.bin_slots);
        k.set("tmp", *s.bin_tmp);
        k.set("ncells", ncells);
        s.launch("ps_bin_sort", ncells);
    }
    s.q->flush();
    s.binned = true;
}

Bins ParticleSet::read_bins() const {
    const Impl& s = *p_;
    if (!s.binned) throw Error(ErrorKind::Internal, "EXT-44: read_bins before bin");
    Bins b;
    b.start = s.read_u32(*s.bin_start, 0, s.bin_cells + 1);
    const std::uint32_t total = b.start.back();
    const std::vector<std::uint32_t> slots = s.read_u32(*s.bin_slots, 0, total);
    const std::vector<std::uint64_t> ids = s.read_u64(*s.cur, 0, static_cast<std::uint64_t>(s.owned) + s.ghosts);
    b.ids.reserve(total);
    for (const std::uint32_t slot : slots) b.ids.push_back(ids[slot]);
    return b;
}

ParticleSet::PassView ParticleSet::pass_view() {
    Impl& s = *p_;
    s.binned = false;
    return PassView{*s.q, *s.cur, *s.state_buf, s.cap, s.owned, s.carries_force};
}

bool ParticleSet::spreads_force() const { return p_->carries_force || p_->had_ghosts; }

ParticleSet::GatherView ParticleSet::gather_view() {
    Impl& s = *p_;
    if (!s.binned) throw Error(ErrorKind::Internal, "EXT-44: the spreading gather runs before the binning of the current positions");
    return GatherView{*s.q, *s.cur, *s.bin_start, *s.bin_slots, s.cap, s.owned};
}

namespace {
std::uint64_t sample_particle_bytes(SampleSpec s) { return 8 + 12 + 12 + 1 + (s.kind ? 1u : 0u) + (s.force ? 12u : 0u) + (s.u_prev ? 13u : 0u); }
constexpr std::uint64_t kSampleHeader = 8;
}

std::uint64_t ParticleSet::sample_buffer_bytes(std::uint32_t capacity, std::uint32_t slots, SampleSpec spec) {
    return static_cast<std::uint64_t>(slots) * (kSampleHeader + static_cast<std::uint64_t>(capacity) * sample_particle_bytes(spec));
}

std::size_t ParticleSet::sample_open(std::uint32_t slots, SampleSpec spec) {
    Impl& s = *p_;
    if (slots == 0) throw Error(ErrorKind::InvalidArgument, "IO-26: a sampler needs at least one slot");
    Impl::Sampler sm;
    sm.spec = spec;
    sm.slots = slots;
    sm.buf = s.dev.allocate(be::BufferDesc{sample_buffer_bytes(s.cap, slots, spec)});
    s.samplers.push_back(std::move(sm));
    return s.samplers.size() - 1;
}

std::uint32_t ParticleSet::sample_pending(std::size_t sampler) const { return static_cast<std::uint32_t>(p_->samplers.at(sampler).pending.size()); }

void ParticleSet::sample_take(std::size_t sampler, std::uint64_t step) {
    Impl& s = *p_;
    Impl::Sampler& sm = s.samplers.at(sampler);
    if (sm.pending.size() >= sm.slots) throw Error(ErrorKind::Internal, "IO-26: the sample buffer is full (" + std::to_string(sm.slots) + " samples pending): the caller flushes first");
    const std::uint32_t b = s.owned;
    const bool stale = s.owned_stale;
    std::uint64_t off = sm.used;
    if (stale) (void)s.q->copy(*s.ctr, 0, *sm.buf, off, 4);
    off += kSampleHeader;
    const ParticleLayout L = particle_layout(s.cap);
    const auto cp = [&](std::uint64_t src, std::uint64_t width) {
        if (b == 0) return;
        (void)s.q->copy(*s.cur, src, *sm.buf, off, width * b);
        off += width * b;
    };
    cp(L.id, 8);
    for (std::uint64_t c = 0; c < 3; ++c) cp(L.index + 4ull * s.cap * c, 4);
    for (std::uint64_t c = 0; c < 3; ++c) cp(L.offset + 4ull * s.cap * c, 4);
    cp(L.active, 1);
    if (sm.spec.kind) cp(L.kind, 1);
    if (sm.spec.force)
        for (std::uint64_t c = 0; c < 3; ++c) cp(L.force + 4ull * s.cap * c, 4);
    if (sm.spec.u_prev) {
        for (std::uint64_t c = 0; c < 3; ++c) cp(L.u_prev + 4ull * s.cap * c, 4);
        cp(L.valid, 1);
    }
    s.q->flush();
    sm.used += kSampleHeader + static_cast<std::uint64_t>(b) * sample_particle_bytes(sm.spec);
    sm.pending.push_back({step, b, stale});
}

std::vector<SampledStep> ParticleSet::sample_flush(std::size_t sampler) {
    Impl& s = *p_;
    Impl::Sampler& sm = s.samplers.at(sampler);
    std::vector<SampledStep> out;
    if (sm.pending.empty()) return out;
    s.check();
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(sm.used));
    s.q->read(*sm.buf, 0, sm.used, raw.data()).wait();
    std::uint64_t off = 0;
    for (const Impl::Sampler::Meta& m : sm.pending) {
        SampledStep st;
        st.step = m.step;
        std::uint32_t count = m.bound;
        if (m.stale) {
            std::memcpy(&count, raw.data() + off, 4);
            if (count > m.bound) throw Error(ErrorKind::Internal, "IO-26: the owned count on the device exceeds the bound of the sample");
        }
        off += kSampleHeader;
        const std::uint8_t* base = raw.data() + off;
        const std::uint64_t b = m.bound;
        st.owned.resize(count);
        const auto at = [&](std::uint64_t array_offset, std::uint64_t width, std::uint64_t i) { return base + array_offset + width * i; };
        std::uint64_t a = 0;
        const std::uint64_t o_id = a;
        a += 8 * b;
        std::uint64_t o_idx[3], o_off[3];
        for (int c = 0; c < 3; ++c, a += 4 * b) o_idx[c] = a;
        for (int c = 0; c < 3; ++c, a += 4 * b) o_off[c] = a;
        const std::uint64_t o_act = a;
        a += b;
        std::uint64_t o_kind = 0, o_force[3] = {}, o_up[3] = {}, o_valid = 0;
        if (sm.spec.kind) {
            o_kind = a;
            a += b;
        }
        if (sm.spec.force)
            for (int c = 0; c < 3; ++c, a += 4 * b) o_force[c] = a;
        if (sm.spec.u_prev) {
            for (int c = 0; c < 3; ++c, a += 4 * b) o_up[c] = a;
            o_valid = a;
            a += b;
        }
        for (std::uint32_t i = 0; i < count; ++i) {
            ParticleRecord& r = st.owned[i];
            r = ParticleRecord{};
            std::memcpy(&r.id, at(o_id, 8, i), 8);
            for (std::size_t c = 0; c < 3; ++c) {
                std::memcpy(&r.index[c], at(o_idx[c], 4, i), 4);
                std::memcpy(&r.offset[c], at(o_off[c], 4, i), 4);
                if (sm.spec.force) std::memcpy(&r.force[c], at(o_force[c], 4, i), 4);
                if (sm.spec.u_prev) std::memcpy(&r.u_prev[c], at(o_up[c], 4, i), 4);
            }
            r.active = *at(o_act, 1, i);
            if (sm.spec.kind) r.kind = *at(o_kind, 1, i);
            if (sm.spec.u_prev) r.u_prev_valid = *at(o_valid, 1, i);
        }
        std::stable_sort(st.owned.begin(), st.owned.end(), [](const ParticleRecord& x, const ParticleRecord& y) { return x.id < y.id; });
        off += b * sample_particle_bytes(sm.spec);
        out.push_back(std::move(st));
    }
    sm.pending.clear();
    sm.used = 0;
    return out;
}

std::uint32_t ParticleSet::owned_count() const {
    p_->sync();
    return p_->owned;
}
ParticleSet::RenderView ParticleSet::render_view() const { return RenderView{*p_->cur, p_->owned, p_->cap}; }
std::uint32_t ParticleSet::ghost_count() const { return p_->ghosts; }
std::uint32_t ParticleSet::capacity() const { return p_->cap; }

void ParticleSet::set_read_guard(std::function<void()> guard) { p_->guard = std::move(guard); }

std::vector<ParticleRecord> ParticleSet::read_slots() const {
    p_->check();
    p_->sync();
    return to_records(p_->read_soa(*p_->cur, 0, p_->owned));
}

std::vector<ParticleRecord> ParticleSet::read_owned() const {
    std::vector<ParticleRecord> v = read_slots();
    std::stable_sort(v.begin(), v.end(), [](const ParticleRecord& a, const ParticleRecord& b) { return a.id < b.id; });
    return v;
}

std::vector<GhostRecord> ParticleSet::read_ghosts() const {
    p_->check();
    p_->sync();
    return to_ghosts(p_->read_soa(*p_->cur, p_->owned, p_->ghosts));
}

std::array<std::uint64_t, 3> ParticleSet::counters() const {
    p_->check();
    const std::vector<std::uint64_t> v = p_->read_u64(*p_->state_buf, 0, 3);
    return {v[0], v[1], v[2]};
}

ParticleState ParticleSet::state() const {
    p_->check();
    const std::vector<std::uint64_t> v = p_->read_u64(*p_->state_buf, 0, 9);
    ParticleState st;
    st.next_id = p_->next_id;
    for (int k = 0; k < 3; ++k) {
        st.lost_count[k] = v[k];
        st.lost_force[k] = Fixed128::from_limbs(v[3 + 2 * k], v[4 + 2 * k]);
    }
    return st;
}

void ParticleSet::set_state(const ParticleState& st) {
    std::uint64_t v[9];
    for (int k = 0; k < 3; ++k) {
        v[k] = st.lost_count[k];
        v[3 + 2 * k] = st.lost_force[k].lo();
        v[4 + 2 * k] = static_cast<std::uint64_t>(st.lost_force[k].hi());
    }
    p_->q->write(*p_->state_buf, 0, sizeof v, v);
    p_->q->finish();
    p_->next_id = st.next_id;
}

ParticleImage ParticleSet::checkpoint_image() const {
    ParticleImage img;
    img.owned = read_owned();
    img.state = state();
    return img;
}

void ParticleSet::restore(const ParticleImage& image) {
    Impl& s = *p_;
    if (image.owned.size() > s.cap) s.overflow("restoring a checkpoint", image.owned.size(), 0);
    std::vector<ParticleRecord> v = image.owned;
    std::vector<std::uint64_t> ids;
    ids.reserve(v.size());
    for (const ParticleRecord& r : v) ids.push_back(r.id);
    if (!image.allow_unsorted_owned)
        for (std::size_t i = 1; i < ids.size(); ++i)
            if (ids[i - 1] > ids[i])
                throw Error(ErrorKind::InvalidArgument, "IO-20: the owned particles of the image are not in ascending id (id " + std::to_string(ids[i]) + " after " + std::to_string(ids[i - 1]) +
                                                            "); the array order of a restore is the order of the image and must be the ascending order of an uninterrupted run (EXT-48); the set is unchanged");
    std::sort(ids.begin(), ids.end());
    for (std::size_t i = 1; i < ids.size(); ++i)
        if (ids[i - 1] == ids[i]) s.refuse_ids("the checkpoint image holds the particle id " + std::to_string(ids[i]) + " twice");
    if (!ids.empty() && image.state.next_id <= ids.back())
        s.refuse_ids("the next_id " + std::to_string(image.state.next_id) + " of the checkpoint image is not above its largest particle id " + std::to_string(ids.back()));
    s.owned_stale = false;
    s.owned = 0;
    s.ghosts = 0;
    s.carries_force = s.had_ghosts = false;
    s.add_records(v);
    set_state(image.state);
    s.any_id = !v.empty();
    s.max_id = v.empty() ? 0 : ids.back();
    s.binned = false;
}

}
