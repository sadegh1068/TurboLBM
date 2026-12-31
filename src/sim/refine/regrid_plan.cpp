#include "sim/refine/regrid_plan.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#include "base/error.hpp"
#include "model/assembler/tile_links.hpp"

namespace turbolbm::sim::refine {

namespace {

using Index3 = std::array<std::uint32_t, 3>;

[[noreturn]] void fail(ErrorKind kind, const std::string& what) { throw Error(kind, "regrid plan: " + what); }

void check(const PlanSpec& s) {
    if (s.dim != 2 && s.dim != 3) fail(ErrorKind::Configuration, "the dimension must be 2 or 3");
    if (s.block < 4 || s.block % 2 != 0) fail(ErrorKind::Configuration, "the block size must be even and at least 4");
    if (s.levels < 1) fail(ErrorKind::Configuration, "at least one level is needed");
    if (s.capacity.size() != s.levels) fail(ErrorKind::Configuration, "one capacity per level is needed");
    if (s.eligible.size() > s.levels) fail(ErrorKind::Configuration, "more eligibility tables than levels");
    std::uint64_t count = 1;
    for (int a = 0; a < s.dim; ++a) {
        const std::uint32_t n = s.root[a];
        if (n == 0 || n % s.block != 0) fail(ErrorKind::Configuration, "the root shape must be a multiple of the block size on axis " + std::to_string(a));
        count *= n / s.block;
        if (count > std::numeric_limits<std::uint32_t>::max()) fail(ErrorKind::Configuration, "too many candidate blocks for a 32-bit id");
    }
    for (std::uint32_t l = 1; l <= s.levels; ++l) {
        if (l > 1) count <<= s.dim;
        if (count > std::numeric_limits<std::uint32_t>::max()) fail(ErrorKind::Configuration, "too many candidate blocks for a 32-bit id on level " + std::to_string(l));
        if (l <= s.eligible.size() && !s.eligible[l - 1].empty() && s.eligible[l - 1].size() != count)
            fail(ErrorKind::Configuration, "the eligibility table of level " + std::to_string(l) + " does not have one byte per candidate");
    }
}

/* One bit per candidate: a level can have millions of them. */
class Bits {
public:
    explicit Bits(std::size_t n) : words_((n + 63) / 64) {}
    bool test(std::uint32_t i) const { return ((words_[i >> 6] >> (i & 63u)) & 1u) != 0; }
    /* true when the bit was clear */
    bool set(std::uint32_t i) {
        const std::uint64_t bit = std::uint64_t{1} << (i & 63u);
        const bool fresh = (words_[i >> 6] & bit) == 0;
        words_[i >> 6] |= bit;
        return fresh;
    }

private:
    std::vector<std::uint64_t> words_;
};

struct Grid {
    Index3 n{};
    std::uint32_t count = 0;

    Index3 at(std::uint32_t id) const { return {id % n[0], id / n[0] % n[1], id / n[0] / n[1]}; }
    std::uint32_t id(const Index3& c) const { return c[0] + n[0] * (c[1] + n[1] * c[2]); }
};

Grid grid_of(const PlanSpec& s, std::uint32_t level) {
    Grid g;
    g.n = s.candidates(level);
    g.count = g.n[0] * g.n[1] * g.n[2];
    return g;
}

/* c moved by d in {-1, 0, 1} on an axis with n blocks; false when nothing lies beyond the end */
bool step(std::uint32_t& c, int d, std::uint32_t n, bool periodic) {
    if (d < 0 && c == 0) {
        if (!periodic) return false;
        c = n - 1;
    } else if (d > 0 && c == n - 1) {
        if (!periodic) return false;
        c = 0;
    } else {
        c = static_cast<std::uint32_t>(static_cast<std::int64_t>(c) + d);
    }
    return true;
}

struct Parents {
    std::array<std::uint32_t, 8> id{};
    std::uint32_t count = 0;
    const std::uint32_t* begin() const { return id.data(); }
    const std::uint32_t* end() const { return id.data() + count; }
};

/* The tiles of the level below that hold the block of candidate `id` grown by 2 cells. The block is one half of its parent on every axis, so the 2 cells reach the neighbour of the parent on the side of that half only. */
Parents parents_of(const PlanSpec& s, const Grid& fine, const Grid& coarse, std::uint32_t id) {
    const Index3 c = fine.at(id);
    std::array<std::array<std::uint32_t, 2>, 3> p{};
    std::array<std::uint32_t, 3> np{1, 1, 1};
    for (int a = 0; a < s.dim; ++a) {
        p[a][0] = c[a] / 2;
        std::uint32_t q = p[a][0];
        if (step(q, c[a] % 2 == 0 ? -1 : 1, coarse.n[a], s.periodic[a]) && q != p[a][0]) p[a][np[a]++] = q;
    }
    Parents out;
    for (std::uint32_t z = 0; z < np[2]; ++z)
        for (std::uint32_t y = 0; y < np[1]; ++y)
            for (std::uint32_t x = 0; x < np[0]; ++x) out.id[out.count++] = coarse.id({p[0][x], p[1][y], p[2][z]});
    return out;
}

/* Whether a tile can exist at all: it is eligible, and so are all the tiles that it needs down to level 1. */
class Existence {
public:
    Existence(const PlanSpec& s, const std::vector<Grid>& grids) : s_(s), grids_(grids) {
        bool any = false;
        for (std::uint32_t l = 1; l <= s.levels; ++l) {
            any = any || (l <= s.eligible.size() && !s.eligible[l - 1].empty());
            limited_.push_back(any);
            known_.emplace_back(any ? grids[l - 1].count : 0);
            yes_.emplace_back(any ? grids[l - 1].count : 0);
        }
    }
    bool operator()(std::uint32_t level, std::uint32_t id) {
        const std::size_t i = level - 1;
        if (!limited_[i]) return true;
        if (!known_[i].set(id)) return yes_[i].test(id);
        bool ok = i >= s_.eligible.size() || s_.eligible[i].empty() || s_.eligible[i][id] != 0;
        if (ok && level > 1)
            for (const std::uint32_t p : parents_of(s_, grids_[i], grids_[i - 1], id))
                if (!(*this)(level - 1, p)) {
                    ok = false;
                    break;
                }
        if (ok) yes_[i].set(id);
        return ok;
    }

private:
    const PlanSpec& s_;
    const std::vector<Grid>& grids_;
    std::vector<bool> limited_;
    std::vector<Bits> known_, yes_;
};

/* Why a tile asks for a slot, in the order in which slots are given: a full level gives up idle tiles before it refuses a wanted one. */
enum class Claim : std::uint8_t { held, wanted, idle, none };

/* A candidate that asks for a slot, or a tile in use whose dwell time is over (Claim::none): it stays only as the parent of another tile. */
struct Node {
    std::uint32_t id = 0;
    std::uint32_t idle = 0;
    float value = 0.0f;
    Claim claim = Claim::none;
    bool wanted = false;
};

/* Nesting, eligibility and capacity for the tiles that each level asks for (sorted by id). A slot is given to a tile together with the parents that it still lacks, or not at all.
   A request that finds too few slots can never fit later in the same plan: a tile added there takes one slot and spares the request one at most. So one walk is enough. */
std::vector<LevelPlan> solve(const PlanSpec& s, const std::vector<Grid>& grids, const std::vector<std::vector<Node>>& nodes) {
    std::vector<LevelPlan> plan(s.levels);
    Existence can_exist(s, grids);

    struct Request {
        Claim claim;
        float value;
        std::uint32_t level, id;
        bool wanted;
    };
    std::vector<Request> requests;
    for (std::uint32_t l = 1; l <= s.levels; ++l)
        for (const Node& n : nodes[l - 1]) {
            if (n.claim == Claim::none) continue;
            if (can_exist(l, n.id)) requests.push_back({n.claim, n.value, l, n.id, n.wanted});
            else if (n.wanted) ++plan[l - 1].blocked;
        }
    std::sort(requests.begin(), requests.end(), [](const Request& a, const Request& b) {
        if (a.claim != b.claim) return a.claim < b.claim;
        if (a.value != b.value) return a.value > b.value;
        return a.level != b.level ? a.level < b.level : a.id < b.id;
    });

    std::vector<Bits> on, refused;
    for (const Grid& g : grids) {
        on.emplace_back(g.count);
        refused.emplace_back(g.count);
    }
    std::vector<std::vector<std::uint32_t>> tiles(s.levels), refused_ids(s.levels), lacks(s.levels);
    for (const Request& r : requests) {
        if (on[r.level - 1].test(r.id)) continue;
        for (auto& v : lacks) v.clear();
        lacks[r.level - 1].push_back(r.id);
        for (std::uint32_t l = r.level; l > 1; --l)
            for (const std::uint32_t c : lacks[l - 1])
                for (const std::uint32_t q : parents_of(s, grids[l - 1], grids[l - 2], c)) {
                    auto& v = lacks[l - 2];
                    if (!on[l - 2].test(q) && std::find(v.begin(), v.end(), q) == v.end()) v.push_back(q);
                }
        const auto fits = [&](std::uint32_t l) { return tiles[l - 1].size() + lacks[l - 1].size() <= s.capacity[l - 1]; };
        bool all = true;
        for (std::uint32_t l = 1; l <= r.level; ++l) all = all && fits(l);
        if (all) {
            for (std::uint32_t l = 1; l <= r.level; ++l)
                for (const std::uint32_t id : lacks[l - 1]) {
                    on[l - 1].set(id);
                    tiles[l - 1].push_back(id);
                }
            continue;
        }
        if (r.claim == Claim::idle) continue;
        /* `dropped` names the levels that are short: a parent counts when its own level has no room or when a parent of its own counts, not when only the level of its child is full. */
        const auto refuse = [&](std::uint32_t l, std::uint32_t id) {
            if (refused[l - 1].set(id)) refused_ids[l - 1].push_back(id);
        };
        for (std::uint32_t l = 1; l < r.level; ++l)
            for (const std::uint32_t id : lacks[l - 1]) {
                bool counts = !fits(l);
                if (l > 1)
                    for (const std::uint32_t q : parents_of(s, grids[l - 1], grids[l - 2], id)) counts = counts || (!on[l - 2].test(q) && refused[l - 2].test(q));
                if (counts) refuse(l, id);
            }
        if (r.wanted) refuse(r.level, r.id);
    }

    for (std::uint32_t l = 1; l <= s.levels; ++l) {
        LevelPlan& out = plan[l - 1];
        for (const std::uint32_t id : refused_ids[l - 1])
            if (!on[l - 1].test(id)) ++out.dropped;
        std::vector<std::uint32_t>& ids = tiles[l - 1];
        std::sort(ids.begin(), ids.end());
        auto n = nodes[l - 1].begin();
        for (const std::uint32_t id : ids) {
            while (n != nodes[l - 1].end() && n->id < id) ++n;
            out.tiles.emplace_hint(out.tiles.end(), id, n != nodes[l - 1].end() && n->id == id ? n->idle : 0u);
        }
    }
    return plan;
}

std::vector<Grid> grids_of(const PlanSpec& s) {
    std::vector<Grid> g;
    for (std::uint32_t l = 1; l <= s.levels; ++l) g.push_back(grid_of(s, l));
    return g;
}

void check_id(std::uint32_t id, const Grid& g, std::uint32_t level) {
    if (id >= g.count) fail(ErrorKind::InvalidArgument, "candidate " + std::to_string(id) + " is outside level " + std::to_string(level));
}

/* Marks the block `id` and its neighbours that the bits of `reach` point to. */
template <class Mark>
void scatter(const PlanSpec& s, const Grid& g, std::uint32_t id, std::uint32_t reach, Mark&& mark) {
    reach &= s.dim == 2 ? 0x3FE00u : 0x7FFFFFFu;
    if (reach == 0) return;
    const Index3 c = g.at(id);
    bool inner = true;
    for (int a = 0; a < s.dim; ++a) inner = inner && c[a] > 0 && c[a] + 1 < g.n[a];
    for (int bit = 0; bit < 27; ++bit) {
        if (((reach >> bit) & 1u) == 0) continue;
        const std::array<int, 3> d{bit % 3 - 1, bit / 3 % 3 - 1, bit / 9 - 1};
        if (inner) {
            mark(static_cast<std::uint32_t>(static_cast<std::int64_t>(id) + d[0] + std::int64_t{g.n[0]} * (d[1] + std::int64_t{g.n[1]} * d[2])));
            continue;
        }
        Index3 b = c;
        bool inside = true;
        for (int a = 0; a < s.dim; ++a) inside = inside && step(b[a], d[a], g.n[a], s.periodic[a]);
        if (inside) mark(g.id(b));
    }
}

/* The maximum flow from a source to a sink over nodes with links in both directions (Dinic). The links of a node to the source and to the sink are its two capacities. */
class Flow {
public:
    using Amount = std::int64_t;
    static constexpr Amount kInfinite = std::numeric_limits<Amount>::max() / 4;

    explicit Flow(std::size_t nodes) : from_source(nodes), to_sink(nodes), first_(nodes, kEnd) {}
    void link(std::uint32_t a, std::uint32_t b, Amount forth, Amount back) {
        links_.push_back({b, first_[a], forth});
        first_[a] = static_cast<std::uint32_t>(links_.size() - 1);
        links_.push_back({a, first_[b], back});
        first_[b] = static_cast<std::uint32_t>(links_.size() - 1);
    }
    /* The nodes on the side of the source after the maximum flow, the smallest such set. */
    std::vector<std::uint32_t> cut() {
        for (std::size_t v = 0; v < first_.size(); ++v) {
            const Amount f = std::min(from_source[v], to_sink[v]);
            from_source[v] -= f;
            to_sink[v] -= f;
        }
        while (ranks()) {
            at_ = first_;
            for (const std::uint32_t v : order_) {
                if (from_source[v] == 0) break;
                from_source[v] -= push(v, from_source[v]);
            }
        }
        return order_;
    }

    std::vector<Amount> from_source, to_sink;

private:
    static constexpr std::uint32_t kEnd = 0xFFFFFFFFu;
    struct Link {
        std::uint32_t to, next;
        Amount room;
    };

    bool ranks() {
        rank_.assign(first_.size(), kEnd);
        order_.clear();
        bool sink = false;
        for (std::uint32_t v = 0; v < first_.size(); ++v)
            if (from_source[v] > 0) {
                rank_[v] = 0;
                order_.push_back(v);
            }
        for (std::size_t i = 0; i < order_.size(); ++i) {
            const std::uint32_t v = order_[i];
            sink = sink || to_sink[v] > 0;
            for (std::uint32_t l = first_[v]; l != kEnd; l = links_[l].next)
                if (links_[l].room > 0 && rank_[links_[l].to] == kEnd) {
                    rank_[links_[l].to] = rank_[v] + 1;
                    order_.push_back(links_[l].to);
                }
        }
        return sink;
    }
    /* Sends up to `amount` from a node to the sink along rising ranks. The path is a list of links, not a recursion: it can be as long as the grid. */
    Amount push(std::uint32_t start, Amount amount) {
        Amount sent = 0;
        std::vector<std::uint32_t>& path = path_;
        path.clear();
        std::uint32_t v = start;
        while (sent < amount) {
            if (to_sink[v] > 0) {
                Amount f = std::min(amount - sent, to_sink[v]);
                for (const std::uint32_t l : path) f = std::min(f, links_[l].room);
                to_sink[v] -= f;
                sent += f;
                std::size_t keep = path.size();
                for (std::size_t i = path.size(); i-- > 0;) {
                    links_[path[i]].room -= f;
                    links_[path[i] ^ 1u].room += f;
                    if (links_[path[i]].room == 0) keep = i;
                }
                if (keep < path.size()) {
                    v = links_[path[keep] ^ 1u].to;
                    path.resize(keep);
                }
                continue;
            }
            std::uint32_t& l = at_[v];
            while (l != kEnd && (links_[l].room == 0 || rank_[links_[l].to] != rank_[v] + 1)) l = links_[l].next;
            if (l != kEnd) {
                path.push_back(l);
                v = links_[l].to;
            } else {
                if (path.empty()) break;
                v = links_[path.back() ^ 1u].to;
                path.pop_back();
                at_[v] = links_[at_[v]].next;
            }
        }
        return sent;
    }

    std::vector<Link> links_;
    std::vector<std::uint32_t> first_, at_, rank_, order_, path_;
};

}

std::array<std::uint32_t, 3> PlanSpec::candidates(std::uint32_t level) const {
    std::array<std::uint32_t, 3> n{1, 1, 1};
    for (int a = 0; a < dim; ++a) n[a] = root[a] / block << (level - 1);
    return n;
}

std::vector<LevelPlan> plan_regrid(const PlanSpec& spec, const std::vector<ActiveTiles>& active, const std::vector<Signals>& signals) {
    check(spec);
    if (active.size() > spec.levels || signals.size() > spec.levels) fail(ErrorKind::InvalidArgument, "tiles or signals for more levels than the plan has");
    const std::vector<Grid> grids = grids_of(spec);
    std::vector<std::vector<Node>> nodes(spec.levels);
    const ActiveTiles no_tiles;
    const Signals no_signals;
    for (std::uint32_t l = 1; l <= spec.levels; ++l) {
        const Grid& g = grids[l - 1];
        const ActiveTiles& tiles = l <= active.size() ? active[l - 1] : no_tiles;
        const Signals& signal = l <= signals.size() ? signals[l - 1] : no_signals;
        if (std::adjacent_find(signal.begin(), signal.end(), [](const auto& a, const auto& b) { return a.first >= b.first; }) != signal.end())
            fail(ErrorKind::InvalidArgument, "the signals of level " + std::to_string(l) + " are not in ascending order");
        Bits wanted(g.count), held(g.count);
        std::vector<std::uint32_t> ids;
        for (const auto& [id, sig] : signal) {
            check_id(id, g, l);
            scatter(spec, g, id, sig.reach_hi, [&](std::uint32_t b) {
                if (wanted.set(b)) ids.push_back(b);
            });
            scatter(spec, g, id, sig.reach_lo, [&](std::uint32_t b) { held.set(b); });
        }
        for (const auto& [id, idle] : tiles) {
            check_id(id, g, l);
            if (!wanted.test(id)) ids.push_back(id);
        }
        std::sort(ids.begin(), ids.end());
        nodes[l - 1].reserve(ids.size());
        auto t = tiles.begin();
        auto sig = signal.begin();
        for (const std::uint32_t id : ids) {
            Node n;
            n.id = id;
            n.wanted = wanted.test(id);
            while (t != tiles.end() && t->first < id) ++t;
            if (t == tiles.end() || t->first != id) {
                n.claim = Claim::wanted;
            } else if (n.wanted || (held.test(id) && t->second != kFilled)) {
                n.claim = Claim::held;
            } else {
                n.idle = t->second >= kFilled - 1 ? t->second : t->second + 1;
                n.claim = n.idle < spec.dwell ? Claim::idle : Claim::none;
            }
            while (sig != signal.end() && sig->first < id) ++sig;
            if (sig != signal.end() && sig->first == id && sig->second.max > 0.0f) n.value = sig->second.max;   /* the comparison turns a NaN into 0, which can be sorted */
            nodes[l - 1].push_back(n);
        }
    }
    return solve(spec, grids, nodes);
}

std::vector<LevelPlan> plan_forced(const PlanSpec& spec, const std::vector<std::set<std::uint32_t>>& wanted) {
    check(spec);
    if (wanted.size() > spec.levels) fail(ErrorKind::InvalidArgument, "tiles for more levels than the plan has");
    const std::vector<Grid> grids = grids_of(spec);
    std::vector<std::vector<Node>> nodes(spec.levels);
    for (std::uint32_t l = 1; l <= wanted.size(); ++l)
        for (const std::uint32_t id : wanted[l - 1]) {
            check_id(id, grids[l - 1], l);
            Node n;
            n.id = id;
            n.wanted = true;
            n.claim = Claim::wanted;
            nodes[l - 1].push_back(n);
        }
    return solve(spec, grids, nodes);
}

std::uint64_t possible_tiles(const PlanSpec& spec, std::uint32_t level) {
    check(spec);
    if (level == 0 || level > spec.levels) fail(ErrorKind::InvalidArgument, "no such level");
    const std::vector<Grid> grids = grids_of(spec);
    Existence can_exist(spec, grids);
    std::uint64_t n = 0;
    for (std::uint32_t id = 0; id < grids[level - 1].count; ++id) n += can_exist(level, id) ? 1 : 0;
    return n;
}

FillCost fill_cost(int dim, std::uint32_t block, std::uint32_t level, std::uint64_t every) {
    const double cells = dim == 3 ? 8.0 * block * block * block : 4.0 * block * block, side = cells / (2.0 * block), steps = static_cast<double>(1u << (level - 1));
    const double regrid = every == 0 ? 0.0 : (dim == 3 ? 17.0 : 45.0) / block * cells / static_cast<double>(every);
    if (dim == 3) return {steps * 1.11 * cells + regrid, {steps * 32.0 * side, steps * 20.0 * side, steps * 25.0 * side}, steps * 1.11 * cells, steps * 1.06 * cells, steps * 3e4};
    return {steps * 0.57 * cells + regrid, {steps * 2.0 * side, steps * 1.0 * side, 0.0}, steps * 0.57 * cells, steps * 0.51 * cells, steps * 3e4};
}

void fill_plan(const PlanSpec& spec, std::vector<LevelPlan>& plan, const std::vector<ActiveTiles>& active, std::span<const FillCost> costs) {
    check(spec);
    if (plan.size() != spec.levels || costs.size() > spec.levels) fail(ErrorKind::InvalidArgument, "a plan or costs for another number of levels");
    const std::size_t levels = costs.size();
    double unit = 0.0;
    for (const FillCost& c : costs) unit = std::max({unit, c.tile, c.face[0], c.face[1], c.face[2]});
    if (unit <= 0.0 || std::any_of(costs.begin(), costs.end(), [](const FillCost& c) { return !(c.tile > 0.0); })) return;
    const auto amount = [&](double c) { return static_cast<Flow::Amount>(std::llround(c / unit * 1e6)); };
    const std::vector<Grid> grids = grids_of(spec);
    Existence can_exist(spec, grids);

    constexpr std::uint32_t kIn = 0xFFFFFFFFu, kOut = 0xFFFFFFFEu;
    std::vector<std::vector<std::uint32_t>> node(spec.levels);
    std::vector<std::pair<std::uint32_t, std::uint32_t>> name;
    const auto beside = [&](const Grid& g, std::uint32_t id, int a, int d) {
        Index3 c = g.at(id);
        return step(c[a], d, g.n[a], spec.periodic[a]) && g.id(c) != id ? g.id(c) : kOut;
    };
    /* A gap closes when its faces cost more than its tiles. Blocks farther than half of the widest such gap from every tile stay out. */
    for (std::size_t l = 0; l < spec.levels; ++l) {
        node[l].assign(grids[l].count, kOut);
        std::vector<std::uint32_t> front;
        for (const auto& t : plan[l].tiles) {
            node[l][t.first] = kIn;
            front.push_back(t.first);
        }
        if (l >= levels) continue;
        const double faces = costs[l].face[0] + costs[l].face[1] + costs[l].face[2], reach = std::ceil(faces / (0.9 * costs[l].tile));
        if (2.0 * faces <= 0.9 * costs[l].tile) continue;
        for (double d = 0.0; d < reach && !front.empty(); d += 1.0) {
            std::vector<std::uint32_t> next;
            for (const std::uint32_t at : front) scatter(spec, grids[l], at, 0x7FFFFFFu, [&](std::uint32_t id) {
                if (node[l][id] != kOut || !can_exist(static_cast<std::uint32_t>(l + 1), id)) return;
                node[l][id] = static_cast<std::uint32_t>(name.size());
                name.emplace_back(static_cast<std::uint32_t>(l), id);
                next.push_back(id);
            });
            front = std::move(next);
        }
    }
    if (std::all_of(plan.begin(), plan.end(), [](const LevelPlan& p) { return p.tiles.empty(); })) return;
    const auto tile_cost = [&](std::size_t l, std::uint32_t id) { return costs[l].tile * (l < active.size() && active[l].count(id) != 0 ? 0.9 : 1.0); };
    /* The cost of a tile is raised until the capacity is kept. */
    double raise = 1.0;
    std::vector<std::vector<std::uint32_t>> added(levels);
    for (int round = 0; !name.empty(); ++round, raise *= 2.0) {
        for (auto& v : added) v.clear();
        if (round == 12) return;
        Flow flow(name.size());
        for (std::uint32_t v = 0; v < name.size(); ++v) {
            const auto [l, id] = name[v];
            const Grid& g = grids[l];
            flow.to_sink[v] += amount(raise * tile_cost(l, id));
            for (int a = 0; a < spec.dim; ++a) {
                const Flow::Amount face = amount(costs[l].face[a]);
                for (const int d : {-1, 1}) {
                    const std::uint32_t other = beside(g, id, a, d);
                    if (other == kOut) continue;
                    const std::uint32_t to = node[l][other];
                    if (to == kIn) flow.from_source[v] += face;
                    else if (to == kOut) flow.to_sink[v] += face;
                    else if (d == 1) flow.link(v, to, face, face);
                }
            }
            if (l > 0)
                for (const std::uint32_t p : parents_of(spec, g, grids[l - 1], id)) {
                    if (node[l - 1][p] == kOut) flow.to_sink[v] = Flow::kInfinite;
                    else if (node[l - 1][p] != kIn) flow.link(v, node[l - 1][p], Flow::kInfinite, 0);
                }
        }
        for (const std::uint32_t v : flow.cut()) added[name[v].first].push_back(name[v].second);
        bool fits = true;
        for (std::size_t l = 0; l < levels; ++l) fits = fits && plan[l].tiles.size() + added[l].size() <= spec.capacity[l];
        if (fits) break;
    }

    /* All tiles that can exist, where that is cheaper still. */
    std::vector<std::vector<std::uint8_t>> in(levels), can(levels);
    bool whole = levels == spec.levels, everything = true;
    for (std::size_t l = 0; l < levels; ++l) {
        in[l].assign(grids[l].count, 0);
        for (const auto& t : plan[l].tiles) in[l][t.first] = 1;
        for (const std::uint32_t id : added[l]) in[l][id] = 1;
        can[l].assign(grids[l].count, 0);
        std::uint64_t n = 0;
        for (std::uint32_t id = 0; id < grids[l].count; ++id)
            if (can_exist(static_cast<std::uint32_t>(l + 1), id)) can[l][id] = 1, ++n;
        whole = whole && spec.capacity[l] >= n;
        everything = everything && n == grids[l].count && costs[l].alone > 0.0;
    }
    if (whole) {
        double some = 0.0, all = 0.0;
        for (std::size_t l = 0; l < levels; ++l) {
            const double full = !everything ? costs[l].settled : l + 1 == levels ? costs[l].alone : 0.0;
            some += plan[l].tiles.empty() ? 0.0 : costs[l].level;
            all += everything ? 0.0 : costs[l].level;
            const Grid& g = grids[l];
            std::vector<double> share(g.count, costs[l].tile * 1.0 / costs[l].tile);
            if (l < active.size())
                for (const auto& t : active[l])
                    if (t.first < g.count) share[t.first] = costs[l].tile * 0.9 / costs[l].tile;
            const std::array<std::uint32_t, 3> stride{1, g.n[0], g.n[0] * g.n[1]};
            std::uint32_t id = 0;
            Index3 c{};
            for (c[2] = 0; c[2] < g.n[2]; ++c[2])
                for (c[1] = 0; c[1] < g.n[1]; ++c[1])
                    for (c[0] = 0; c[0] < g.n[0]; ++c[0], ++id) {
                        if (in[l][id]) some += costs[l].tile * share[id];
                        if (can[l][id]) all += full * share[id];
                        for (std::size_t a = 0; a < static_cast<std::size_t>(spec.dim); ++a) {
                            if (g.n[a] == 1) continue;
                            const bool end = c[a] + 1 == g.n[a];
                            if (end && !spec.periodic[a]) continue;
                            const std::uint32_t other = end ? id - c[a] * stride[a] : id + stride[a];
                            if (in[l][id] != in[l][other]) some += costs[l].face[a];
                            if (can[l][id] != can[l][other]) all += costs[l].face[a];
                        }
                    }
        }
        if (all < (everything ? kFillMargin : 1.0) * some)
            for (std::size_t l = 0; l < levels; ++l)
                for (std::uint32_t id = 0; id < grids[l].count; ++id)
                    if (can[l][id] && !in[l][id]) added[l].push_back(id);
    }
    for (std::size_t l = 0; l < levels; ++l) {
        for (const std::uint32_t id : added[l]) plan[l].tiles.emplace(id, kFilled);
        plan[l].filled = static_cast<std::uint32_t>(added[l].size());
    }
}

std::uint64_t tile_budget(const TileMemory& m) {
    const std::uint64_t share = m.device / (m.cpu ? 4 : 2);
    return share > m.root ? share - m.root : 0;
}

std::vector<std::uint32_t> default_capacity(std::span<const TileDemand> levels, const TileMemory& m) {
    const std::uint64_t budget = tile_budget(m);
    double all = 0.0;
    for (const TileDemand& d : levels) all += static_cast<double>(d.candidates) * static_cast<double>(d.bytes);
    const bool fits = all <= static_cast<double>(budget);
    std::vector<std::uint32_t> v;
    for (const TileDemand& d : levels) {
        std::uint64_t n = d.candidates;
        if (!fits) n = std::max(static_cast<std::uint64_t>(static_cast<double>(budget) / all * static_cast<double>(d.candidates)), std::min<std::uint64_t>(4, d.candidates));
        n = std::min({n, std::uint64_t{0xfffffffe} / std::max<std::uint64_t>(d.cells, 1), std::uint64_t{model::kMaxTiles}});
        if (m.max_alloc != 0) n = std::min(n, m.max_alloc / std::max<std::uint64_t>(d.largest, 1));
        v.push_back(static_cast<std::uint32_t>(std::max<std::uint64_t>(n, 1)));
    }
    return v;
}

TileStorage tile_storage(std::span<const TileDemand> levels, const TileMemory& m, std::span<const std::uint32_t> wanted, bool slots_only) {
    TileStorage s;
    s.whole.assign(levels.size(), false);
    const auto scaled = [](const TileDemand& d, std::uint64_t per_tile) { return static_cast<double>(per_tile) / static_cast<double>(std::max<std::uint64_t>(d.cells, 1)) * static_cast<double>(d.inside) * static_cast<double>(d.candidates); };
    const auto possible = [&](const TileDemand& d) { return static_cast<double>(d.inside) * static_cast<double>(d.candidates) < 4294967294.0 && (m.max_alloc == 0 || scaled(d, d.largest) <= static_cast<double>(m.max_alloc)); };
    const auto lists = [](const TileDemand& d, std::uint64_t tiles) { return 0.3 * static_cast<double>(d.bytes) * (1.0 - static_cast<double>(d.inside) / static_cast<double>(std::max<std::uint64_t>(d.cells, 1))) * static_cast<double>(tiles); };
    double all = static_cast<double>(m.root), taken = 0.0, left = static_cast<double>(tile_budget(m));
    const double room = (m.cpu ? 0.25 : 0.85) * static_cast<double>(m.device);
    bool every = !slots_only;
    for (const TileDemand& d : levels) {
        all += scaled(d, d.bytes) + lists(d, d.candidates);
        every = every && possible(d);
    }
    if (!levels.empty()) all += 4.0 * static_cast<double>(levels.back().inside) * static_cast<double>(levels.back().candidates);
    every = every && all <= room;
    std::size_t n = 0;
    for (; !slots_only && n < levels.size(); ++n) {
        const double bytes = scaled(levels[n], levels[n].bytes);
        if (!every && (n + 1 == levels.size() || !possible(levels[n]) || bytes > 0.5 * left)) break;
        s.whole[n] = true;
        s.capacity.push_back(static_cast<std::uint32_t>(levels[n].candidates));
        taken += bytes;
        left -= bytes;
    }
    TileMemory rest = m;
    rest.root += static_cast<std::uint64_t>(taken);
    const std::vector<std::uint32_t> slots = default_capacity(levels.subspan(n), rest);
    s.capacity.insert(s.capacity.end(), slots.begin(), slots.end());
    /* One more level whole, as long as the finer ones keep the tiles that they get without that. */
    for (; !slots_only && n + 1 < levels.size() && possible(levels[n]); ++n) {
        double sum = static_cast<double>(m.root);
        for (std::size_t i = 0; i < levels.size(); ++i) {
            const TileDemand& d = levels[i];
            const std::uint64_t tiles = i <= n ? d.candidates : std::min<std::uint64_t>(d.candidates, wanted.empty() ? s.capacity[i] : wanted[i]);
            sum += (i <= n ? scaled(d, d.bytes) : static_cast<double>(d.bytes) * static_cast<double>(tiles)) + lists(d, tiles);
        }
        if (sum > room) break;
        s.whole[n] = true;
        s.capacity[n] = static_cast<std::uint32_t>(levels[n].candidates);
        taken += scaled(levels[n], levels[n].bytes);
    }
    s.bytes = static_cast<std::uint64_t>(taken);
    return s;
}

std::string memory_advice(const std::string& error) {
    bool memory = false;
    for (const char* code : {"CL_MEM_OBJECT_ALLOCATION_FAILURE", "CL_OUT_OF_RESOURCES", "CL_OUT_OF_HOST_MEMORY", "exceeding device VRAM"}) memory = memory || error.find(code) != std::string::npos;
    if (!memory) return "";
    return ". If the memory of the device is full, use fewer levels, or a smaller `max_tiles`, which saves memory on every level that is not stored whole. "
           "A `region` or a larger `refine` shortens the lists for the tiles in use, which helps when a run fails after its start";
}

double relative_cost(int dim, std::uint32_t block, std::uint64_t root_cells, std::span<const LevelLoad> levels) {
    double amr = static_cast<double>(root_cells) + 2e4, uniform = static_cast<double>(root_cells), parent_steps = 1.0;
    for (const LevelLoad& l : levels) {
        const double launch = 2e4, cell = l.whole ? (dim == 3 ? 1.07 : 1.15) : 1.15 * (1.0 + 4.0 / block), ghost = dim == 2 ? 5.0 : l.whole ? 20.0 : 15.0;
        const double cells = static_cast<double>(l.cells), ghosts = static_cast<double>(l.ghosts);
        const double resting = l.whole ? std::max(0.0, cells - block * ghosts) / (dim == 3 ? 8.0 : 4.0) : 0.0;
        if (l.cells != 0) amr += parent_steps * (2.0 * cell * cells + ghost * ghosts + 7.0 * launch - resting);
        parent_steps *= 2.0;
        uniform *= dim == 3 ? 16.0 : 8.0;
    }
    const LevelLoad& last = levels.empty() ? LevelLoad{} : levels.back();
    if (last.alone && last.ghosts == 0 && static_cast<double>(last.cells) * std::exp2(static_cast<double>(levels.size())) == uniform) return 1.0;
    return amr / uniform;
}

}
