# Numpy reference of the sensor and of the set of tiles, and the helpers that the tests of sim.amr share. Written from the definitions, not from the code.
#
# Conventions: fields have the layout of sim.field(): (nx, ny, nz[, C]), nz = 1 in 2D. A block is a tuple (i, j, k), k = 0 in 2D. Level l >= 1 divides the cells of level l - 1 into blocks of B cells
# per axis; a block of level l in use is a tile of 2B cells per axis. `kinds` is an integer array per cell: FLUID, WALL (a static wall that may lie in a tile) or OTHER (a cell that no tile may hold or touch).
import itertools
from dataclasses import dataclass, field

import numpy as np

FLUID, WALL, OTHER = 0, 1, 2
OWN = 13   # bit of the direction (0, 0, 0)

def bit(d):
    return (d[0] + 1) + 3 * (d[1] + 1) + 9 * (d[2] + 1)

def directions(dim):
    return [(x, y, z) for z in ((-1, 0, 1) if dim == 3 else (0,)) for y in (-1, 0, 1) for x in (-1, 0, 1)]

# the sensor
def difference(a, axis, periodic, fluid):
    """da/dx in units of the cell: central; one-sided where one neighbour is not fluid; 0 where both are not. A neighbour beyond an axis that is not periodic is not fluid."""
    def neighbour(b, o):
        n = np.roll(b, -o, axis)
        if not periodic and b.dtype == bool:
            edge = [slice(None)] * b.ndim
            edge[axis] = -1 if o > 0 else 0
            n[tuple(edge)] = False
        return n
    hi, lo = neighbour(fluid, 1), neighbour(fluid, -1)
    ap, am = neighbour(a, 1), neighbour(a, -1)
    return np.where(hi & lo, 0.5 * (ap - am), np.where(hi, ap - a, np.where(lo, a - am, 0.0)))

def sensor(f, kind, ref, dim, periodic, kinds=None):
    """s of every cell of one uniform grid; 0 in cells that are not fluid. f: u (nx, ny, nz, C) for vorticity and gradient, T (nx, ny, nz) for scalar."""
    f = np.asarray(f, dtype=np.float64)
    fluid = np.ones(f.shape[:3], bool) if kinds is None else np.asarray(kinds) == FLUID
    if kind == "scalar":
        parts = [difference(f, a, periodic[a], fluid) for a in range(dim)]
    else:
        g = {(c, a): difference(f[..., c], a, periodic[a], fluid) for c in range(dim) for a in range(dim)}   # g[c, a] = d u_c / d x_a
        if kind == "gradient":
            parts = list(g.values())
        elif kind == "vorticity":
            parts = [g[1, 0] - g[0, 1]] + ([g[2, 1] - g[1, 2], g[0, 2] - g[2, 0]] if dim == 3 else [])
        else:
            raise ValueError(kind)
    return np.where(fluid, np.sqrt(sum(p * p for p in parts)) / ref, 0.0)

@dataclass
class Signal:
    max: float = 0.0
    hi: int = 0
    lo: int = 0

def reach(on, buffer, dim):
    """The 27-bit mask of one block; on: bool array of its cells. A cell reaches the neighbour d when on every axis with d = -1 (+1) it is one of the first (last) `buffer` cells."""
    mask = 0
    for d in directions(dim):
        cut = tuple(slice(0, buffer) if d[a] < 0 else slice(on.shape[a] - buffer, None) if d[a] > 0 else slice(None) for a in range(3))
        if on[cut].any():
            mask |= 1 << bit(d)
    return mask

def signals(s, block, buffer, hi, lo, dim, blocks=None):
    """{block: Signal} of the blocks (default: all) of a grid with the sensor field s."""
    size = [block if a < dim else 1 for a in range(3)]
    if blocks is None:
        blocks = itertools.product(*(range(s.shape[a] // size[a]) for a in range(3)))
    out = {}
    for b in blocks:
        c = s[tuple(slice(b[a] * size[a], (b[a] + 1) * size[a]) for a in range(3))]
        out[tuple(b)] = Signal(float(c.max()), reach(c >= hi, buffer, dim), reach(c >= lo, buffer, dim))
    return out

# 5.2, 5.3 the set of tiles
@dataclass
class Spec:
    dim: int
    block: int
    root: tuple                    # cells of the root, 3 entries
    periodic: tuple
    levels: int = 1
    buffer: int = 4
    dwell: int = 2
    capacity: list = None          # per level; None: all
    kinds: np.ndarray = None       # of the root cells; None: all fluid
    region: tuple = None           # (lo, hi) in root cells

    def candidates(self, level):
        return tuple(self.root[a] // self.block * 2 ** (level - 1) if a < self.dim else 1 for a in range(3))

    def id(self, level, b):
        n = self.candidates(level)
        return b[0] + n[0] * (b[1] + n[1] * b[2])

    def cap(self, level):
        return int(np.prod(self.candidates(level))) if self.capacity is None else self.capacity[level - 1]

    def level_kinds(self, level):
        """Kinds of the cells of level `level`: the root cells repeated. Holds for conditions on whole faces, which are the only walls and openings of these tests."""
        k = np.zeros(self.root, int) if self.kinds is None else np.asarray(self.kinds)
        for a in range(self.dim):
            k = np.repeat(k, 2 ** level, axis=a)
        return k

    def eligible(self, level):
        """The blocks whose stored cells (2 ghost layers = 1 parent cell around) hold no OTHER cell and that lie in the region. Cells beyond a side that is not periodic do not exist and are not looked at."""
        kinds, B, out = self.level_kinds(level - 1), self.block, set()
        for b in itertools.product(*(range(n) for n in self.candidates(level))):
            cells = [self._span(b[a] * B - 1, (b[a] + 1) * B + 1, kinds.shape[a], self.periodic[a]) if a < self.dim else [0] for a in range(3)]
            inside = self.region is None or all(self.region[0][a] <= b[a] * B / 2 ** (level - 1) and (b[a] + 1) * B / 2 ** (level - 1) <= self.region[1][a] for a in range(self.dim))
            if inside and not (kinds[np.ix_(*cells)] == OTHER).any():
                out.add(b)
        return out

    @staticmethod
    def _span(lo, hi, n, periodic):
        return sorted({i % n for i in range(lo, hi)} if periodic else {i for i in range(lo, hi) if 0 <= i < n})

    def neighbour(self, level, b, d):
        """The block next to b, or None beyond a side that is not periodic."""
        n, out = self.candidates(level), []
        for a in range(3):
            i = b[a] + d[a]
            if not 0 <= i < n[a]:
                if not self.periodic[a]:
                    return None
                i %= n[a]
            out.append(i)
        return tuple(out)

    def parents(self, level, b):
        """The tiles of level - 1 that nesting needs: those that hold a cell of the block grown by 2 cells of level - 1."""
        n = self.candidates(level - 1)
        axes = []
        for a in range(3):
            if a >= self.dim:
                axes.append([0])
                continue
            cells = self._span(b[a] * self.block - 2, (b[a] + 1) * self.block + 2, n[a] * 2 * self.block, self.periodic[a])
            axes.append(sorted({c // (2 * self.block) for c in cells}))
        return set(itertools.product(*axes))

    def blocks_of(self, level, tiles):
        """The blocks of level + 1 that lie in the tiles of `level`."""
        return {tuple(2 * t[a] + o[a] if a < self.dim else 0 for a in range(3)) for t in tiles for o in itertools.product((0, 1), (0, 1), (0, 1) if self.dim == 3 else (0,))}

@dataclass
class Plan:
    tiles: list                                   # per level: {block: evaluations in a row in which it was not held}
    dropped: list = field(default_factory=list)
    blocked: list = field(default_factory=list)

    def sets(self):
        return [set(t) for t in self.tiles]

def pointed(spec, level, sig, which):
    """The blocks with their own bit set, or the bit of a neighbour that points to them, in `hi` or `lo`."""
    out = set()
    for b, s in sig.items():
        for d in directions(spec.dim):
            if getattr(s, which) >> bit(d) & 1:
                n = spec.neighbour(level, b, d)
                if n is not None:
                    out.add(n)
    return out

def chain(spec, level, b):
    """The tile and all the parents it needs, down to level 1: {(level, block)}."""
    out = {(level, b)}
    if level > 1:
        for p in spec.parents(level, b):
            out |= chain(spec, level - 1, p)
    return out

HELD, WANTED, IDLE = 0, 1, 2   # the order in which a full level serves the requests

def close(spec, requests, counts):
    """one walk through the requests [(kind, sensor maximum, level, block)]. A request is taken together with the parents it lacks when every level has room for what it adds, or not at all.
    counts: {(level, block): evaluations in a row in which the tile was not held}, for tiles in use. `blocked`: requested blocks with a tile in their chain that is not eligible. `dropped`: tiles of refused
    requests (idle ones excepted), and their missing parents on a level p when a level <= p has no room; a tile that a later request brings in does not count."""
    L = spec.levels
    ok = {l: spec.eligible(l) for l in range(1, L + 1)}
    taken, blocked, refused = set(), set(), set()
    for kind, _, level, b in sorted(requests, key=lambda r: (r[0], -r[1], r[2], spec.id(r[2], r[3]))):
        need = chain(spec, level, b)
        if any(q not in ok[l] for l, q in need):
            blocked.add((level, b))
            continue
        lacks = need - taken
        full = [l for l in range(1, L + 1) if any(m == l for m, _ in lacks) and sum(m == l for m, _ in taken | lacks) > spec.cap(l)]
        if not full:
            taken |= lacks
        elif kind != IDLE:
            refused |= {(l, q) for l, q in lacks if (l, q) == (level, b) or min(full) <= l}
    refused -= taken

    def per_level(tiles):
        return [sum(l == m for l, _ in tiles) for m in range(1, L + 1)]
    return Plan([{q: counts.get((l, q), 0) for l, q in sorted(taken) if l == m} for m in range(1, L + 1)], per_level(refused), per_level(blocked))

def regrid(spec, active, sig):
    """One evaluation. active: per level {block: count}; sig: per level {block: Signal} of the evaluated blocks. A tile that only a child keeps goes on counting."""
    requests, counts = [], {}
    for l in range(1, spec.levels + 1):
        def top(b):
            return sig[l - 1][b].max if b in sig[l - 1] else 0.0
        want, held = pointed(spec, l, sig[l - 1], "hi"), pointed(spec, l, sig[l - 1], "lo")
        for b, c in active[l - 1].items():
            counts[l, b] = 0 if b in held else c + 1
            if b in held or c + 1 < spec.dwell:
                requests.append((HELD if b in held else IDLE, top(b), l, b))
        requests += [(WANTED, top(b), l, b) for b in want - set(active[l - 1])]
    return close(spec, requests, counts)

def forced(spec, tiles):
    """The set for a given choice, {level: blocks}: the choice, plus the parents that nesting needs, minus what eligibility and capacity refuse. All requests have the same rank: by level, then id."""
    return close(spec, [(WANTED, 0.0, l, b) for l in range(1, spec.levels + 1) for b in set(tiles.get(l, ()))], {})

def evaluate(spec, active, fields, kind, ref, hi, lo):
    """Signals of all levels. fields(l): the sensor field on a uniform grid of the cell size of level l over the whole domain; only the blocks in tiles of level l are evaluated."""
    sig = []
    for l in range(spec.levels):
        blocks = None if l == 0 else spec.blocks_of(l, active[l - 1])
        if l > 0 and not blocks:
            sig.append({})
            continue
        s = sensor(fields(l), kind, ref, spec.dim, spec.periodic, spec.level_kinds(l))
        sig.append(signals(s, spec.block, spec.buffer, hi, lo, spec.dim, blocks))
    return sig

def start(spec, fields, kind, ref, hi, lo):
    """The set at step 0: evaluate until it does not change, at most levels + 1 times."""
    plan = Plan([{} for _ in range(spec.levels)])
    for _ in range(spec.levels + 1):
        new = regrid(spec, plan.tiles, evaluate(spec, plan.tiles, fields, kind, ref, hi, lo))
        same = new.sets() == plan.sets()
        plan = new
        if same:
            break
    return plan

def robust(make, hi, lo, tol=1e-3):
    """make(hi, lo) -> Plan, computed for both thresholds changed by -tol, 0 and +tol. The three sets must agree: otherwise a cell lies so close to a threshold that rounding in fp32 (or the comparison
    with > or >=) decides, and the case does not test the solver."""
    plans = [make(hi * f, lo * f) for f in (1.0 - tol, 1.0, 1.0 + tol)]
    assert plans[0].sets() == plans[1].sets() == plans[2].sets(), "test case: a cell lies at the threshold; choose other parameters"
    return plans[1]

def tiles_of(sim, level, dim):
    """amr_tiles(level) as a list of blocks (i, j, k), after a check of its documented form: an int array (n, dim)."""
    t = np.asarray(sim.amr_tiles(level))
    assert t.ndim == 2 and t.shape[1] == dim and np.issubdtype(t.dtype, np.integer), (t.shape, t.dtype)
    return [tuple(int(v) for v in row) + (0,) * (3 - dim) for row in t]

def crop(uniform, block, b, dim):
    """The cells of tile b in an array over the whole domain at the resolution of the level of the tile."""
    return uniform[tuple(slice(b[a] * 2 * block, (b[a] + 1) * 2 * block) if a < dim else slice(None) for a in range(3))]

def composite(root, levels, block, dim, target):
    """The definition of amr_composite. levels: per level (tiles, array (n, nx, ny, nz[, C])); target: the level of the resolution."""
    def finer(a, n):
        for ax in range(dim):
            a = np.repeat(a, 2 ** n, axis=ax)
        return a
    out = finer(np.asarray(root), target)
    for l, (tiles, a) in enumerate(levels[:target], start=1):
        for b, v in zip(tiles, a):
            w = 2 * block * 2 ** (target - l)
            out[tuple(slice(b[x] * w, (b[x] + 1) * w) if x < dim else slice(None) for x in range(3))] = finer(v, target - l)
    return out
