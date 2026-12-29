#include "model/gen_particles/services.hpp"

namespace turbolbm::model {

namespace {

const char* const kLayoutText = R"CL(
static inline GLOBAL ulong* ps_id(GLOBAL uchar* b, const uint cap) { return (GLOBAL ulong*)b; }
static inline GLOBAL int* ps_idx(GLOBAL uchar* b, const uint cap, const uint c) { return (GLOBAL int*)(b + 8UL * cap + 4UL * cap * c); }
static inline GLOBAL uint* ps_off(GLOBAL uchar* b, const uint cap, const uint c) { return (GLOBAL uint*)(b + 20UL * cap + 4UL * cap * c); }
static inline GLOBAL uint* ps_force(GLOBAL uchar* b, const uint cap, const uint c) { return (GLOBAL uint*)(b + 32UL * cap + 4UL * cap * c); }
static inline GLOBAL uint* ps_uprev(GLOBAL uchar* b, const uint cap, const uint c) { return (GLOBAL uint*)(b + 44UL * cap + 4UL * cap * c); }
static inline GLOBAL uchar* ps_active(GLOBAL uchar* b, const uint cap) { return b + 56UL * cap; }
static inline GLOBAL uchar* ps_kind(GLOBAL uchar* b, const uint cap) { return b + 57UL * cap; }
static inline GLOBAL uchar* ps_valid(GLOBAL uchar* b, const uint cap) { return b + 58UL * cap; }

static inline void ps_copy(GLOBAL uchar* s, const uint sc, const uint si, GLOBAL uchar* d, const uint dc, const uint di)
{
  ps_id(d, dc)[di] = ps_id(s, sc)[si];
  for (uint c = 0; c < 3; ++c) {
    ps_idx(d, dc, c)[di] = ps_idx(s, sc, c)[si];
    ps_off(d, dc, c)[di] = ps_off(s, sc, c)[si];
    ps_force(d, dc, c)[di] = ps_force(s, sc, c)[si];
    ps_uprev(d, dc, c)[di] = ps_uprev(s, sc, c)[si];
  }
  ps_active(d, dc)[di] = ps_active(s, sc)[si];
  ps_kind(d, dc)[di] = ps_kind(s, sc)[si];
  ps_valid(d, dc)[di] = ps_valid(s, sc)[si];
}

static inline long ps_key(const long i, const int dom, const uint periodic)
{
  if (dom <= 0) return i;
  if (periodic != 0) { const long r = i % (long)dom; return r < 0 ? r + dom : r; }
  return i < 0 ? 0 : (i >= (long)dom ? (long)dom - 1 : i);
}
)CL";

const char* const kScanText = R"CL(
KERNEL void ps_scan_chunk(GLOBAL uint* in, GLOBAL uint* out, GLOBAL uint* sums, const uint n, const uint chunk, const uint groups)
{
  const uint g = get_global_id(0);
  if (g >= groups) return;
  const ulong a = (ulong)g * chunk;
  ulong e = a + chunk;
  if (e > n) e = n;
  uint acc = 0;
  for (ulong i = a; i < e; ++i) { const uint v = in[i]; out[i] = acc; acc += v; }
  sums[g] = acc;
}

KERNEL void ps_scan_sums(GLOBAL uint* sums, const uint groups)
{
  uint acc = 0;
  for (uint g = 0; g < groups; ++g) { const uint v = sums[g]; sums[g] = acc; acc += v; }
}

KERNEL void ps_scan_add(GLOBAL uint* out, GLOBAL uint* sums, const uint n, const uint chunk)
{
  const uint i = get_global_id(0);
  if (i >= n) return;
  out[i] += sums[i / chunk];
}

KERNEL void ps_fill_zero(GLOBAL uint* a, const uint n)
{
  const uint i = get_global_id(0);
  if (i < n) a[i] = 0u;
}
)CL";

const char* const kListText = R"CL(
KERNEL void ps_mark_active(GLOBAL uchar* b, const uint cap, GLOBAL uint* flags, const uint nown)
{
  const uint i = get_global_id(0);
  if (i < nown) flags[i] = (uint)(ps_active(b, cap)[i] != 0);
}

KERNEL void ps_compact_info(GLOBAL uint* scan, GLOBAL uint* flags, GLOBAL uint* ctr, const uint nown)
{
  ctr[0] = nown > 0 ? scan[nown - 1] + flags[nown - 1] : 0u;
}

KERNEL void ps_compact_scatter(GLOBAL uchar* src, GLOBAL uchar* dst, const uint cap, GLOBAL uint* flags, GLOBAL uint* scan, GLOBAL uint* ctr, const uint nown, const uint nghost)
{
  const uint i = get_global_id(0);
  if (i >= nown + nghost) return;
  if (i < nown) {
    if (flags[i] != 0) ps_copy(src, cap, i, dst, cap, scan[i]);
    if (nghost == 0u && i >= ctr[0]) ps_active(dst, cap)[i] = 0;
  } else {
    ps_copy(src, cap, i, dst, cap, ctr[0] + (i - nown));
  }
}

KERNEL void ps_merge(GLOBAL uchar* src, const uint sc, GLOBAL uchar* stage, const uint tc, GLOBAL uchar* dst, const uint dc, const uint nown, const uint narr, GLOBAL uint* dups)
{
  const uint t = get_global_id(0);
  if (t >= nown + narr) return;
  /* compares with the next one, not the previous: t - 1 wraps at t = 0, and an old processor driver then reads far outside the array */
  if (t + 1u < nown && ps_id(src, sc)[t] > ps_id(src, sc)[t + 1u]) dups[2] = 1u;
  if (t < nown) {
    const ulong k = ps_id(src, sc)[t];
    uint lo = 0, hi = narr;
    while (lo < hi) { const uint mid = (lo + hi) / 2; if (ps_id(stage, tc)[mid] < k) lo = mid + 1; else hi = mid; }
    ps_copy(src, sc, t, dst, dc, t + lo);
  } else {
    const uint j = t - nown;
    const ulong k = ps_id(stage, tc)[j];
    uint lo = 0, hi = nown;
    while (lo < hi) { const uint mid = (lo + hi) / 2; if (ps_id(src, sc)[mid] <= k) lo = mid + 1; else hi = mid; }
    if (lo > 0 && ps_id(src, sc)[lo - 1] == k) atomic_inc(&dups[1]);
    ps_copy(stage, tc, j, dst, dc, j + lo);
  }
}

KERNEL void ps_set_active(GLOBAL uchar* b, const uint cap, GLOBAL ulong* ids, const uint nids, const uint nown, const uint value)
{
  const uint i = get_global_id(0);
  if (i >= nown) return;
  const ulong k = ps_id(b, cap)[i];
  uint lo = 0, hi = nids;
  while (lo < hi) { const uint mid = (lo + hi) / 2; if (ids[mid] < k) lo = mid + 1; else hi = mid; }
  if (lo < nids && ids[lo] == k) ps_active(b, cap)[i] = (uchar)value;
}

KERNEL void ps_set_force(GLOBAL uchar* b, const uint cap, GLOBAL ulong* ids, const uint nids, GLOBAL uint* fbits, const uint nown)
{
  const uint i = get_global_id(0);
  if (i >= nown) return;
  const ulong k = ps_id(b, cap)[i];
  uint lo = 0, hi = nids;
  while (lo < hi) { const uint mid = (lo + hi) / 2; if (ids[mid] < k) lo = mid + 1; else hi = mid; }
  if (lo < nids && ids[lo] == k) {
    ps_force(b, cap, 0)[i] = fbits[3u * lo];
    ps_force(b, cap, 1)[i] = fbits[3u * lo + 1u];
    ps_force(b, cap, 2)[i] = fbits[3u * lo + 2u];
  }
}
)CL";

const char* const kBinText = R"CL(
static inline void ps_axis_matches(const long i, const int dom, const uint periodic, const int lo, const uint ex, const uint highest, long* first, long* step, int* count)
{
  const long key = ps_key(i, dom, periodic);
  *step = 1;
  *count = 0;
  if (dom > 0 && periodic != 0) {
    long s0 = (key - (long)lo) % (long)dom;
    if (s0 < 0) s0 += dom;
    *step = dom;
    if (s0 >= (long)ex) return;
    *first = s0;
    *count = (int)(((long)ex - 1 - s0) / (long)dom) + 1;
  } else {
    const long s = key - (long)lo;
    if (s < 0 || s >= (long)ex) return;
    *first = s;
    *count = 1;
  }
  if (highest != 0 && *count > 1) { *first += (long)(*count - 1) * *step; *count = 1; }
}

KERNEL void ps_bin_count(GLOBAL uchar* b, const uint cap, GLOBAL uint* counts, const uint ntotal, const int lx, const int ly, const int lz, const uint ex, const uint ey, const uint ez,
                         const int dx, const int dy, const int dz, const uint pmask, const uint highest)
{
  const uint i = get_global_id(0);
  if (i >= ntotal || ps_active(b, cap)[i] == 0) return;
  long fx, fy, fz, sx, sy, sz;
  int nx, ny, nz;
  ps_axis_matches((long)ps_idx(b, cap, 0)[i], dx, pmask & 1u, lx, ex, highest, &fx, &sx, &nx);
  ps_axis_matches((long)ps_idx(b, cap, 1)[i], dy, pmask & 2u, ly, ey, highest, &fy, &sy, &ny);
  ps_axis_matches((long)ps_idx(b, cap, 2)[i], dz, pmask & 4u, lz, ez, highest, &fz, &sz, &nz);
  for (int kz = 0; kz < nz; ++kz)
    for (int ky = 0; ky < ny; ++ky)
      for (int kx = 0; kx < nx; ++kx) atomic_inc(&counts[(fx + kx * sx) + (long)ex * ((fy + ky * sy) + (long)ey * (fz + kz * sz))]);
}

KERNEL void ps_bin_scatter(GLOBAL uchar* b, const uint cap, GLOBAL uint* start, GLOBAL uint* cursor, GLOBAL uint* slots, const uint ntotal, const int lx, const int ly, const int lz, const uint ex, const uint ey, const uint ez,
                           const int dx, const int dy, const int dz, const uint pmask, const uint highest)
{
  const uint i = get_global_id(0);
  if (i >= ntotal || ps_active(b, cap)[i] == 0) return;
  long fx, fy, fz, sx, sy, sz;
  int nx, ny, nz;
  ps_axis_matches((long)ps_idx(b, cap, 0)[i], dx, pmask & 1u, lx, ex, highest, &fx, &sx, &nx);
  ps_axis_matches((long)ps_idx(b, cap, 1)[i], dy, pmask & 2u, ly, ey, highest, &fy, &sy, &ny);
  ps_axis_matches((long)ps_idx(b, cap, 2)[i], dz, pmask & 4u, lz, ez, highest, &fz, &sz, &nz);
  for (int kz = 0; kz < nz; ++kz)
    for (int ky = 0; ky < ny; ++ky)
      for (int kx = 0; kx < nx; ++kx) {
        const long c = (fx + kx * sx) + (long)ex * ((fy + ky * sy) + (long)ey * (fz + kz * sz));
        slots[start[c] + atomic_inc(&cursor[c])] = i;
      }
}

KERNEL void ps_bin_sort(GLOBAL uchar* b, const uint cap, GLOBAL uint* start, GLOBAL uint* slots, GLOBAL uint* tmp, const uint ncells)
{
  const uint c = get_global_id(0);
  if (c >= ncells) return;
  const uint a = start[c], e = start[c + 1];
  if (e - a < 2u) return;
  for (uint r = a; r < e; r += 16u) {
    const uint re = (r + 16u < e) ? r + 16u : e;
    for (uint i = r + 1u; i < re; ++i) {
      const uint s = slots[i];
      const ulong k = ps_id(b, cap)[s];
      uint j = i;
      while (j > r && ps_id(b, cap)[slots[j - 1]] > k) { slots[j] = slots[j - 1]; --j; }
      slots[j] = s;
    }
  }
  GLOBAL uint* src = slots;
  GLOBAL uint* dst = tmp;
  for (uint w = 16u; w < e - a; w *= 2u) {
    for (uint lo = a; lo < e; lo += 2u * w) {
      const uint mid = (lo + w < e) ? lo + w : e;
      const uint hi = (lo + 2u * w < e) ? lo + 2u * w : e;
      uint p = lo, q = mid, o = lo;
      while (p < mid && q < hi) {
        const uint sp = src[p], sq = src[q];
        if (ps_id(b, cap)[sq] < ps_id(b, cap)[sp]) { dst[o++] = sq; ++q; } else { dst[o++] = sp; ++p; }
      }
      while (p < mid) dst[o++] = src[p++];
      while (q < hi) dst[o++] = src[q++];
    }
    GLOBAL uint* t = src;
    src = dst;
    dst = t;
  }
  if (src != slots)
    for (uint i = a; i < e; ++i) slots[i] = src[i];
}
)CL";

const char* const kE2Text = R"CL(
#define PS_E2_CH 64u

static inline int e2_base_of(GLOBAL const int* geo, const int a) { int base = 14; for (int b = 0; b < a; ++b) base += geo[6 + b] + 1; return base; }

static inline int e2_blk(GLOBAL const int* geo, const int a, const int c)
{
  const int nb = geo[6 + a];
  const int base = e2_base_of(geo, a);
  int k = 0;
  while (k + 1 < nb && c >= geo[base + k + 1]) ++k;
  return k;
}

static inline uint e2_owner(GLOBAL const int* geo, const int* kc) { return (uint)(e2_blk(geo, 0, kc[0]) + geo[6] * (e2_blk(geo, 1, kc[1]) + geo[7] * e2_blk(geo, 2, kc[2]))); }

static inline int e2_recips(GLOBAL const int* geo, const int* kc, const uint excl, uint* rec)
{
  int cb[3][4];
  int nc[3];
  for (int a = 0; a < 3; ++a) {
    nc[a] = 0;
    const int G = geo[a];
    for (int j = kc[a] + geo[10]; j <= kc[a] + geo[11]; ++j) {
      int jj = j;
      if (geo[3 + a] != 0) { jj = jj % G; if (jj < 0) jj += G; } else if (jj < 0 || jj >= G) continue;
      const int bc = e2_blk(geo, a, jj);
      int dup = 0;
      for (int q = 0; q < nc[a]; ++q) if (cb[a][q] == bc) dup = 1;
      if (dup == 0) cb[a][nc[a]++] = bc;
    }
  }
  int n = 0;
  for (int iz = 0; iz < nc[2]; ++iz)
    for (int iy = 0; iy < nc[1]; ++iy)
      for (int ix = 0; ix < nc[0]; ++ix) {
        const uint id = (uint)(cb[0][ix] + geo[6] * (cb[1][iy] + geo[7] * cb[2][iz]));
        if (id != excl) rec[n++] = id;
      }
  return n;
}

static inline void e2_key(GLOBAL uchar* b, GLOBAL uchar* pre, const uint cap, GLOBAL const int* geo, const uint i, const uint use_pre, int* kc)
{
  for (int a = 0; a < 3; ++a) {
    const long idx = use_pre != 0u ? (long)((GLOBAL int*)pre)[cap * (uint)a + i] : (long)ps_idx(b, cap, (uint)a)[i];
    kc[a] = (int)ps_key(idx, geo[a], (uint)geo[3 + a]);
  }
}

static inline int e2_classify(GLOBAL uchar* b, GLOBAL uchar* pre, const uint cap, GLOBAL const int* geo, const uint i, const uint use_pre, uint* dest, uint* rec, int* nrec)
{
  *nrec = 0;
  if (ps_active(b, cap)[i] == 0) return 0;
  int kc[3];
  e2_key(b, pre, cap, geo, i, 0u, kc);
  *dest = e2_owner(geo, kc);
  if (geo[12] != 0 && ps_kind(b, cap)[i] == (uchar)1) {
    if (use_pre != 0u) {
      int kg[3];
      e2_key(b, pre, cap, geo, i, 1u, kg);
      *nrec = e2_recips(geo, kg, e2_owner(geo, kg), rec);
    } else {
      *nrec = e2_recips(geo, kc, *dest, rec);
    }
  }
  return *dest == (uint)geo[9] ? 1 : 2;
}

KERNEL void ps_e2_count(GLOBAL uchar* b, GLOBAL uchar* pre, const uint cap, GLOBAL const int* geo, GLOBAL uint* cc, const uint nown, const uint nchunks, const uint use_pre)
{
  const uint ch = get_global_id(0);
  if (ch >= nchunks) return;
  const uint nb = (uint)geo[13];
  const uint nbt = 2u * nb + 2u;
  GLOBAL uint* row = cc + (ulong)ch * nbt;
  for (uint k = 0; k < nbt; ++k) row[k] = 0u;
  const uint e = (ch + 1u) * PS_E2_CH < nown ? (ch + 1u) * PS_E2_CH : nown;
  for (uint i = ch * PS_E2_CH; i < e; ++i) {
    uint dest = 0u, rec[64];
    int nrec;
    const int cls = e2_classify(b, pre, cap, geo, i, use_pre, &dest, rec, &nrec);
    if (cls == 0) { row[2u * nb + 1u] += 1u; continue; }
    if (cls == 1) row[2u * nb] += 1u; else row[dest] += 1u;
    for (int r = 0; r < nrec; ++r) row[nb + rec[r]] += 1u;
  }
}

KERNEL void ps_e2_scan(GLOBAL uint* cc, GLOBAL uint* tot, const uint nchunks, const uint nbt)
{
  const uint k = get_global_id(0);
  if (k >= nbt) return;
  uint acc = 0u;
  for (uint ch = 0; ch < nchunks; ++ch) { const uint v = cc[(ulong)ch * nbt + k]; cc[(ulong)ch * nbt + k] = acc; acc += v; }
  tot[k] = acc;
}

KERNEL void ps_e2_base(GLOBAL uint* tot, GLOBAL uint* base, const uint nb)
{
  if (get_global_id(0) != 0) return;
  uint acc = 0u;
  for (uint k = 0; k < 2u * nb; ++k) { base[k] = acc; acc += tot[k]; }
}

static inline void e2_pack(GLOBAL uint* o, GLOBAL uchar* b, GLOBAL uchar* pre, const uint cap, const uint i, const uint use_pre, const uint ghost)
{
  const ulong id = ps_id(b, cap)[i];
  o[0] = (uint)id;
  o[1] = (uint)(id >> 32);
  for (uint c = 0; c < 3u; ++c) {
    o[2u + c] = (ghost != 0u && use_pre != 0u) ? ((GLOBAL uint*)pre)[cap * c + i] : (uint)ps_idx(b, cap, c)[i];
    o[5u + c] = (ghost != 0u && use_pre != 0u) ? ((GLOBAL uint*)pre)[3u * cap + cap * c + i] : ps_off(b, cap, c)[i];
    o[8u + c] = ps_force(b, cap, c)[i];
    o[11u + c] = ghost != 0u ? 0u : ps_uprev(b, cap, c)[i];
  }
  o[14] = ghost != 0u ? 0u : ((uint)ps_active(b, cap)[i] | ((uint)ps_kind(b, cap)[i] << 8) | ((uint)ps_valid(b, cap)[i] << 16));
  o[15] = 0u;
}

KERNEL void ps_e2_fill(GLOBAL uchar* b, GLOBAL uchar* dst, GLOBAL uchar* pre, const uint cap, GLOBAL const int* geo, GLOBAL uint* cc, GLOBAL uint* base, GLOBAL uint* out, const uint nown, const uint nchunks, const uint use_pre)
{
  const uint ch = get_global_id(0);
  if (ch >= nchunks) return;
  const uint nb = (uint)geo[13];
  const uint nbt = 2u * nb + 2u;
  GLOBAL uint* row = cc + (ulong)ch * nbt;
  const uint e = (ch + 1u) * PS_E2_CH < nown ? (ch + 1u) * PS_E2_CH : nown;
  for (uint i = ch * PS_E2_CH; i < e; ++i) {
    uint dest = 0u, rec[64];
    int nrec;
    const int cls = e2_classify(b, pre, cap, geo, i, use_pre, &dest, rec, &nrec);
    if (cls == 0) continue;
    if (cls == 1) {
      ps_copy(b, cap, i, dst, cap, row[2u * nb]++);
    } else {
      e2_pack(out + 16ul * (base[dest] + row[dest]++), b, pre, cap, i, 0u, 0u);
    }
    for (int r = 0; r < nrec; ++r) e2_pack(out + 16ul * (base[nb + rec[r]] + row[nb + rec[r]]++), b, pre, cap, i, use_pre, 1u);
  }
}
)CL";

}

const char* particle_layout_source() { return kLayoutText; }

std::string particle_services_source() { return std::string(kLayoutText) + kScanText + kListText + kBinText + kE2Text; }

std::vector<backend::KernelSignature> particle_services_signatures() {
    using A = ArgType;
    return {
        {"ps_scan_chunk", {{"in", A::buffer}, {"out", A::buffer}, {"sums", A::buffer}, {"n", A::u32}, {"chunk", A::u32}, {"groups", A::u32}}},
        {"ps_scan_sums", {{"sums", A::buffer}, {"groups", A::u32}}},
        {"ps_scan_add", {{"out", A::buffer}, {"sums", A::buffer}, {"n", A::u32}, {"chunk", A::u32}}},
        {"ps_fill_zero", {{"a", A::buffer}, {"n", A::u32}}},
        {"ps_mark_active", {{"b", A::buffer}, {"cap", A::u32}, {"flags", A::buffer}, {"nown", A::u32}}},
        {"ps_compact_info", {{"scan", A::buffer}, {"flags", A::buffer}, {"ctr", A::buffer}, {"nown", A::u32}}},
        {"ps_compact_scatter",
         {{"src", A::buffer}, {"dst", A::buffer}, {"cap", A::u32}, {"flags", A::buffer}, {"scan", A::buffer}, {"ctr", A::buffer}, {"nown", A::u32}, {"nghost", A::u32}}},
        {"ps_merge",
         {{"src", A::buffer}, {"sc", A::u32}, {"stage", A::buffer}, {"tc", A::u32}, {"dst", A::buffer}, {"dc", A::u32}, {"nown", A::u32}, {"narr", A::u32}, {"dups", A::buffer}}},
        {"ps_set_active", {{"b", A::buffer}, {"cap", A::u32}, {"ids", A::buffer}, {"nids", A::u32}, {"nown", A::u32}, {"value", A::u32}}},
        {"ps_set_force", {{"b", A::buffer}, {"cap", A::u32}, {"ids", A::buffer}, {"nids", A::u32}, {"fbits", A::buffer}, {"nown", A::u32}}},
        {"ps_bin_count",
         {{"b", A::buffer}, {"cap", A::u32}, {"counts", A::buffer}, {"ntotal", A::u32}, {"lx", A::i32}, {"ly", A::i32}, {"lz", A::i32}, {"ex", A::u32}, {"ey", A::u32}, {"ez", A::u32}, {"dx", A::i32}, {"dy", A::i32}, {"dz", A::i32}, {"pmask", A::u32}, {"highest", A::u32}}},
        {"ps_bin_scatter",
         {{"b", A::buffer}, {"cap", A::u32}, {"start", A::buffer}, {"cursor", A::buffer}, {"slots", A::buffer}, {"ntotal", A::u32}, {"lx", A::i32}, {"ly", A::i32}, {"lz", A::i32},
          {"ex", A::u32}, {"ey", A::u32}, {"ez", A::u32}, {"dx", A::i32}, {"dy", A::i32}, {"dz", A::i32}, {"pmask", A::u32}, {"highest", A::u32}}},
        {"ps_e2_count", {{"b", A::buffer}, {"pre", A::buffer}, {"cap", A::u32}, {"geo", A::buffer}, {"cc", A::buffer}, {"nown", A::u32}, {"nchunks", A::u32}, {"use_pre", A::u32}}},
        {"ps_e2_scan", {{"cc", A::buffer}, {"tot", A::buffer}, {"nchunks", A::u32}, {"nbt", A::u32}}},
        {"ps_e2_base", {{"tot", A::buffer}, {"base", A::buffer}, {"nb", A::u32}}},
        {"ps_e2_fill",
         {{"b", A::buffer}, {"dst", A::buffer}, {"pre", A::buffer}, {"cap", A::u32}, {"geo", A::buffer}, {"cc", A::buffer}, {"base", A::buffer}, {"out", A::buffer}, {"nown", A::u32}, {"nchunks", A::u32}, {"use_pre", A::u32}}},
        {"ps_bin_sort", {{"b", A::buffer}, {"cap", A::u32}, {"start", A::buffer}, {"slots", A::buffer}, {"tmp", A::buffer}, {"ncells", A::u32}}},
    };
}

}
