#include "model/gen_particles/particle_step.hpp"

#include <string>

#include "base/error.hpp"

#include "model/gen_particles/services.hpp"

namespace turbolbm::model {

namespace {

using A = ArgType;

const char* const kClassDefs = R"CL(
#define PS_FLUID 0u
#define PS_WALL 1u
#define PS_MOVING 2u
#define PS_EQUIL 3u
#define PS_PRESSURE 4u
)CL";

const char* const kDefsText = R"CL(

static inline int ps_mod(const int v, const int L) { const int r = v % L; return r < 0 ? r + L : r; }

static inline long ps_fixed(const float v, GLOBAL uint* health)
{
  const uint b = as_uint(v);
  const uint ex = (b >> 23) & 255u;
  const uint fr = b & 0x7fffffu;
  if (ex == 0u) return 0;
  if (ex > 127u || (ex == 127u && fr != 0u)) { health[3] = 1u; return 0; }
  const ulong m = (ulong)(fr | 0x800000u);
  const int sh = (int)ex - 88;
  ulong r;
  if (sh >= 0) {
    r = m << sh;
  } else {
    const int rs = -sh;
    if (rs > 25) {
      r = 0ul;
    } else {
      const ulong q = m >> rs;
      const ulong rem = m & (((ulong)1 << rs) - 1ul);
      const ulong hlf = (ulong)1 << (rs - 1);
      r = (rem > hlf || (rem == hlf && (q & 1ul) != 0ul)) ? q + 1ul : q;
    }
  }
  return (b >> 31) != 0u ? -(long)r : (long)r;
}

static inline void ps_acc(GLOBAL uint* acc, GLOBAL uint* health, const uint comp, const float v)
{
  const long q = ps_fixed(v, health);
  if (q == 0) return;
  const ulong u = (ulong)q;
  for (uint k = 0; k < 8u; ++k) {
    const uint byte = (uint)((u >> (8u * k)) & 255ul);
    if (byte != 0u) atomic_add(&acc[3u + 9u * comp + k], byte);
  }
  if (q < 0) atomic_add(&acc[3u + 9u * comp + 8u], 0xFFFFFFFFu);
}

typedef struct { int c[4]; uint out[4]; } ps_res_t;

static inline ps_res_t ps_resolve(const ps_ax_t a, const int L, const uint periodic)
{
  ps_res_t r;
  for (int j = 0; j < 4; ++j) { r.c[j] = 0; r.out[j] = 0u; }
  for (int j = 0; j < PS_NODES; ++j) {
    int v = a.n[j];
    uint o = 0u;
    if (periodic != 0u) {
      v = ps_mod(v, L);
    } else if (v < 0 || v >= L) {
      o = 1u;
      v = v < 0 ? 0 : L - 1;
    }
    r.c[j] = v;
    r.out[j] = o;
  }
  return r;
}

static inline void ps_interp(const ps_ctx* cx, const int* idx, const float* s, float* v)
{
  const ps_ax_t ax = ps_axis(idx[0], s[0]), ay = ps_axis(idx[1], s[1]), az = ps_axis(idx[2], s[2]);
  const ps_res_t rx = ps_resolve(ax, cx->L[0], cx->per & 1u), ry = ps_resolve(ay, cx->L[1], cx->per & 2u), rz = ps_resolve(az, cx->L[2], cx->per & 4u);
  float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f, den = 0.0f;
  for (int jz = 0; jz < PS_NODES; ++jz)
    for (int jy = 0; jy < PS_NODES; ++jy)
      for (int jx = 0; jx < PS_NODES; ++jx) {
        const float w = (ax.w[jx] * ay.w[jy]) * az.w[jz];
        const ulong cell = ps_cell_of(cx, rx.c[jx], ry.c[jy], rz.c[jz]);
        const uint c = ps_class_of(cx, cell);
        if (c == PS_PRESSURE) continue;
        const uint outside = rx.out[jx] | ry.out[jy] | rz.out[jz];
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
        if (c == PS_WALL) {
        } else if (outside != 0u && c == PS_FLUID) {
        } else {
          u0 = ps_u_of(cx, 0u, cell);
          u1 = ps_u_of(cx, 1u, cell);
          u2 = ps_u_of(cx, 2u, cell);
        }
        n0 = n0 + w * u0;
        n1 = n1 + w * u1;
        n2 = n2 + w * u2;
        den = den + w;
      }
  v[0] = n0 / den;
  v[1] = n1 / den;
  v[2] = n2 / den;
}

static inline void ps_lost(const ps_ctx* cx, GLOBAL uint* acc, GLOBAL uint* health, const int* idx, const float* s, const float* f)
{
  const ps_ax_t ax = ps_axis(idx[0], s[0]), ay = ps_axis(idx[1], s[1]), az = ps_axis(idx[2], s[2]);
  const ps_res_t rx = ps_resolve(ax, cx->L[0], cx->per & 1u), ry = ps_resolve(ay, cx->L[1], cx->per & 2u), rz = ps_resolve(az, cx->L[2], cx->per & 4u);
  for (int jz = 0; jz < PS_NODES; ++jz)
    for (int jy = 0; jy < PS_NODES; ++jy)
      for (int jx = 0; jx < PS_NODES; ++jx) {
        const uint outside = rx.out[jx] | ry.out[jy] | rz.out[jz];
        const uint c = ps_class_of(cx, ps_cell_of(cx, rx.c[jx], ry.c[jy], rz.c[jz]));
        if (outside == 0u && c == PS_FLUID) continue;
        const float w = (ax.w[jx] * ay.w[jy]) * az.w[jz];
        for (uint a = 0; a < 3u; ++a) {
          const float contribution = f[a] * w;
          if (contribution != 0.0f) ps_acc(acc, health, a, contribution);
        }
      }
}

static inline void ps_fail(GLOBAL uint* health, GLOBAL uint* fail, const uint i, const ulong id, const ulong step_number, const uint what, const float moved)
{
  const uint step = (uint)step_number;
  const uint old = atomic_min(&health[1], step);
  if (old >= step) {
    atomic_min(&health[2], i);
    fail[6u * i] = what;
    fail[6u * i + 1u] = as_uint(moved);
    fail[6u * i + 2u] = (uint)id;
    fail[6u * i + 3u] = (uint)(id >> 32);
    fail[6u * i + 4u] = (uint)step_number;
    fail[6u * i + 5u] = (uint)(step_number >> 32);
  }
  atomic_inc(&health[0]);
}

/* 0: stays, 1: outside the domain, 2: at an outlet, 3: in a wall, 4: the cell next to the particle is not stored in this block */
static inline uint ps_reason(const ps_ctx* cx, const int* i, const float* s)
{
  for (int a = 0; a < 3; ++a) {
    if (((cx->per >> a) & 1u) != 0u) continue;
    const int L = cx->L[a];
    if (i[a] < -1 || (i[a] == -1 && s[a] < 0.5f) || (i[a] == L - 1 && s[a] >= 0.5f) || i[a] >= L) return 1u;
  }
  int ic[3], nc[3];
  for (int a = 0; a < 3; ++a) {
    const int L = cx->L[a];
    const int nearest = i[a] + (s[a] < 0.5f ? 0 : 1);
    if (((cx->per >> a) & 1u) != 0u) {
      ic[a] = ps_mod(i[a], L);
      nc[a] = ps_mod(nearest, L);
    } else {
      ic[a] = i[a] < 0 ? 0 : (i[a] >= L ? L - 1 : i[a]);
      nc[a] = nearest < 0 ? 0 : (nearest >= L ? L - 1 : nearest);
    }
  }
  if (ps_stored(cx, nc[0], nc[1], nc[2]) == 0u) return 4u;
  if (ps_class_of(cx, ps_cell_of(cx, ic[0], ic[1], ic[2])) == PS_PRESSURE) return 2u;
  if (ps_class_of(cx, ps_cell_of(cx, nc[0], nc[1], nc[2])) == PS_WALL) return 3u;
  return 0u;
}
)CL";

const char* const kStepText = R"CL(
KERNEL void particle_step(GLOBAL uchar* pb, const uint cap, const uint nown, const ulong step_number, const int L0, const int L1, const int L2, const uint pmask,
                          GLOBAL uint* health, GLOBAL uint* fail, GLOBAL uint* acc%ARGS%)
{
  const uint i = (uint)get_global_id(0);
  if (i >= nown) return;
  GLOBAL uchar* act = ps_active(pb, cap);
  if (act[i] == 0) return;
  ps_ctx cx;
  cx.L[0] = L0;
  cx.L[1] = L1;
  cx.L[2] = L2;
  cx.per = pmask;
%CTX%
  int index[3];
  float offset[3];
  for (uint a = 0; a < 3u; ++a) {
    index[a] = ps_idx(pb, cap, a)[i];
    offset[a] = as_float(ps_off(pb, cap, a)[i]);
  }
  const uint valid = (uint)ps_valid(pb, cap)[i];
  if (valid == 0u) {
    const uint why = ps_reason(&cx, index, offset);
    if (why != 0u) {
      act[i] = 0;
      atomic_inc(&acc[why == 3u ? 0u : (why == 1u ? 1u : 2u)]);
      return;
    }
  }
  float v[3];
  ps_interp(&cx, index, offset, v);
  float d[3];
  for (uint a = 0; a < 3u; ++a) d[a] = v[a];
%AB%
  for (uint a = 0; a < 3u; ++a) {
    if (!(fabs(d[a]) < 1.0f)) {
      ps_fail(health, fail, i, ps_id(pb, cap)[i], step_number, a, d[a]);
      return;
    }
  }
%STORE_UPREV%
  ps_valid(pb, cap)[i] = (uchar)1;
  for (uint a = 0; a < 3u; ++a) {
    const float s1 = offset[a] + d[a];
    const int k = (int)floor(s1);
    index[a] += k;
    float s2 = s1 - (float)k;
    if (s2 == 1.0f) {
      s2 = 0.0f;
      index[a] += 1;
    }
    offset[a] = s2;
    if (((pmask >> a) & 1u) != 0u) index[a] = ps_mod(index[a], cx.L[a]);
    ps_idx(pb, cap, a)[i] = index[a];
    ps_off(pb, cap, a)[i] = as_uint(s2);
  }
  const uint why = ps_reason(&cx, index, offset);
  if (why == 4u) {
    uint far = 0u;
    for (uint a = 1; a < 3u; ++a) far = fabs(d[a]) > fabs(d[far]) ? a : far;
    ps_fail(health, fail, i, ps_id(pb, cap)[i], step_number, 4u + far, d[far]);
  } else if (why != 0u) {
    act[i] = 0;
    atomic_inc(&acc[why == 3u ? 0u : (why == 1u ? 1u : 2u)]);
  }
}

)CL";

/* The force that falls on cells outside the fluid. A pass of its own after the particles have changed blocks: at a new position beyond its block, a particle asks for cells that the block does not store. */
const char* const kLostText = R"CL(
KERNEL void particle_lost(GLOBAL uchar* pb, const uint cap, const uint nown, const int L0, const int L1, const int L2, const uint pmask, GLOBAL uint* health, GLOBAL uint* acc%ARGS%)
{
  const uint i = (uint)get_global_id(0);
  if (i >= nown) return;
  if (ps_active(pb, cap)[i] == (uchar)0 || ps_kind(pb, cap)[i] != (uchar)1) return;
  ps_ctx cx;
  cx.u = 0;
  cx.L[0] = L0;
  cx.L[1] = L1;
  cx.L[2] = L2;
  cx.per = pmask;
%CTX%
  int index[3];
  float offset[3], f[3];
  for (uint a = 0; a < 3u; ++a) {
    index[a] = ps_idx(pb, cap, a)[i];
    offset[a] = as_float(ps_off(pb, cap, a)[i]);
    f[a] = as_float(ps_force(pb, cap, a)[i]);
  }
  ps_lost(&cx, acc, health, index, offset, f);
}

)CL";

const char* const kFinishText = R"CL(
KERNEL void particle_finish(GLOBAL uint* acc, GLOBAL ulong* st)
{
  if (get_global_id(0) != 0) return;
  for (uint k = 0; k < 3u; ++k) { st[k] += (ulong)acc[k]; acc[k] = 0u; }
  for (uint c = 0; c < 3u; ++c) {
    ulong lo = 0ul, hi = 0ul;
    for (uint k = 0; k < 8u; ++k) {
      const ulong a = (ulong)acc[3u + 9u * c + k];
      acc[3u + 9u * c + k] = 0u;
      const uint sh = 8u * k;
      const ulong xlo = a << sh;
      const ulong xhi = sh == 0u ? 0ul : (a >> (64u - sh));
      const ulong nlo = lo + xlo;
      hi += xhi + (nlo < lo ? 1ul : 0ul);
      lo = nlo;
    }
    const uint hv = acc[3u + 9u * c + 8u];
    acc[3u + 9u * c + 8u] = 0u;
    hi += (ulong)(long)(int)hv;
    const ulong slo = st[3u + 2u * c];
    const ulong nlo = slo + lo;
    st[4u + 2u * c] += hi + (nlo < slo ? 1ul : 0ul);
    st[3u + 2u * c] = nlo;
  }
}
)CL";

void replace_all(std::string& s, const std::string& from, const std::string& to) {
    for (std::size_t at = s.find(from); at != std::string::npos; at = s.find(from, at + to.size())) s.replace(at, from.size(), to);
}

std::string kernel_text(int kernel) {
    std::string t;
    t += "#define PS_NODES " + std::to_string(kernel == 0 ? 2 : kernel == 1 ? 3 : 4) + "\n";
    t += "typedef struct { int n[4]; float w[4]; } ps_ax_t;\n";
    switch (kernel) {
        case 0:
            t += "static inline float ps_phi(const float r) { return r <= 1.0f ? 1.0f - r : 0.0f; }\n";
            t += "static inline ps_ax_t ps_axis(const int i, const float s)\n{\n  ps_ax_t a;\n  for (int j = 0; j < 4; ++j) { a.n[j] = 0; a.w[j] = 0.0f; }\n"
                 "  for (int j = 0; j < 2; ++j) { a.n[j] = i + j; a.w[j] = ps_phi(fabs(s - (float)j)); }\n  return a;\n}\n";
            break;
        case 1:
            t += "static inline float ps_phi(const float r)\n{\n  if (r <= 0.5f) return (1.0f + sqrt(fmax(0.0f, 1.0f - 3.0f * r * r))) / 3.0f;\n"
                 "  if (r <= 1.5f) return (5.0f - 3.0f * r - sqrt(fmax(0.0f, -2.0f + 6.0f * r - 3.0f * r * r))) / 6.0f;\n  return 0.0f;\n}\n";
            t += "static inline ps_ax_t ps_axis(const int i, const float s)\n{\n  ps_ax_t a;\n  for (int j = 0; j < 4; ++j) { a.n[j] = 0; a.w[j] = 0.0f; }\n"
                 "  int b = i;\n  float r = s;\n  if (s >= 0.5f) { b = i + 1; r = s - 1.0f; }\n"
                 "  for (int j = 0; j < 3; ++j) { a.n[j] = b + j - 1; a.w[j] = ps_phi(fabs(r - (float)(j - 1))); }\n  return a;\n}\n";
            break;
        case 2:
            t += "static inline float ps_phi(const float r)\n{\n  if (r <= 1.0f) return (3.0f - 2.0f * r + sqrt(fmax(0.0f, 1.0f + 4.0f * r - 4.0f * r * r))) / 8.0f;\n"
                 "  if (r <= 2.0f) return (5.0f - 2.0f * r - sqrt(fmax(0.0f, -7.0f + 12.0f * r - 4.0f * r * r))) / 8.0f;\n  return 0.0f;\n}\n";
            break;
        default:
            t += "static inline float ps_phi(const float r) { return r <= 2.0f ? 0.25f * (1.0f + cos(1.57079632679489661923f * r)) : 0.0f; }\n";
            break;
    }
    if (kernel >= 2)
        t += "static inline ps_ax_t ps_axis(const int i, const float s)\n{\n  ps_ax_t a;\n  for (int j = 0; j < 4; ++j) { a.n[j] = i + j - 1; a.w[j] = ps_phi(fabs(s - (float)(j - 1))); }\n  return a;\n}\n";
    return t;
}

const char* const kHarnessBinding = R"CL(
typedef struct { GLOBAL const float* u; GLOBAL const uchar* cls; ulong nc; int L[3]; uint per; } ps_ctx;
static inline ulong ps_cell_of(const ps_ctx* c, const int x, const int y, const int z) { return (ulong)x + (ulong)c->L[0] * ((ulong)y + (ulong)c->L[1] * (ulong)z); }
static inline float ps_u_of(const ps_ctx* c, const uint comp, const ulong n) { return c->u[(ulong)comp * c->nc + n]; }
static inline uint ps_class_of(const ps_ctx* c, const ulong n) { return (uint)c->cls[n]; }
static inline uint ps_stored(const ps_ctx* c, const int x, const int y, const int z) { return 1u; }
)CL";

std::string lost_text(const std::string& args, const std::string& ctx) {
    std::string t = kLostText;
    replace_all(t, "%ARGS%", args);
    replace_all(t, "%CTX%", ctx);
    return t;
}

std::string assemble_text(const ParticleStepOptions& o, const std::string& binding, const std::string& args, const std::string& ctx) {
    std::string t = std::string(particle_layout_source()) + kernel_text(o.kernel) + kClassDefs + binding + kDefsText;
    std::string step = kStepText;
    replace_all(step, "%ARGS%", args);
    replace_all(step, "%CTX%", ctx);
    replace_all(step, "%KNAME%", o.kernel == 0 ? "phi2" : o.kernel == 1 ? "phi3" : o.kernel == 2 ? "phi4" : "phi4p");
    replace_all(step, "%NODES%", o.kernel == 0 ? "2" : o.kernel == 1 ? "3" : "4");
    replace_all(step, "%AB%", o.adams_bashforth ? "  if (valid != 0u)\n    for (uint a = 0; a < 3u; ++a) d[a] = 1.5f * v[a] - 0.5f * as_float(ps_uprev(pb, cap, a)[i]);" : "");
    replace_all(step, "%STORE_UPREV%", o.adams_bashforth ? "  for (uint a = 0; a < 3u; ++a) ps_uprev(pb, cap, a)[i] = as_uint(v[a]);" : "");
    return t + step;
}

}

std::string particle_finish_source() { return kFinishText; }

std::string particle_lost_production_source() {
    return lost_text(", const GLOBAL fld_celltype_t* restrict fld_celltype, const int ps_ox, const int ps_oy, const int ps_oz", "  cx.ct = fld_celltype;\n  cx.org[0] = ps_ox;\n  cx.org[1] = ps_oy;\n  cx.org[2] = ps_oz;");
}

std::string particle_weights_source(int kernel) { return kernel_text(kernel); }

const char* particle_class_defs() { return kClassDefs; }

std::string particle_step_harness_source(const ParticleStepOptions& o) {
    return particle_finish_source() + assemble_text(o, kHarnessBinding, ", GLOBAL const float* gu, GLOBAL const uchar* gcls, const uint ncell", "  cx.u = gu;\n  cx.cls = gcls;\n  cx.nc = (ulong)ncell;") +
           lost_text(", GLOBAL const uchar* gcls, const uint ncell", "  cx.cls = gcls;\n  cx.nc = (ulong)ncell;");
}

std::vector<backend::KernelSignature> particle_step_harness_signatures() {
    return {
        {"particle_step",
         {{"pb", A::buffer}, {"cap", A::u32}, {"nown", A::u32}, {"step_number", A::u64}, {"L0", A::i32}, {"L1", A::i32}, {"L2", A::i32}, {"pmask", A::u32}, {"health", A::buffer}, {"fail", A::buffer}, {"acc", A::buffer},
          {"gu", A::buffer_const}, {"gcls", A::buffer_const}, {"ncell", A::u32}}},
        {"particle_lost",
         {{"pb", A::buffer}, {"cap", A::u32}, {"nown", A::u32}, {"L0", A::i32}, {"L1", A::i32}, {"L2", A::i32}, {"pmask", A::u32}, {"health", A::buffer}, {"acc", A::buffer}, {"gcls", A::buffer_const}, {"ncell", A::u32}}},
        {"particle_finish", {{"acc", A::buffer}, {"st", A::buffer}}},
    };
}

static std::string ps_u_of_text(int u_components) {
    if (u_components >= 3) return "static inline float ps_u_of(const ps_ctx* c, const uint comp, const ulong n) { return fld_u_ld(c->u, (ulong)comp * (ulong)N_PAD + n); }\n";
    return "static inline float ps_u_of(const ps_ctx* c, const uint comp, const ulong n) { return comp >= " + std::to_string(u_components) + "u ? 0.0f : fld_u_ld(c->u, (ulong)comp * (ulong)N_PAD + n); }\n";
}

std::string particle_step_production_source(const ParticleStepOptions& o, const BlockGeometry& block, int u_components) {
    const std::array<std::uint32_t, 3> pad = block.pad(), padded = block.padded();
    std::string binding =
        "\n"
        "typedef struct { GLOBAL const fld_u_t* u; GLOBAL const fld_celltype_t* ct; int L[3]; int org[3]; uint per; } ps_ctx;\n"
        "static inline int ps_wrap(const int v, const int L) { const int r = v % L; return r < 0 ? r + L : r; }\n"
        "static inline uint ps_sto(const int x, const int org, const int pad, const int L, const uint periodic) { return (uint)(periodic != 0u ? ps_wrap(x - org + pad, L) : x - org + pad); }\n"
        "static inline ulong ps_cell_of(const ps_ctx* c, const int x, const int y, const int z)\n{\n"
        "  return (ulong)ps_sto(x, c->org[0], " + std::to_string(pad[0]) + ", c->L[0], c->per & 1u) + (ulong)" + std::to_string(padded[0]) + "u * ((ulong)ps_sto(y, c->org[1], " + std::to_string(pad[1]) +
        ", c->L[1], c->per & 2u) + (ulong)" + std::to_string(padded[1]) + "u * (ulong)ps_sto(z, c->org[2], " + std::to_string(pad[2]) + ", c->L[2], c->per & 4u));\n}\n"
        "static inline uint ps_stored(const ps_ctx* c, const int x, const int y, const int z)\n{\n"
        "  return ps_sto(x, c->org[0], " + std::to_string(pad[0]) + ", c->L[0], c->per & 1u) < " + std::to_string(padded[0]) + "u && ps_sto(y, c->org[1], " + std::to_string(pad[1]) + ", c->L[1], c->per & 2u) < " +
        std::to_string(padded[1]) + "u && ps_sto(z, c->org[2], " + std::to_string(pad[2]) + ", c->L[2], c->per & 4u) < " + std::to_string(padded[2]) + "u ? 1u : 0u;\n}\n"
        + ps_u_of_text(u_components) +
        "static inline uint ps_class_of(const ps_ctx* c, const ulong n)\n{\n  const uint k = (uint)CELL_KIND(fld_celltype_ld(c->ct, n));\n"
        "#ifdef KIND_WALL\n  if (k == (uint)KIND_WALL) return PS_WALL;\n#endif\n#ifdef KIND_MOVING_WALL\n  if (k == (uint)KIND_MOVING_WALL) return PS_MOVING;\n#endif\n"
        "#ifdef KIND_EQUILIBRIUM\n  if (k == (uint)KIND_EQUILIBRIUM) return PS_EQUIL;\n#endif\n#ifdef KIND_PRESSURE\n  if (k == (uint)KIND_PRESSURE) return PS_PRESSURE;\n#endif\n  return PS_FLUID;\n}\n";
    return assemble_text(o, binding, ", const GLOBAL fld_u_t* restrict fld_u, const GLOBAL fld_celltype_t* restrict fld_celltype, const int ps_ox, const int ps_oy, const int ps_oz",
                         "  cx.u = fld_u;\n  cx.ct = fld_celltype;\n  cx.org[0] = ps_ox;\n  cx.org[1] = ps_oy;\n  cx.org[2] = ps_oz;");
}

std::uint32_t particle_capacity_bound(int kernel) {
    const std::uint32_t nodes = kernel == 0 ? 8u : kernel == 1 ? 27u : 64u;
    return (1u << 24) / nodes;
}

void particle_check_capacity(int kernel, std::uint64_t capacity) {
    const std::uint32_t bound = particle_capacity_bound(kernel);
    if (capacity > bound)
        throw Error(ErrorKind::Configuration, "ARCH-33: the particle capacity " + std::to_string(capacity) + " exceeds " + std::to_string(bound) + " = floor(2^24 / " + std::to_string(kernel == 0 ? 8 : kernel == 1 ? 27 : 64) +
                                                  ") allowed for the kernel " + (kernel == 0 ? "phi2" : kernel == 1 ? "phi3" : kernel == 2 ? "phi4" : "phi4'") +
                                                  ": the byte-limb accumulators of the lost force would wrap (2^24 contributions per component and pass)");
}

ParticleStepOptions particle_step_options(const ModelConfig& cfg) {
    ParticleStepOptions o;
    const auto value = [&](const char* name) {
        const auto it = cfg.params.find(name);
        return it == cfg.params.end() || it->second.v.empty() ? 0.0 : it->second.v.front();
    };
    o.kernel = static_cast<int>(value("kernel"));
    o.adams_bashforth = static_cast<int>(value("integrator")) == 1;
    return o;
}

}
