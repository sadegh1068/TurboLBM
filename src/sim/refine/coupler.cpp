#include "sim/refine/coupler.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "base/error.hpp"
#include "base/util.hpp"
#include "model/gen_storage/gen_storage.hpp"
#include "model/gen_streaming/slot_tables.hpp"

namespace turbolbm::sim::refine {

namespace {

std::string fmt_f(double v) {
    std::ostringstream os;
    os << std::setprecision(9) << std::scientific << static_cast<float>(v) << "f";
    return os.str();
}

std::uint32_t wrap_host(int v, std::uint32_t n) {
    int r = v % static_cast<int>(n);
    if (r < 0) r += static_cast<int>(n);
    return static_cast<std::uint32_t>(r);
}

void splice_line(std::string& s, const std::string& marker, const std::string& text) {
    for (std::size_t at = s.find(marker); at != std::string::npos; at = s.find(marker, at)) {
        const std::size_t nl = s.rfind('\n', at);
        const std::size_t b = (nl == std::string::npos) ? 0 : nl + 1;
        const std::size_t e = s.find('\n', at) + 1;
        s.replace(b, e - b, text);
        at = b + text.size();
    }
}

void splice_inline(std::string& s, const std::string& marker, const std::string& text) {
    for (std::size_t at = s.find(marker); at != std::string::npos; at = s.find(marker, at)) {
        s.replace(at, marker.size(), text);
        at += text.size();
    }
}

}

std::string generate_coupler_source(const CouplerSpec& sp, std::size_t snap_count) {
    const Lattice& lat = *sp.lat;
    const Lattice* lat_g = sp.lat_g;
    const int Q = lat.q;
    const int D = lat.dim;
    const int stencil_n = (D == 3) ? 27 : 9;
    const model::SlotTables st = model::slot_tables(lat);
    const std::uint64_t nc = static_cast<std::uint64_t>(sp.shape_c[0]) * sp.shape_c[1] * sp.shape_c[2];
    const std::uint64_t nf = static_cast<std::uint64_t>(sp.shape_f[0]) * sp.shape_f[1] * sp.shape_f[2];
    const std::uint64_t ns = std::max<std::uint64_t>(1, snap_count);

    std::ostringstream o;
    o << "#define GLOBAL __global\n"
      << "#define KERNEL __kernel\n"
      << "#define REF_Q " << Q << "\n"
      << "#define REF_DIM " << D << "\n"
      << "#define STENCIL_N " << stencil_n << "\n"
      << "#define LES_MODE " << static_cast<int>(sp.les_mode) << "\n"
      << "#define LES_CS2 " << (sp.les_mode == LesMode::smagorinsky ? "les_cs2" : fmt_f(sp.les_cs * sp.les_cs)) << "\n"
      << "#define REF_TRT " << (sp.trt ? 1 : 0) << "\n"
      << "#define REF_MRT " << (sp.mrt_neq_c2f.empty() ? 0 : 1) << "\n"
      << "#define NX_C " << sp.shape_c[0] << "u\n"
      << "#define NY_C " << sp.shape_c[1] << "u\n"
      << "#define NZ_C " << sp.shape_c[2] << "u\n"
      << "#define N_C " << nc << "ul\n"
      << "#define NX_F " << sp.shape_f[0] << "u\n"
      << "#define NY_F " << sp.shape_f[1] << "u\n"
      << "#define NZ_F " << sp.shape_f[2] << "u\n"
      << "#define N_F " << nf << "ul\n"
      << "#define LO_X " << sp.lo[0] << "\n"
      << "#define LO_Y " << sp.lo[1] << "\n"
      << "#define LO_Z " << sp.lo[2] << "\n"
      << "#define HI_X " << sp.hi[0] << "\n"
      << "#define HI_Y " << sp.hi[1] << "\n"
      << "#define HI_Z " << sp.hi[2] << "\n"
      << "#define PAD_LO_X " << sp.pad_lo[0] << "\n"
      << "#define PAD_LO_Y " << sp.pad_lo[1] << "\n"
      << "#define PAD_LO_Z " << sp.pad_lo[2] << "\n"
      << "#define N_SNAP " << ns << "ul\n"
      << "#define PER_X " << (sp.periodic_c[0] ? 1 : 0) << "\n"
      << "#define PER_Y " << (sp.periodic_c[1] ? 1 : 0) << "\n"
      << "#define PER_Z " << (sp.periodic_c[2] ? 1 : 0) << "\n"
      << "#define KIND_MASK_C " << sp.kind_mask_c << "u\n"
      << "#define KIND_FLUID_C " << sp.kind_fluid_c << "u\n"
      << "#define KIND_MASK_F " << sp.kind_mask_f << "u\n"
      << "#define KIND_FLUID_F " << sp.kind_fluid_f << "u\n";
    if (sp.moving_wall) {
        o << "#define KIND_MOVING_WALL_C " << sp.kind_moving_wall_c << "u\n"
          << "#define MW_ADJ_MASK_C " << sp.moving_adj_mask_c << "u\n"
          << "#define MW_ADJ_SET_C " << sp.moving_adj_set_c << "u\n";
    }
    o << "\n";

    std::vector<model::StorageBuffer> bufs = {
        {"pop_c", sp.storage_c, sp.stochastic_rounding},
        {"pop_f", sp.storage_f, sp.stochastic_rounding},
        {"ct_c", sp.celltype_elem_c},
        {"ct_f", sp.celltype_elem_f},
    };
    if (sp.moving_wall) bufs.push_back({"u_c", sp.u_elem_c});
    if (lat_g != nullptr) {
        bufs.push_back({"g_c", sp.storage_g_c, sp.stochastic_rounding});
        bufs.push_back({"g_f", sp.storage_g_f, sp.stochastic_rounding});
    }
    o << model::accessor_section(bufs, sp.f16s_variant) << "\n";

    o << "static __constant int CX[REF_Q] = {";
    for (int k = 0; k < Q; ++k) o << (k ? ", " : "") << lat.c[static_cast<std::size_t>(k)][0];
    o << "};\nstatic __constant int CY[REF_Q] = {";
    for (int k = 0; k < Q; ++k) o << (k ? ", " : "") << lat.c[static_cast<std::size_t>(k)][1];
    o << "};\nstatic __constant int CZ[REF_Q] = {";
    for (int k = 0; k < Q; ++k) o << (k ? ", " : "") << lat.c[static_cast<std::size_t>(k)][2];
    o << "};\nstatic __constant float W[REF_Q] = {";
    for (int k = 0; k < Q; ++k) o << (k ? ", " : "") << fmt_f(lat.w[static_cast<std::size_t>(k)]);
    o << "};\nstatic __constant int OPP[REF_Q] = {";
    for (int k = 0; k < Q; ++k) o << (k ? ", " : "") << lat.opp[static_cast<std::size_t>(k)];
    o << "};\n";
    if (!sp.mrt_neq_c2f.empty()) {
        o << "static __constant float NEQ_C2F[REF_Q * REF_Q] = {";
        for (std::size_t i = 0; i < sp.mrt_neq_c2f.size(); ++i) o << (i ? ", " : "") << fmt_f(sp.mrt_neq_c2f[i]);
        o << "};\nstatic __constant float NEQ_F2C[REF_Q * REF_Q] = {";
        for (std::size_t i = 0; i < sp.mrt_neq_f2c.size(); ++i) o << (i ? ", " : "") << fmt_f(sp.mrt_neq_f2c[i]);
        o << "};\n";
    }

    o << "static __constant int SLOT_P0[REF_Q] = {";
    for (int k = 0; k < Q; ++k) o << (k ? ", " : "") << st.load[0][static_cast<std::size_t>(k)].slot;
    o << "};\nstatic __constant int DIR_P0[REF_Q] = {";
    for (int k = 0; k < Q; ++k) o << (k ? ", " : "") << st.load[0][static_cast<std::size_t>(k)].dir;
    o << "};\nstatic __constant int SLOT_P1[REF_Q] = {";
    for (int k = 0; k < Q; ++k) o << (k ? ", " : "") << st.load[1][static_cast<std::size_t>(k)].slot;
    o << "};\nstatic __constant int DIR_P1[REF_Q] = {";
    for (int k = 0; k < Q; ++k) o << (k ? ", " : "") << st.load[1][static_cast<std::size_t>(k)].dir;
    o << "};\n\n";

    std::string g_tables;
    if (lat_g != nullptr) {
        const int Qg = lat_g->q;
        const model::SlotTables stg = model::slot_tables(*lat_g);
        std::ostringstream gt;
        gt << "#define REF_SCALAR 1\n"
           << "#define G_Q " << Qg << "\n"
           << "#define G_INV_CS2 " << fmt_f(1.0 / lat_g->cs2) << "\n"
           << "#define T_REF " << fmt_f(sp.T_ref) << "\n"
           << "static __constant int G_CX[G_Q] = {";
        for (int k = 0; k < Qg; ++k) gt << (k ? ", " : "") << lat_g->c[static_cast<std::size_t>(k)][0];
        gt << "};\nstatic __constant int G_CY[G_Q] = {";
        for (int k = 0; k < Qg; ++k) gt << (k ? ", " : "") << lat_g->c[static_cast<std::size_t>(k)][1];
        gt << "};\nstatic __constant int G_CZ[G_Q] = {";
        for (int k = 0; k < Qg; ++k) gt << (k ? ", " : "") << lat_g->c[static_cast<std::size_t>(k)][2];
        gt << "};\nstatic __constant float G_W[G_Q] = {";
        for (int k = 0; k < Qg; ++k) gt << (k ? ", " : "") << fmt_f(lat_g->w[static_cast<std::size_t>(k)]);
        gt << "};\nstatic __constant int G_SLOT_P0[G_Q] = {";
        for (int k = 0; k < Qg; ++k) gt << (k ? ", " : "") << stg.load[0][static_cast<std::size_t>(k)].slot;
        gt << "};\nstatic __constant int G_DIR_P0[G_Q] = {";
        for (int k = 0; k < Qg; ++k) gt << (k ? ", " : "") << stg.load[0][static_cast<std::size_t>(k)].dir;
        gt << "};\nstatic __constant int G_SLOT_P1[G_Q] = {";
        for (int k = 0; k < Qg; ++k) gt << (k ? ", " : "") << stg.load[1][static_cast<std::size_t>(k)].slot;
        gt << "};\nstatic __constant int G_DIR_P1[G_Q] = {";
        for (int k = 0; k < Qg; ++k) gt << (k ? ", " : "") << stg.load[1][static_cast<std::size_t>(k)].dir;
        gt << "};\n\n";
        g_tables = gt.str();
    }
    o << g_tables;

    std::ostringstream raw;
    raw << R"(
static inline uint wrap_u(const int v, const uint n) {
    int r = v % (int)n;
    if (r < 0) r += (int)n;
    return (uint)r;
}

static inline ulong slot_addr(const uint x, const uint y, const uint z,
                              const uint nx, const uint ny, const uint nz, const ulong np,
                              const int k, const uint parity) {
    const int slot = (parity == 0u) ? SLOT_P0[k] : SLOT_P1[k];
    const int dir  = (parity == 0u) ? DIR_P0[k]  : DIR_P1[k];
    uint mx = x, my = y, mz = z;
    if (dir != 0) {
        mx = wrap_u((int)x + CX[dir], nx);
        my = wrap_u((int)y + CY[dir], ny);
        mz = wrap_u((int)z + CZ[dir], nz);
    }
    const ulong m = (ulong)mx + (ulong)nx * ((ulong)my + (ulong)ny * (ulong)mz);
    return (ulong)slot * np + m;
}

@G_ADDR@
static inline float feq_sh_k(const int k, const float rho, const float ux, const float uy, const float uz) {
    const float uu = ux * ux + uy * uy + uz * uz;
    const float C = -3.0f * uu;
    const float B = 3.0f * ((float)CX[k] * ux + (float)CY[k] * uy + (float)CZ[k] * uz);
    return W[k] * rho * (0.5f * (B * B + C) + B) + W[k] * (rho - 1.0f);
}

static inline float guo_source_k(const int k, const float ux, const float uy, const float uz,
                                 const float fx, const float fy, const float fz) {
    const float cu = (float)CX[k] * ux + (float)CY[k] * uy + (float)CZ[k] * uz;
    const float cF = (float)CX[k] * fx + (float)CY[k] * fy + (float)CZ[k] * fz;
    const float uF = ux * fx + uy * fy + uz * fz;
    return W[k] * (3.0f * (cF - uF) + 9.0f * cu * cF);
}

#if LES_MODE == 1
static inline float pi_neq_norm(const float fneq[REF_Q]) {
    float pxx = 0.0f, pyy = 0.0f, pzz = 0.0f, pxy = 0.0f, pyz = 0.0f, pxz = 0.0f;
    for (int k = 0; k < REF_Q; ++k) {
        const float d = fneq[k];
        const float cx = (float)CX[k], cy = (float)CY[k], cz = (float)CZ[k];
        pxx += cx * cx * d;
        pyy += cy * cy * d;
        pzz += cz * cz * d;
        pxy += cx * cy * d;
        pyz += cy * cz * d;
        pxz += cx * cz * d;
    }
    const float n2 = pxx * pxx + pyy * pyy + pzz * pzz + 2.0f * (pxy * pxy + pyz * pyz + pxz * pxz);
    return sqrt(fmax(0.0f, n2));
}
#endif

static inline void lagrange3_weights(const float s, const int vm, const int v0, const int vp, float w[3]) {
    if (vm != 0 && v0 != 0 && vp != 0) {
        w[0] = 0.5f * s * (s - 1.0f);
        w[1] = 1.0f - s * s;
        w[2] = 0.5f * s * (s + 1.0f);
    } else if (v0 != 0 && vp != 0) {
        w[0] = 0.0f;
        w[1] = 1.0f - s;
        w[2] = s;
    } else if (vm != 0 && v0 != 0) {
        w[0] = -s;
        w[1] = 1.0f + s;
        w[2] = 0.0f;
    } else if (v0 != 0) {
        w[0] = 0.0f;
        w[1] = 1.0f;
        w[2] = 0.0f;
    } else if (vm != 0 && vp != 0) {
        w[0] = 0.5f * (1.0f - s);
        w[1] = 0.0f;
        w[2] = 0.5f * (1.0f + s);
    } else if (vm != 0) {
        w[0] = 1.0f; w[1] = 0.0f; w[2] = 0.0f;
    } else if (vp != 0) {
        w[0] = 0.0f; w[1] = 0.0f; w[2] = 1.0f;
    } else {
        w[0] = 0.0f; w[1] = 0.0f; w[2] = 0.0f;
    }
}

KERNEL void refine_snap_coarse(
    const GLOBAL uint4* restrict snap_cells,
    const uint snap_count,
    const GLOBAL pop_c_t* restrict pop_c,
    const GLOBAL ct_c_t* restrict ct_c,
    const GLOBAL float* restrict nut_c,
    GLOBAL float* restrict snap_pop,
    GLOBAL uchar* restrict snap_valid,
    GLOBAL float* restrict snap_nut,
    const uint parity_c@G_SNAP_ARGS@@MW_SNAP_ARGS@)
{
    const uint gid = (uint)get_global_id(0);
    if (gid >= snap_count) return;
    const uint4 sc = snap_cells[gid];
    const uint cx = sc.x, cy = sc.y, cz = sc.z;
    const ulong nc = (ulong)cx + (ulong)NX_C * ((ulong)cy + (ulong)NY_C * (ulong)cz);

    const uint cword = (uint)ct_c_ld(ct_c, nc);
    const uchar is_fluid = ((cword & KIND_MASK_C) == KIND_FLUID_C) ? (uchar)1u : (uchar)0u;
    snap_valid[gid] = is_fluid;
    if (is_fluid != 0u) {
        for (int k = 0; k < REF_Q; ++k) {
            const ulong a = slot_addr(cx, cy, cz, NX_C, NY_C, NZ_C, N_C, k, parity_c);
            snap_pop[(ulong)k * N_SNAP + (ulong)gid] = pop_c_ld(pop_c, a);
        }
@MW_SNAP_APPLY@
@G_SNAP_LOAD@
#if LES_MODE == 2
        snap_nut[gid] = fmax(0.0f, nut_c[nc]);
#endif
    } else {
        for (int k = 0; k < REF_Q; ++k) {
            snap_pop[(ulong)k * N_SNAP + (ulong)gid] = 0.0f;
        }
@G_SNAP_ZERO@
#if LES_MODE == 2
        snap_nut[gid] = 0.0f;
#endif
    }
#if LES_MODE != 2
    (void)nut_c;
    (void)snap_nut;
#endif
}

KERNEL void refine_c2f(
    const GLOBAL uint4* restrict ghost_cells,
    const GLOBAL int* restrict parent_stencil,
    const uint ghost_count,
    const GLOBAL float* restrict snap0,
    const GLOBAL uchar* restrict valid0,
    const GLOBAL float* restrict nut0,
    const GLOBAL float* restrict snap1,
    const GLOBAL uchar* restrict valid1,
    const GLOBAL float* restrict nut1,
    GLOBAL pop_f_t* restrict pop_f,
    const GLOBAL ct_f_t* restrict ct_f,
    const uint parity_f,
    const float alpha_t,
    const float tau_c,
    const float tau_f,
    const float trt_lambda,
    const float fc_x, const float fc_y, const float fc_z,
    const float ff_x, const float ff_y, const float ff_z@LES_ARGS@@CUM_ARGS@@G_C2F_ARGS@@EDGE_ARGS@)
{
    const uint gid = (uint)get_global_id(0);
    if (gid >= ghost_count) return;
    const uint4 g = ghost_cells[gid];
    const uint xf = g.x, yf = g.y, zf = g.z;
    const ulong pbase = (ulong)g.w * (ulong)STENCIL_N;
    const ulong nf = (ulong)xf + (ulong)NX_F * ((ulong)yf + (ulong)NY_F * (ulong)zf);

    const uint fword = (uint)ct_f_ld(ct_f, nf);
    if ((fword & KIND_MASK_F) != KIND_FLUID_F) return;
@EDGE_BEGIN@

    const int rx = (int)xf - PAD_LO_X;
    const int ry = (int)yf - PAD_LO_Y;
    const int dcx = (rx >= 0) ? (rx / 2) : ((rx - 1) / 2);
    const int dcy = (ry >= 0) ? (ry / 2) : ((ry - 1) / 2);
    const float sx_off = ((rx - 2 * dcx) == 0) ? -0.25f : 0.25f;
    const float sy_off = ((ry - 2 * dcy) == 0) ? -0.25f : 0.25f;
#if REF_DIM == 3
    const int rz = (int)zf - PAD_LO_Z;
    const int dcz = (rz >= 0) ? (rz / 2) : ((rz - 1) / 2);
    const float sz_off = ((rz - 2 * dcz) == 0) ? -0.25f : 0.25f;
#endif

#if REF_DIM == 3
    const int s_c  = 13;
    const int s_xm = 12, s_xp = 14;
    const int s_ym = 10, s_yp = 16;
    const int s_zm =  4, s_zp = 22;
#else
    const int s_c  = 4;
    const int s_xm = 3, s_xp = 5;
    const int s_ym = 1, s_yp = 7;
#endif

    const int id_c  = parent_stencil[pbase + (ulong)s_c];
    const int id_xm = parent_stencil[pbase + (ulong)s_xm];
    const int id_xp = parent_stencil[pbase + (ulong)s_xp];
    const int id_ym = parent_stencil[pbase + (ulong)s_ym];
    const int id_yp = parent_stencil[pbase + (ulong)s_yp];

    const int vx0 = (id_c  >= 0 && valid0[id_c]  != 0u) ? 1 : 0;
    const int vxm = (id_xm >= 0 && valid0[id_xm] != 0u) ? 1 : 0;
    const int vxp = (id_xp >= 0 && valid0[id_xp] != 0u) ? 1 : 0;
    const int vym = (id_ym >= 0 && valid0[id_ym] != 0u) ? 1 : 0;
    const int vyp = (id_yp >= 0 && valid0[id_yp] != 0u) ? 1 : 0;

    float wx[3], wy[3], wz[3];
    lagrange3_weights(sx_off, vxm, vx0, vxp, wx);
    lagrange3_weights(sy_off, vym, vx0, vyp, wy);
#if REF_DIM == 3
    const int id_zm = parent_stencil[pbase + (ulong)s_zm];
    const int id_zp = parent_stencil[pbase + (ulong)s_zp];
    const int vzm = (id_zm >= 0 && valid0[id_zm] != 0u) ? 1 : 0;
    const int vzp = (id_zp >= 0 && valid0[id_zp] != 0u) ? 1 : 0;
    lagrange3_weights(sz_off, vzm, vx0, vzp, wz);
    const int kz_lo = 0, kz_hi = 3;
#else
    wz[0] = 0.0f; wz[1] = 1.0f; wz[2] = 0.0f;
    const int kz_lo = 1, kz_hi = 2;
#endif

    float f_interp[REF_Q];
    for (int k = 0; k < REF_Q; ++k) f_interp[k] = 0.0f;
@G_C2F_DECL@
    float nut_interp = 0.0f;

    float wsum = 0.0f;
    const float w0_t = 1.0f - alpha_t;
    const float w1_t = alpha_t;

    for (int dz = kz_lo; dz < kz_hi; ++dz) {
        const float w_z = wz[dz];
        if (w_z == 0.0f) continue;
        for (int dy = 0; dy < 3; ++dy) {
            const float w_yz = w_z * wy[dy];
            if (w_yz == 0.0f) continue;
            for (int dx = 0; dx < 3; ++dx) {
                const float w = w_yz * wx[dx];
                if (w == 0.0f) continue;
#if REF_DIM == 3
                const int sidx = (dz * 3 + dy) * 3 + dx;
#else
                const int sidx = dy * 3 + dx;
#endif
                const int sid = parent_stencil[pbase + (ulong)sidx];
                if (sid < 0 || valid0[sid] == 0u) continue;
                if (w1_t > 0.0f && valid1[sid] == 0u) continue;
                wsum += w;
                if (w1_t == 0.0f) {
                    for (int k = 0; k < REF_Q; ++k) f_interp[k] += w * snap0[(ulong)k * N_SNAP + (ulong)sid];
@G_C2F_ACC0@
#if LES_MODE == 2
                    nut_interp += w * nut0[sid];
#endif
                } else {
                    for (int k = 0; k < REF_Q; ++k) {
                        const ulong off = (ulong)k * N_SNAP + (ulong)sid;
                        f_interp[k] += w * (w0_t * snap0[off] + w1_t * snap1[off]);
                    }
@G_C2F_ACC1@
#if LES_MODE == 2
                    nut_interp += w * (w0_t * nut0[sid] + w1_t * nut1[sid]);
#endif
                }
            }
        }
    }

    if (fabs(wsum) < 1.0e-4f) {
        if (vx0 != 0) {
            for (int k = 0; k < REF_Q; ++k) {
                const ulong off = (ulong)k * N_SNAP + (ulong)id_c;
                f_interp[k] = (w1_t == 0.0f) ? snap0[off] : (w0_t * snap0[off] + w1_t * snap1[off]);
            }
@G_C2F_CENTRE@
#if LES_MODE == 2
            nut_interp = (w1_t == 0.0f) ? nut0[id_c] : (w0_t * nut0[id_c] + w1_t * nut1[id_c]);
#endif
            wsum = 1.0f;
        } else {
            return;
        }
    }

    if (fabs(wsum - 1.0f) > 1.0e-6f) {
        const float inv = 1.0f / wsum;
        for (int k = 0; k < REF_Q; ++k) f_interp[k] *= inv;
@G_C2F_NORM@
#if LES_MODE == 2
        nut_interp *= inv;
#endif
    }
@EDGE_NUT@

    float sum_f = 0.0f, jx = 0.0f, jy = 0.0f, jz = 0.0f;
    for (int k = 0; k < REF_Q; ++k) {
        const float fk = f_interp[k];
        sum_f += fk;
        jx += (float)CX[k] * fk;
        jy += (float)CY[k] * fk;
        jz += (float)CZ[k] * fk;
    }
    const float rho = 1.0f + sum_f;
    const float inv_rho = 1.0f / rho;
    const float ux = (jx + 0.5f * fc_x) * inv_rho;
    const float uy = (jy + 0.5f * fc_y) * inv_rho;
    const float uz = (jz + 0.5f * fc_z) * inv_rho;

    float feq_arr[REF_Q];
    float fneq_arr[REF_Q];
    for (int k = 0; k < REF_Q; ++k) {
        const float feq = feq_sh_k(k, rho, ux, uy, uz);
        const float sc = guo_source_k(k, ux, uy, uz, fc_x, fc_y, fc_z);
        feq_arr[k] = feq;
        fneq_arr[k] = (f_interp[k] - feq) + 0.5f * sc;
    }

    float tau_eff_c = tau_c;
    float tau_eff_f = tau_f;
#if LES_MODE == 1
    {
        const float pi_mag = pi_neq_norm(fneq_arr);
        tau_eff_c = 0.5f * (tau_c + sqrt(tau_c * tau_c + 25.4558449f * LES_CS2 * pi_mag * inv_rho));
        tau_eff_f = tau_f + 0.5f * (tau_eff_c - tau_c);
    }
#elif LES_MODE == 2
    {
        const float nut_clamped = fmax(0.0f, nut_interp);
        tau_eff_c = tau_c + 3.0f * nut_clamped;
        tau_eff_f = tau_f + 1.5f * nut_clamped;
    }
#else
    (void)nut0;
    (void)nut1;
    (void)nut_interp;
#endif
    const float neq_scale = tau_eff_f / (2.0f * tau_eff_c);
@CUM_C2F_TRACE@
#if REF_TRT
    const float odd_scale = (0.5f + trt_lambda / (tau_eff_f - 0.5f)) / (2.0f * (0.5f + trt_lambda / (tau_eff_c - 0.5f)));
#else
    (void)trt_lambda;
#endif

    for (int k = 0; k < REF_Q; ++k) {
        const float sf = guo_source_k(k, ux, uy, uz, ff_x, ff_y, ff_z);
#if REF_TRT
        const float neq_even = 0.5f * (fneq_arr[k] + fneq_arr[OPP[k]]);
        const float neq_odd = 0.5f * (fneq_arr[k] - fneq_arr[OPP[k]]);
        const float f_out = feq_arr[k] + neq_scale * neq_even + odd_scale * neq_odd - 0.5f * sf;
#elif REF_MRT
        float neq_k = 0.0f;
        for (int l = 0; l < REF_Q; ++l) neq_k += NEQ_C2F[k * REF_Q + l] * fneq_arr[l];
        const float f_out = feq_arr[k] + neq_k - 0.5f * sf;
#else
        const float f_out = feq_arr[k] + neq_scale * fneq_arr[k]@CUM_TERM@ - 0.5f * sf;
#endif
        const ulong a = slot_addr(xf, yf, zf, NX_F, NY_F, NZ_F, N_F, k, parity_f);
        pop_f_st(pop_f, a, f_out);
    }
@G_C2F_STORE@
}
)";
    raw << R"(
static inline void restrict4_weights(const int v0, const int v1, const int v2, const int v3, float w[4]) {
    if (v0 != 0 && v1 != 0 && v2 != 0 && v3 != 0) {
        w[0] = -0.0625f; w[1] = 0.5625f; w[2] = 0.5625f; w[3] = -0.0625f;
    } else if (v1 != 0 && v2 != 0 && v3 != 0) {
        w[0] = 0.0f; w[1] = 0.375f; w[2] = 0.75f; w[3] = -0.125f;
    } else if (v0 != 0 && v1 != 0 && v2 != 0) {
        w[0] = -0.125f; w[1] = 0.75f; w[2] = 0.375f; w[3] = 0.0f;
    } else if (v1 != 0 && v2 != 0) {
        w[0] = 0.0f; w[1] = 0.5f; w[2] = 0.5f; w[3] = 0.0f;
    } else if (v1 != 0) {
        w[0] = 0.0f; w[1] = 1.0f; w[2] = 0.0f; w[3] = 0.0f;
    } else if (v2 != 0) {
        w[0] = 0.0f; w[1] = 0.0f; w[2] = 1.0f; w[3] = 0.0f;
    } else {
        w[0] = 0.0f; w[1] = 0.0f; w[2] = 0.0f; w[3] = 0.0f;
    }
}

static inline int fine_axis_idx(const int fidx, const uint NF, const int per_full) {
    if (per_full != 0) return (int)wrap_u(fidx, NF);
    if (fidx < 0 || fidx >= (int)NF) return -1;
    return fidx;
}

static inline int fine_cell_fluid(const GLOBAL ct_f_t* ct_f, const int fx, const int fy, const int fz) {
    if (fx < 0 || fy < 0 || fz < 0) return 0;
    const ulong nf = (ulong)fx + (ulong)NX_F * ((ulong)fy + (ulong)NY_F * (ulong)fz);
    return (((uint)ct_f_ld(ct_f, nf) & KIND_MASK_F) == KIND_FLUID_F) ? 1 : 0;
}

KERNEL void refine_f2c(
    GLOBAL pop_c_t* restrict pop_c,
    const GLOBAL ct_c_t* restrict ct_c,
    const uint parity_c,
    const GLOBAL pop_f_t* restrict pop_f,
    const GLOBAL ct_f_t* restrict ct_f,
    const GLOBAL float* restrict nut_f,
    const uint parity_f,
    const float tau_c,
    const float tau_f,
    const float trt_lambda,
    const float fc_x, const float fc_y, const float fc_z,
    const float ff_x, const float ff_y, const float ff_z@LES_ARGS@@CUM_ARGS@@G_F2C_ARGS@)
{
    const uint cov_nx = (uint)(HI_X - LO_X);
    const uint cov_ny = (uint)(HI_Y - LO_Y);
    const uint cov_nz = (uint)(HI_Z - LO_Z);
    const ulong total = (ulong)cov_nx * (ulong)cov_ny * (ulong)cov_nz;
    const ulong gid = (ulong)get_global_id(0);
    if (gid >= total) return;

    const uint lx = (uint)(gid % (ulong)cov_nx);
    const uint rem = (uint)(gid / (ulong)cov_nx);
    const uint ly = rem % cov_ny;
    const uint lz = rem / cov_ny;

    const uint cx = (uint)LO_X + lx;
    const uint cy = (uint)LO_Y + ly;
    const uint cz = (uint)LO_Z + lz;
    const ulong nc = (ulong)cx + (ulong)NX_C * ((ulong)cy + (ulong)NY_C * (ulong)cz);

    const uint cword = (uint)ct_c_ld(ct_c, nc);
    if ((cword & KIND_MASK_C) != KIND_FLUID_C) return;

    const int xf0 = PAD_LO_X + 2 * (int)lx;
    const int yf0 = PAD_LO_Y + 2 * (int)ly;
    const int per_fx = (PER_X != 0 && PAD_LO_X == 0) ? 1 : 0;
    const int per_fy = (PER_Y != 0 && PAD_LO_Y == 0) ? 1 : 0;

    int ix[4], iy[4], iz[4];
    for (int d = 0; d < 4; ++d) {
        ix[d] = fine_axis_idx(xf0 + d - 1, NX_F, per_fx);
        iy[d] = fine_axis_idx(yf0 + d - 1, NY_F, per_fy);
    }
#if REF_DIM == 3
    const int zf0 = PAD_LO_Z + 2 * (int)lz;
    const int per_fz = (PER_Z != 0 && PAD_LO_Z == 0) ? 1 : 0;
    for (int d = 0; d < 4; ++d) iz[d] = fine_axis_idx(zf0 + d - 1, NZ_F, per_fz);
    const int fz_ref = iz[1];
#else
    iz[0] = -1; iz[1] = 0; iz[2] = -1; iz[3] = -1;
    const int fz_ref = 0;
#endif

    const int vx0 = fine_cell_fluid(ct_f, ix[0], iy[1], fz_ref) & fine_cell_fluid(ct_f, ix[0], iy[2], fz_ref);
    const int vx1 = fine_cell_fluid(ct_f, ix[1], iy[1], fz_ref) & fine_cell_fluid(ct_f, ix[1], iy[2], fz_ref);
    const int vx2 = fine_cell_fluid(ct_f, ix[2], iy[1], fz_ref) & fine_cell_fluid(ct_f, ix[2], iy[2], fz_ref);
    const int vx3 = fine_cell_fluid(ct_f, ix[3], iy[1], fz_ref) & fine_cell_fluid(ct_f, ix[3], iy[2], fz_ref);

    const int vy0 = fine_cell_fluid(ct_f, ix[1], iy[0], fz_ref) & fine_cell_fluid(ct_f, ix[2], iy[0], fz_ref);
    const int vy1 = fine_cell_fluid(ct_f, ix[1], iy[1], fz_ref) & fine_cell_fluid(ct_f, ix[2], iy[1], fz_ref);
    const int vy2 = fine_cell_fluid(ct_f, ix[1], iy[2], fz_ref) & fine_cell_fluid(ct_f, ix[2], iy[2], fz_ref);
    const int vy3 = fine_cell_fluid(ct_f, ix[1], iy[3], fz_ref) & fine_cell_fluid(ct_f, ix[2], iy[3], fz_ref);

    float wx[4], wy[4], wz[4];
    restrict4_weights(vx0, vx1, vx2, vx3, wx);
    restrict4_weights(vy0, vy1, vy2, vy3, wy);
#if REF_DIM == 3
    const int vz0 = fine_cell_fluid(ct_f, ix[1], iy[1], iz[0]) & fine_cell_fluid(ct_f, ix[2], iy[2], iz[0]);
    const int vz1 = fine_cell_fluid(ct_f, ix[1], iy[1], iz[1]) & fine_cell_fluid(ct_f, ix[2], iy[2], iz[1]);
    const int vz2 = fine_cell_fluid(ct_f, ix[1], iy[1], iz[2]) & fine_cell_fluid(ct_f, ix[2], iy[2], iz[2]);
    const int vz3 = fine_cell_fluid(ct_f, ix[1], iy[1], iz[3]) & fine_cell_fluid(ct_f, ix[2], iy[2], iz[3]);
    restrict4_weights(vz0, vz1, vz2, vz3, wz);
    const int kz_lo = 0, kz_hi = 4;
#else
    wz[0] = 0.0f; wz[1] = 1.0f; wz[2] = 0.0f; wz[3] = 0.0f;
    const int kz_lo = 1, kz_hi = 2;
#endif

    float f_avg[REF_Q];
    for (int k = 0; k < REF_Q; ++k) f_avg[k] = 0.0f;
@G_F2C_DECL@
    float nut_avg = 0.0f;

    float wsum = 0.0f;
    for (int dz = kz_lo; dz < kz_hi; ++dz) {
        const float w_z = wz[dz];
        if (w_z == 0.0f || iz[dz] < 0) continue;
        for (int dy = 0; dy < 4; ++dy) {
            const float w_yz = w_z * wy[dy];
            if (w_yz == 0.0f || iy[dy] < 0) continue;
            for (int dx = 0; dx < 4; ++dx) {
                const float w = w_yz * wx[dx];
                if (w == 0.0f || ix[dx] < 0) continue;
                if (!fine_cell_fluid(ct_f, ix[dx], iy[dy], iz[dz])) continue;
                wsum += w;
                for (int k = 0; k < REF_Q; ++k) {
                    const ulong a = slot_addr((uint)ix[dx], (uint)iy[dy], (uint)iz[dz], NX_F, NY_F, NZ_F, N_F, k, parity_f);
                    f_avg[k] += w * pop_f_ld(pop_f, a);
                }
@G_F2C_ACC@
#if LES_MODE == 2
                const ulong nf_cell = (ulong)(uint)ix[dx] + (ulong)NX_F * ((ulong)(uint)iy[dy] + (ulong)NY_F * (ulong)(uint)iz[dz]);
                nut_avg += w * fmax(0.0f, nut_f[nf_cell]);
#endif
            }
        }
    }

    if (fabs(wsum) < 1.0e-4f) {
        for (int k = 0; k < REF_Q; ++k) f_avg[k] = 0.0f;
@G_F2C_FB_ZERO@
        nut_avg = 0.0f;
        uint n_fluid = 0u;
#if REF_DIM == 3
        const int zb_hi = 3;
#else
        const int zb_hi = 2;
#endif
        for (int dz = 1; dz < zb_hi; ++dz) {
            for (int dy = 1; dy < 3; ++dy) {
                for (int dx = 1; dx < 3; ++dx) {
                    if (!fine_cell_fluid(ct_f, ix[dx], iy[dy], iz[dz])) continue;
                    ++n_fluid;
                    for (int k = 0; k < REF_Q; ++k) {
                        const ulong a = slot_addr((uint)ix[dx], (uint)iy[dy], (uint)iz[dz], NX_F, NY_F, NZ_F, N_F, k, parity_f);
                        f_avg[k] += pop_f_ld(pop_f, a);
                    }
@G_F2C_FB_ACC@
#if LES_MODE == 2
                    const ulong nf_cell = (ulong)(uint)ix[dx] + (ulong)NX_F * ((ulong)(uint)iy[dy] + (ulong)NY_F * (ulong)(uint)iz[dz]);
                    nut_avg += fmax(0.0f, nut_f[nf_cell]);
#endif
                }
            }
        }
        if (n_fluid == 0u) return;
        wsum = (float)n_fluid;
    }

    const float inv_w = 1.0f / wsum;
    float sum_f = 0.0f, jx = 0.0f, jy = 0.0f, jz = 0.0f;
    for (int k = 0; k < REF_Q; ++k) {
        const float fk = f_avg[k] * inv_w;
        f_avg[k] = fk;
        sum_f += fk;
        jx += (float)CX[k] * fk;
        jy += (float)CY[k] * fk;
        jz += (float)CZ[k] * fk;
    }
    const float rho = 1.0f + sum_f;
    const float inv_rho = 1.0f / rho;
    const float ux = (jx + 0.5f * ff_x) * inv_rho;
    const float uy = (jy + 0.5f * ff_y) * inv_rho;
    const float uz = (jz + 0.5f * ff_z) * inv_rho;

    float feq_arr[REF_Q];
    float fneq_arr[REF_Q];
    for (int k = 0; k < REF_Q; ++k) {
        const float feq = feq_sh_k(k, rho, ux, uy, uz);
        const float sf = guo_source_k(k, ux, uy, uz, ff_x, ff_y, ff_z);
        feq_arr[k] = feq;
        fneq_arr[k] = (f_avg[k] - feq) + 0.5f * sf;
    }

    float tau_eff_c = tau_c;
    float tau_eff_f = tau_f;
#if LES_MODE == 1
    {
        const float pi_mag = pi_neq_norm(fneq_arr);
        tau_eff_f = 0.5f * (tau_f + sqrt(tau_f * tau_f + 25.4558449f * LES_CS2 * pi_mag * inv_rho));
        tau_eff_c = tau_c + 2.0f * (tau_eff_f - tau_f);
    }
#elif LES_MODE == 2
    {
        const float nut_clamped = fmax(0.0f, nut_avg * inv_w);
        tau_eff_f = tau_f + 3.0f * nut_clamped;
        tau_eff_c = tau_c + 6.0f * nut_clamped;
    }
#else
    (void)nut_f;
    (void)nut_avg;
#endif
    const float neq_scale = (2.0f * tau_eff_c) / tau_eff_f;
@CUM_F2C_TRACE@
#if REF_TRT
    const float odd_scale = (2.0f * (0.5f + trt_lambda / (tau_eff_c - 0.5f))) / (0.5f + trt_lambda / (tau_eff_f - 0.5f));
#else
    (void)trt_lambda;
#endif

    for (int k = 0; k < REF_Q; ++k) {
        const float sc = guo_source_k(k, ux, uy, uz, fc_x, fc_y, fc_z);
#if REF_TRT
        const float neq_even = 0.5f * (fneq_arr[k] + fneq_arr[OPP[k]]);
        const float neq_odd = 0.5f * (fneq_arr[k] - fneq_arr[OPP[k]]);
        const float f_out = feq_arr[k] + neq_scale * neq_even + odd_scale * neq_odd - 0.5f * sc;
#elif REF_MRT
        float neq_k = 0.0f;
        for (int l = 0; l < REF_Q; ++l) neq_k += NEQ_F2C[k * REF_Q + l] * fneq_arr[l];
        const float f_out = feq_arr[k] + neq_k - 0.5f * sc;
#else
        const float f_out = feq_arr[k] + neq_scale * fneq_arr[k]@CUM_TERM@ - 0.5f * sc;
#endif
        const ulong a = slot_addr(cx, cy, cz, NX_C, NY_C, NZ_C, N_C, k, parity_c);
        pop_c_st(pop_c, a, f_out);
    }
@G_F2C_STORE@
}
)";

    const bool sc = lat_g != nullptr;
    std::string src = raw.str();

    const auto trace = [&](const std::string& ratio) {
        if (!sp.cumulant) return std::string();
        std::string t = "    float neq_tr = 0.0f;\n"
                        "    for (int k = 0; k < REF_Q; ++k) neq_tr += (float)(CX[k] * CX[k] + CY[k] * CY[k] + CZ[k] * CZ[k]) * fneq_arr[k];\n";
        if (sp.trace_shear_ratio) return t + "    (void)tau2_c;\n    (void)tau2_f;\n    const float cum_iso = 0.0f * neq_tr;\n";
        return t + "    const float cum_iso = 1.5f * (" + ratio + " - neq_scale) * neq_tr;\n";
    };
    splice_line(src, "@CUM_C2F_TRACE@", trace("tau2_f / (2.0f * tau2_c)"));
    splice_line(src, "@CUM_F2C_TRACE@", trace("(2.0f * tau2_c) / tau2_f"));
    splice_inline(src, "@CUM_TERM@", sp.cumulant ? " + cum_iso * W[k] * (float)(CX[k] * CX[k] + CY[k] * CY[k] + CZ[k] * CZ[k] - 1)" : "");
    splice_inline(src, "@LES_ARGS@", sp.les_mode == LesMode::smagorinsky ? ",\n    const float les_cs2" : "");
    splice_inline(src, "@CUM_ARGS@", sp.cumulant ? ",\n    const float tau2_c, const float tau2_f" : "");

    splice_inline(src, "@MW_SNAP_ARGS@", sp.moving_wall ? ",\n    const GLOBAL u_c_t* restrict u_c" : "");
    std::string mw_apply;
    if (sp.moving_wall) {
        mw_apply = "        if ((cword & MW_ADJ_MASK_C) == MW_ADJ_SET_C) {\n"
                   "            for (int k = 1; k < REF_Q; ++k) {\n"
                   "                const ulong ny = (ulong)wrap_u((int)cx - CX[k], NX_C) + (ulong)NX_C * ((ulong)wrap_u((int)cy - CY[k], NY_C) + (ulong)NY_C * (ulong)wrap_u((int)cz - CZ[k], NZ_C));\n"
                   "                if (((uint)ct_c_ld(ct_c, ny) & KIND_MASK_C) != KIND_MOVING_WALL_C) continue;\n"
                   "                const float uwx = u_c_ld(u_c, ny);\n"
                   "                const float uwy = u_c_ld(u_c, N_C + ny);\n";
        mw_apply += lat.dim == 3 ? "                const float uwz = u_c_ld(u_c, 2ul * N_C + ny);\n" : "                const float uwz = 0.0f;\n";
        mw_apply += "                const float cu = (float)CX[OPP[k]] * uwx + (float)CY[OPP[k]] * uwy + (float)CZ[OPP[k]] * uwz;\n"
                    "                const ulong s = (ulong)k * N_SNAP + (ulong)gid;\n"
                    "                snap_pop[s] = snap_pop[s] - 6.0f * W[k] * cu;\n"
                    "            }\n"
                    "        }\n";
    }
    splice_line(src, "@MW_SNAP_APPLY@", mw_apply);

    /* The outermost ghost cells have no neighbour on one side, so no pass of their grid can take a velocity gradient there. The hybrid collision (HRR) uses the strain of the populations alone in them (mark in reg_s);
       their eddy viscosity (WALE) is one half of that of the parent grid: the same velocity gradient on cells half as wide, in units of the patch. */
    const bool nut = sp.les_mode == LesMode::wale;
    std::string outermost;
    const char *cell[3] = {"xf", "yf", "zf"}, *extent[3] = {"NX_F", "NY_F", "NZ_F"};
    for (std::size_t a = 0; a < static_cast<std::size_t>(D); ++a) {
        if (sp.pad_lo[a] > 0) outermost += std::string(outermost.empty() ? "" : " || ") + cell[a] + " == 0u";
        if (sp.pad_hi[a] > 0) outermost += std::string(outermost.empty() ? "" : " || ") + cell[a] + " == " + extent[a] + " - 1u";
    }
    splice_inline(src, "@EDGE_ARGS@", std::string(nut ? ",\n    GLOBAL float* restrict nut_f" : "") + (sp.strain ? ",\n    GLOBAL float* restrict reg_f" : ""));
    splice_line(src, "@EDGE_BEGIN@", !nut && !sp.strain ? "" : "    const bool outermost = " + (outermost.empty() ? std::string("false") : outermost) + ";\n" + (nut ? "    if (outermost) nut_f[nf] = 0.0f;\n" : "") + (sp.strain ? "    if (outermost) reg_f[nf] = 1.0e30f;\n" : ""));
    splice_line(src, "@EDGE_NUT@", nut ? "    if (outermost) nut_f[nf] = 0.5f * fmax(0.0f, nut_interp);\n" : "");
    if (sp.strain)
        src += R"(
KERNEL void refine_mark_edge(
    const GLOBAL uint4* restrict edge_cells,
    const uint edge_count,
    const GLOBAL ct_c_t* restrict ct_c,
    GLOBAL float* restrict reg_c)
{
    const uint gid = (uint)get_global_id(0);
    if (gid >= edge_count) return;
    const uint4 e = edge_cells[gid];
    const ulong nc = (ulong)e.x + (ulong)NX_C * ((ulong)e.y + (ulong)NY_C * (ulong)e.z);
    if (((uint)ct_c_ld(ct_c, nc) & KIND_MASK_C) == KIND_FLUID_C) reg_c[nc] = 1.0e30f;
}
)";
    const auto at = [&](const char* marker, const char* text) { splice_line(src, marker, sc ? text : ""); };
    splice_inline(src, "@G_SNAP_ARGS@", sc ? ",\n    GLOBAL float* restrict snap_g,\n    const GLOBAL g_c_t* restrict g_c,\n    const uint parity_g_c" : "");
    splice_inline(src, "@G_C2F_ARGS@", sc ? ",\n    const GLOBAL float* restrict gsnap0,\n    const GLOBAL float* restrict gsnap1,\n    GLOBAL g_f_t* restrict g_f,\n    const uint parity_g_f,\n    const float tauT_c,\n    const float tauT_f" : "");
    splice_inline(src, "@G_F2C_ARGS@", sc ? ",\n    GLOBAL g_c_t* restrict g_c,\n    const uint parity_g_c,\n    const GLOBAL g_f_t* restrict g_f,\n    const uint parity_g_f,\n    const float tauT_c,\n    const float tauT_f" : "");
    at("@G_ADDR@", R"(static inline ulong slot_addr_g(const uint x, const uint y, const uint z,
                                const uint nx, const uint ny, const uint nz, const ulong np,
                                const int k, const uint parity) {
    const int slot = (parity == 0u) ? G_SLOT_P0[k] : G_SLOT_P1[k];
    const int dir  = (parity == 0u) ? G_DIR_P0[k]  : G_DIR_P1[k];
    uint mx = x, my = y, mz = z;
    if (dir != 0) {
        mx = wrap_u((int)x + G_CX[dir], nx);
        my = wrap_u((int)y + G_CY[dir], ny);
        mz = wrap_u((int)z + G_CZ[dir], nz);
    }
    const ulong m = (ulong)mx + (ulong)nx * ((ulong)my + (ulong)ny * (ulong)mz);
    return (ulong)slot * np + m;
}

static inline float geq_sh_k(const int k, const float T, const float ux, const float uy, const float uz) {
    const float cu = (float)G_CX[k] * ux + (float)G_CY[k] * uy + (float)G_CZ[k] * uz;
    return G_W[k] * (T - T_REF) + G_W[k] * T * cu * G_INV_CS2;
}

)");
    at("@G_SNAP_LOAD@", R"(        for (int k = 0; k < G_Q; ++k) {
            const ulong a = slot_addr_g(cx, cy, cz, NX_C, NY_C, NZ_C, N_C, k, parity_g_c);
            snap_g[(ulong)k * N_SNAP + (ulong)gid] = g_c_ld(g_c, a);
        }
)");
    at("@G_SNAP_ZERO@", R"(        for (int k = 0; k < G_Q; ++k) {
            snap_g[(ulong)k * N_SNAP + (ulong)gid] = 0.0f;
        }
)");
    at("@G_C2F_DECL@", R"(    float g_interp[G_Q];
    for (int k = 0; k < G_Q; ++k) g_interp[k] = 0.0f;
)");
    at("@G_C2F_ACC0@", R"(                    for (int k = 0; k < G_Q; ++k) g_interp[k] += w * gsnap0[(ulong)k * N_SNAP + (ulong)sid];
)");
    at("@G_C2F_ACC1@", R"(                    for (int k = 0; k < G_Q; ++k) {
                        const ulong off = (ulong)k * N_SNAP + (ulong)sid;
                        g_interp[k] += w * (w0_t * gsnap0[off] + w1_t * gsnap1[off]);
                    }
)");
    at("@G_C2F_CENTRE@", R"(            for (int k = 0; k < G_Q; ++k) {
                const ulong off = (ulong)k * N_SNAP + (ulong)id_c;
                g_interp[k] = (w1_t == 0.0f) ? gsnap0[off] : (w0_t * gsnap0[off] + w1_t * gsnap1[off]);
            }
)");
    at("@G_C2F_NORM@", R"(        for (int k = 0; k < G_Q; ++k) g_interp[k] *= inv;
)");
    const std::string neq_c2f = sp.g_neq_unscaled ? "1.0f" : "tauT_f / (2.0f * tauT_c)";
    const std::string neq_f2c = sp.g_neq_unscaled ? "1.0f" : "(2.0f * tauT_c) / tauT_f";
    at("@G_C2F_STORE@", ("    {\n"
                         "        float sum_g = g_interp[0];\n"
                         "        for (int k = 1; k < G_Q; ++k) sum_g += g_interp[k];\n"
                         "        const float Tl = sum_g + T_REF;\n"
                         "        const float s_g = " + neq_c2f + ";\n"
                         "        for (int k = 0; k < G_Q; ++k) {\n"
                         "            const float geq = geq_sh_k(k, Tl, ux, uy, uz);\n"
                         "            const float g_out = geq + s_g * (g_interp[k] - geq);\n"
                         "            g_f_st(g_f, slot_addr_g(xf, yf, zf, NX_F, NY_F, NZ_F, N_F, k, parity_g_f), g_out);\n"
                         "        }\n"
                         "    }\n").c_str());
    at("@G_F2C_DECL@", R"(    float g_avg[G_Q];
    for (int k = 0; k < G_Q; ++k) g_avg[k] = 0.0f;
)");
    at("@G_F2C_ACC@", R"(                for (int k = 0; k < G_Q; ++k) {
                    const ulong a = slot_addr_g((uint)ix[dx], (uint)iy[dy], (uint)iz[dz], NX_F, NY_F, NZ_F, N_F, k, parity_g_f);
                    g_avg[k] += w * g_f_ld(g_f, a);
                }
)");
    at("@G_F2C_FB_ZERO@", R"(        for (int k = 0; k < G_Q; ++k) g_avg[k] = 0.0f;
)");
    at("@G_F2C_FB_ACC@", R"(                    for (int k = 0; k < G_Q; ++k) {
                        const ulong a = slot_addr_g((uint)ix[dx], (uint)iy[dy], (uint)iz[dz], NX_F, NY_F, NZ_F, N_F, k, parity_g_f);
                        g_avg[k] += g_f_ld(g_f, a);
                    }
)");
    at("@G_F2C_STORE@", ("    {\n"
                         "        float sum_g = g_avg[0] * inv_w;\n"
                         "        for (int k = 1; k < G_Q; ++k) sum_g += g_avg[k] * inv_w;\n"
                         "        const float Tl = sum_g + T_REF;\n"
                         "        const float s_g = " + neq_f2c + ";\n"
                         "        for (int k = 0; k < G_Q; ++k) {\n"
                         "            const float gk = g_avg[k] * inv_w;\n"
                         "            const float geq = geq_sh_k(k, Tl, ux, uy, uz);\n"
                         "            const float g_out = geq + s_g * (gk - geq);\n"
                         "            g_c_st(g_c, slot_addr_g(cx, cy, cz, NX_C, NY_C, NZ_C, N_C, k, parity_g_c), g_out);\n"
                         "        }\n"
                         "    }\n").c_str());
    o << src;
    return o.str();
}

namespace {

void set_relaxation_args(backend::Kernel& k, const CouplerSpec& spec) {
    k.set("tau_c", static_cast<float>(spec.tau_c));
    k.set("tau_f", static_cast<float>(spec.tau_f));
    k.set("trt_lambda", static_cast<float>(spec.trt_lambda));
    k.set("fc_x", static_cast<float>(spec.force_c[0]));
    k.set("fc_y", static_cast<float>(spec.force_c[1]));
    k.set("fc_z", static_cast<float>(spec.force_c[2]));
    k.set("ff_x", static_cast<float>(spec.force_f[0]));
    k.set("ff_y", static_cast<float>(spec.force_f[1]));
    k.set("ff_z", static_cast<float>(spec.force_f[2]));
    if (spec.les_mode == LesMode::smagorinsky) k.set("les_cs2", static_cast<float>(spec.les_cs * spec.les_cs));
    if (spec.cumulant) {
        k.set("tau2_c", static_cast<float>(spec.tau2_c));
        k.set("tau2_f", static_cast<float>(spec.tau2_f));
    }
}

backend::Event launch_list(backend::Queue& q, backend::Kernel& k, std::size_t count, backend::Deps deps) {
    constexpr std::uint32_t wg = 64;
    backend::Launch l;
    l.dims = 1;
    l.local = {wg, 1, 1};
    l.global = {round_up(count, wg), 1, 1};
    return q.launch(k, l, deps);
}

}

std::vector<std::uint32_t> edge_cells(const CouplerSpec& sp) {
    struct At {
        std::uint32_t cell;
        bool inside;  // two rows or more inside the box
    };
    std::array<std::vector<At>, 3> at;
    for (std::size_t a = 0; a < 3; ++a) {
        const int n = static_cast<int>(sp.shape_c[a]), lo = static_cast<int>(sp.lo[a]), hi = static_cast<int>(sp.hi[a]);
        const int below = sp.pad_lo[a] > 0 ? 2 : 0, above = sp.pad_hi[a] > 0 ? 2 : 0;
        std::vector<int> place(static_cast<std::size_t>(n), -1);  // a box that nearly fills a periodic axis reaches a cell from both ends
        for (int v = lo - below; v < hi + above; ++v) {
            if (!sp.periodic_c[a] && (v < 0 || v >= n)) continue;
            const std::uint32_t cell = wrap_host(v, sp.shape_c[a]);
            const bool inside = v >= lo + below && v < hi - above;
            if (place[cell] < 0) {
                place[cell] = static_cast<int>(at[a].size());
                at[a].push_back({cell, inside});
            } else {
                At& before = at[a][static_cast<std::size_t>(place[cell])];
                before.inside = before.inside && inside;
            }
        }
    }
    std::vector<std::uint32_t> out;
    for (const At& z : at[2])
        for (const At& y : at[1])
            for (const At& x : at[0])
                if (!(x.inside && y.inside && z.inside)) out.insert(out.end(), {x.cell, y.cell, z.cell, 0u});
    return out;
}

RefinementCoupler::RefinementCoupler(backend::Device& dev, CouplerSpec spec) : spec_(std::move(spec)) {
    if (spec_.lat == nullptr) throw Error(ErrorKind::InvalidArgument, "RefinementCoupler: null lattice");
    const int dim = spec_.lat->dim;
    const int stencil_n = (dim == 3) ? 27 : 9;

    const std::uint32_t fx = spec_.shape_f[0], fy = spec_.shape_f[1], fz = spec_.shape_f[2];
    const std::uint32_t ix_lo = spec_.pad_lo[0], ix_hi = fx - spec_.pad_hi[0];
    const std::uint32_t iy_lo = spec_.pad_lo[1], iy_hi = fy - spec_.pad_hi[1];
    const std::uint32_t iz_lo = spec_.pad_lo[2], iz_hi = fz - spec_.pad_hi[2];
    const std::uint64_t nxc = spec_.shape_c[0], nyc = spec_.shape_c[1];

    const auto pack_coarse = [&](std::uint32_t cx, std::uint32_t cy, std::uint32_t cz) -> std::uint64_t {
        return static_cast<std::uint64_t>(cx) + nxc * (static_cast<std::uint64_t>(cy) + nyc * static_cast<std::uint64_t>(cz));
    };

    const auto map_coarse_axis = [&](int v, int axis, std::uint32_t& out_u) -> bool {
        const auto s = static_cast<std::size_t>(axis);
        const std::uint32_t N = spec_.shape_c[s];
        if (spec_.periodic_c[s]) {
            out_u = wrap_host(v, N);
            return true;
        }
        if (v < 0 || v >= static_cast<int>(N)) return false;
        out_u = static_cast<std::uint32_t>(v);
        return true;
    };

    std::vector<std::uint32_t> ghosts;
    std::vector<std::array<int, 3>> unique_parents;
    std::unordered_map<std::uint64_t, std::uint32_t> parent_map;

    for (std::uint32_t z = 0; z < fz; ++z) {
        const bool gz = (z < iz_lo || z >= iz_hi);
        for (std::uint32_t y = 0; y < fy; ++y) {
            const bool gy = gz || (y < iy_lo || y >= iy_hi);
            for (std::uint32_t x = 0; x < fx; ++x) {
                if (!(gy || x < ix_lo || x >= ix_hi)) continue;
                const int rx = static_cast<int>(x) - static_cast<int>(spec_.pad_lo[0]);
                const int ry = static_cast<int>(y) - static_cast<int>(spec_.pad_lo[1]);
                const int dcx = (rx >= 0) ? (rx / 2) : ((rx - 1) / 2);
                const int dcy = (ry >= 0) ? (ry / 2) : ((ry - 1) / 2);
                const int ic = static_cast<int>(spec_.lo[0]) + dcx;
                const int jc = static_cast<int>(spec_.lo[1]) + dcy;
                int kc = 0;
                if (dim == 3) {
                    const int rz = static_cast<int>(z) - static_cast<int>(spec_.pad_lo[2]);
                    const int dcz = (rz >= 0) ? (rz / 2) : ((rz - 1) / 2);
                    kc = static_cast<int>(spec_.lo[2]) + dcz;
                }

                const std::uint64_t kx = static_cast<std::uint64_t>(ic + 4);
                const std::uint64_t ky = static_cast<std::uint64_t>(jc + 4);
                const std::uint64_t kz = static_cast<std::uint64_t>(kc + 4);
                const std::uint64_t pkey = kx + (nxc + 8) * (ky + (nyc + 8) * kz);
                auto [it, inserted] = parent_map.emplace(pkey, static_cast<std::uint32_t>(unique_parents.size()));
                if (inserted) unique_parents.push_back({ic, jc, kc});

                ghosts.push_back(x);
                ghosts.push_back(y);
                ghosts.push_back(z);
                ghosts.push_back(it->second);
            }
        }
    }
    ghost_count_ = ghosts.size() / 4;
    parent_count_ = unique_parents.size();

    std::vector<std::uint32_t> snap_cells;
    std::unordered_map<std::uint64_t, std::int32_t> snap_map;
    std::vector<std::int32_t> parent_stencil(parent_count_ * static_cast<std::size_t>(stencil_n), -1);

    const int dz_lo = (dim == 3) ? -1 : 0;
    const int dz_hi = (dim == 3) ? 1 : 0;
    for (std::size_t p = 0; p < parent_count_; ++p) {
        const auto [ic, jc, kc] = unique_parents[p];
        for (int dz = dz_lo; dz <= dz_hi; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const int sidx = (dim == 3) ? (((dz + 1) * 3 + (dy + 1)) * 3 + (dx + 1))
                                                : ((dy + 1) * 3 + (dx + 1));
                    std::uint32_t cx = 0, cy = 0, cz = 0;
                    if (!map_coarse_axis(ic + dx, 0, cx)) continue;
                    if (!map_coarse_axis(jc + dy, 1, cy)) continue;
                    if (dim == 3) {
                        if (!map_coarse_axis(kc + dz, 2, cz)) continue;
                    }
                    const std::uint64_t key = pack_coarse(cx, cy, cz);
                    auto [it, inserted] = snap_map.emplace(key, static_cast<std::int32_t>(snap_cells.size() / 4));
                    if (inserted) {
                        snap_cells.push_back(cx);
                        snap_cells.push_back(cy);
                        snap_cells.push_back(cz);
                        snap_cells.push_back(0u);
                    }
                    parent_stencil[p * static_cast<std::size_t>(stencil_n) + static_cast<std::size_t>(sidx)] = it->second;
                }
            }
        }
    }

    snap_count_ = snap_cells.size() / 4;
    covered_count_ = static_cast<std::size_t>(spec_.hi[0] - spec_.lo[0]) *
                     (spec_.hi[1] - spec_.lo[1]) *
                     (spec_.hi[2] - spec_.lo[2]);

    const std::uint64_t snap_bytes = std::max<std::uint64_t>(4, static_cast<std::uint64_t>(spec_.lat->q) * snap_count_ * sizeof(float));
    const std::uint64_t valid_bytes = std::max<std::uint64_t>(1, snap_count_);
    const std::uint64_t nut_bytes = (spec_.les_mode == LesMode::wale)
        ? std::max<std::uint64_t>(4, static_cast<std::uint64_t>(snap_count_) * sizeof(float))
        : 4u;
    const std::uint64_t snap_cells_bytes = std::max<std::uint64_t>(16, snap_cells.size() * sizeof(std::uint32_t));
    const std::uint64_t stencil_bytes = std::max<std::uint64_t>(4, parent_stencil.size() * sizeof(std::int32_t));
    const std::uint64_t ghost_bytes = std::max<std::uint64_t>(16, ghosts.size() * sizeof(std::uint32_t));

    const std::uint64_t snap_g_bytes = (spec_.lat_g != nullptr)
        ? std::max<std::uint64_t>(4, static_cast<std::uint64_t>(spec_.lat_g->q) * snap_count_ * sizeof(float))
        : 0u;
    const std::vector<std::uint32_t> edge = spec_.strain ? edge_cells(spec_) : std::vector<std::uint32_t>{};
    edge_count_ = edge.size() / 4;
    const std::uint64_t edge_bytes = edge.size() * sizeof(std::uint32_t);
    device_bytes_ = 2u * (snap_bytes + valid_bytes + nut_bytes + snap_g_bytes) + snap_cells_bytes + stencil_bytes + ghost_bytes + edge_bytes;

    const backend::DeviceInfo& info = dev.info();
    if (info.max_alloc != 0) {
        const std::pair<const char*, std::uint64_t> parts[] = {
            {"snap_pop", snap_bytes},
            {"snap_g", snap_g_bytes},
            {"snap_cells", snap_cells_bytes},
            {"parent_stencil", stencil_bytes},
            {"ghost_cells", ghost_bytes},
            {"edge_cells", edge_bytes},
        };
        for (const auto& [name, bytes] : parts) {
            if (bytes > info.max_alloc) {
                throw Error(ErrorKind::Configuration, "[MEM-18] refinement coupler buffer '" + std::string(name) +
                                                          "' needs " + std::to_string(bytes) + " bytes, above device limit " +
                                                          std::to_string(info.max_alloc));
            }
        }
    }

    for (int s = 0; s < 2; ++s) {
        snap_buf_[s] = dev.allocate(backend::BufferDesc{snap_bytes, false, false});
        snap_valid_[s] = dev.allocate(backend::BufferDesc{valid_bytes, false, false});
        snap_nut_[s] = dev.allocate(backend::BufferDesc{nut_bytes, false, false});
        if (spec_.lat_g != nullptr) snap_g_[s] = dev.allocate(backend::BufferDesc{snap_g_bytes, false, false});
    }
    snap_cells_buf_ = dev.allocate(backend::BufferDesc{snap_cells_bytes, false, true});
    parent_stencil_buf_ = dev.allocate(backend::BufferDesc{stencil_bytes, false, true});
    ghost_buf_ = dev.allocate(backend::BufferDesc{ghost_bytes, false, true});
    if (edge_count_ > 0) edge_buf_ = dev.allocate(backend::BufferDesc{edge_bytes, false, true});

    if (!snap_cells.empty() || !parent_stencil.empty() || !ghosts.empty() || !edge.empty()) {
        std::unique_ptr<backend::Queue> q = dev.queue();
        if (!snap_cells.empty()) (void)q->write(*snap_cells_buf_, 0, snap_cells.size() * sizeof(std::uint32_t), snap_cells.data());
        if (!parent_stencil.empty()) (void)q->write(*parent_stencil_buf_, 0, parent_stencil.size() * sizeof(std::int32_t), parent_stencil.data());
        if (!ghosts.empty()) (void)q->write(*ghost_buf_, 0, ghosts.size() * sizeof(std::uint32_t), ghosts.data());
        if (!edge.empty()) (void)q->write(*edge_buf_, 0, edge.size() * sizeof(std::uint32_t), edge.data());
        q->finish();
    }

    const std::string src = generate_coupler_source(spec_, snap_count_);
    using A = ArgType;
    std::vector<backend::KernelSignature> sigs = {
        {"refine_snap_coarse",
         {{"snap_cells", A::buffer_const},
          {"snap_count", A::u32},
          {"pop_c", A::buffer_const},
          {"ct_c", A::buffer_const},
          {"nut_c", A::buffer_const},
          {"snap_pop", A::buffer},
          {"snap_valid", A::buffer},
          {"snap_nut", A::buffer},
          {"parity_c", A::u32}}},
        {"refine_c2f",
         {{"ghost_cells", A::buffer_const},
          {"parent_stencil", A::buffer_const},
          {"ghost_count", A::u32},
          {"snap0", A::buffer_const},
          {"valid0", A::buffer_const},
          {"nut0", A::buffer_const},
          {"snap1", A::buffer_const},
          {"valid1", A::buffer_const},
          {"nut1", A::buffer_const},
          {"pop_f", A::buffer},
          {"ct_f", A::buffer_const},
          {"parity_f", A::u32},
          {"alpha_t", A::f32},
          {"tau_c", A::f32},
          {"tau_f", A::f32},
          {"trt_lambda", A::f32},
          {"fc_x", A::f32},
          {"fc_y", A::f32},
          {"fc_z", A::f32},
          {"ff_x", A::f32},
          {"ff_y", A::f32},
          {"ff_z", A::f32}}},
        {"refine_f2c",
         {{"pop_c", A::buffer},
          {"ct_c", A::buffer_const},
          {"parity_c", A::u32},
          {"pop_f", A::buffer_const},
          {"ct_f", A::buffer_const},
          {"nut_f", A::buffer_const},
          {"parity_f", A::u32},
          {"tau_c", A::f32},
          {"tau_f", A::f32},
          {"trt_lambda", A::f32},
          {"fc_x", A::f32},
          {"fc_y", A::f32},
          {"fc_z", A::f32},
          {"ff_x", A::f32},
          {"ff_y", A::f32},
          {"ff_z", A::f32}}},
    };
    if (spec_.les_mode == LesMode::smagorinsky) {
        for (const std::size_t s : {std::size_t{1}, std::size_t{2}}) sigs[s].args.push_back({"les_cs2", A::f32});
    }
    if (spec_.cumulant) {
        for (const std::size_t s : {std::size_t{1}, std::size_t{2}}) sigs[s].args.insert(sigs[s].args.end(), {{"tau2_c", A::f32}, {"tau2_f", A::f32}});
    }
    if (spec_.lat_g != nullptr) {
        sigs[0].args.insert(sigs[0].args.end(), {{"snap_g", A::buffer}, {"g_c", A::buffer_const}, {"parity_g_c", A::u32}});
        sigs[1].args.insert(sigs[1].args.end(), {{"gsnap0", A::buffer_const}, {"gsnap1", A::buffer_const}, {"g_f", A::buffer}, {"parity_g_f", A::u32}, {"tauT_c", A::f32}, {"tauT_f", A::f32}});
        sigs[2].args.insert(sigs[2].args.end(), {{"g_c", A::buffer}, {"parity_g_c", A::u32}, {"g_f", A::buffer_const}, {"parity_g_f", A::u32}, {"tauT_c", A::f32}, {"tauT_f", A::f32}});
    }
    if (spec_.moving_wall) sigs[0].args.push_back({"u_c", A::buffer_const});
    if (spec_.les_mode == LesMode::wale) sigs[1].args.push_back({"nut_f", A::buffer});
    if (spec_.strain) {
        sigs[1].args.push_back({"reg_f", A::buffer});
        sigs.push_back({"refine_mark_edge", {{"edge_cells", A::buffer_const}, {"edge_count", A::u32}, {"ct_c", A::buffer_const}, {"reg_c", A::buffer}}});
    }
    backend::BuildOptions bo;
    bo.deterministic = true;
    bo.f16s_variant = std::string(model::variant_name(spec_.f16s_variant));
    prog_ = dev.build(src, sigs, bo);
}

RefinementCoupler::~RefinementCoupler() = default;

void RefinementCoupler::set_forces(std::array<double, 3> force_c, std::array<double, 3> force_f) {
    spec_.force_c = force_c;
    spec_.force_f = force_f;
}

void RefinementCoupler::set_taus_bulk(double tau2_c, double tau2_f) {
    spec_.tau2_c = tau2_c;
    spec_.tau2_f = tau2_f;
}

void RefinementCoupler::set_taus(double tau_c, double tau_f) {
    spec_.tau_c = tau_c;
    spec_.tau_f = tau_f;
}

void RefinementCoupler::set_taus_T(double tauT_c, double tauT_f) {
    spec_.tauT_c = tauT_c;
    spec_.tauT_f = tauT_f;
}

void RefinementCoupler::set_trt_lambda(double lambda) {
    spec_.trt_lambda = lambda;
}

void RefinementCoupler::set_les_cs(double les_cs) {
    spec_.les_cs = les_cs;
}

backend::Event RefinementCoupler::snap_coarse(
    backend::Queue& coarse_q,
    int slot,
    backend::Buffer& pop_c,
    backend::Buffer& ct_c,
    std::uint32_t parity_c,
    backend::Deps deps,
    backend::Buffer* nut_c,
    backend::Buffer* g_c,
    std::uint32_t parity_g_c,
    backend::Buffer* u_c) {
    if (snap_count_ == 0) return coarse_q.copy(*snap_cells_buf_, 0, *snap_buf_[slot & 1], 0, 4, deps);
    if ((spec_.lat_g != nullptr) != (g_c != nullptr)) throw Error(ErrorKind::Internal, "refinement coupler: the scalar set is given to the snapshot if and only if the coupler has one");
    if (spec_.moving_wall != (u_c != nullptr)) throw Error(ErrorKind::Internal, "refinement coupler: the field u is given to the snapshot if and only if the parent level has moving walls");
    backend::Kernel& k = prog_->kernel("refine_snap_coarse");
    k.set("snap_cells", *snap_cells_buf_);
    k.set("snap_count", static_cast<std::uint32_t>(snap_count_));
    k.set("pop_c", pop_c);
    k.set("ct_c", ct_c);
    k.set("nut_c", nut_c != nullptr ? *nut_c : *snap_nut_[0]);
    k.set("snap_pop", *snap_buf_[slot & 1]);
    k.set("snap_valid", *snap_valid_[slot & 1]);
    k.set("snap_nut", *snap_nut_[slot & 1]);
    k.set("parity_c", parity_c);
    if (g_c != nullptr) {
        k.set("snap_g", *snap_g_[slot & 1]);
        k.set("g_c", *g_c);
        k.set("parity_g_c", parity_g_c);
    }
    if (u_c != nullptr) k.set("u_c", *u_c);
    return launch_list(coarse_q, k, snap_count_, deps);
}

backend::Event RefinementCoupler::coarse_to_fine(
    backend::Queue& fine_q,
    float alpha,
    backend::Buffer& pop_f,
    backend::Buffer& ct_f,
    std::uint32_t parity_f,
    backend::Deps deps,
    backend::Buffer* g_f,
    std::uint32_t parity_g_f,
    backend::Buffer* nut_f,
    backend::Buffer* reg_f) {
    if (ghost_count_ == 0) return {};
    if ((spec_.lat_g != nullptr) != (g_f != nullptr)) throw Error(ErrorKind::Internal, "refinement coupler: the scalar set is given to the prolongation if and only if the coupler has one");
    if ((spec_.les_mode == LesMode::wale) != (nut_f != nullptr) || spec_.strain != (reg_f != nullptr)) throw Error(ErrorKind::Internal, "refinement coupler: the eddy viscosity and the strain of the patch are given to the prolongation if and only if the coupler has them");
    backend::Kernel& k = prog_->kernel("refine_c2f");
    k.set("ghost_cells", *ghost_buf_);
    k.set("parent_stencil", *parent_stencil_buf_);
    k.set("ghost_count", static_cast<std::uint32_t>(ghost_count_));
    k.set("snap0", *snap_buf_[0]);
    k.set("valid0", *snap_valid_[0]);
    k.set("nut0", *snap_nut_[0]);
    k.set("snap1", *snap_buf_[1]);
    k.set("valid1", *snap_valid_[1]);
    k.set("nut1", *snap_nut_[1]);
    k.set("pop_f", pop_f);
    k.set("ct_f", ct_f);
    k.set("parity_f", parity_f);
    k.set("alpha_t", alpha);
    set_relaxation_args(k, spec_);
    if (g_f != nullptr) {
        k.set("gsnap0", *snap_g_[0]);
        k.set("gsnap1", *snap_g_[1]);
        k.set("g_f", *g_f);
        k.set("parity_g_f", parity_g_f);
        k.set("tauT_c", static_cast<float>(spec_.tauT_c));
        k.set("tauT_f", static_cast<float>(spec_.tauT_f));
    }
    if (nut_f != nullptr) k.set("nut_f", *nut_f);
    if (reg_f != nullptr) k.set("reg_f", *reg_f);
    return launch_list(fine_q, k, ghost_count_, deps);
}

backend::Event RefinementCoupler::mark_edge(backend::Queue& coarse_q, backend::Buffer& ct_c, backend::Buffer& reg_c, backend::Deps deps) {
    if (edge_count_ == 0) return {};
    backend::Kernel& k = prog_->kernel("refine_mark_edge");
    k.set("edge_cells", *edge_buf_);
    k.set("edge_count", static_cast<std::uint32_t>(edge_count_));
    k.set("ct_c", ct_c);
    k.set("reg_c", reg_c);
    return launch_list(coarse_q, k, edge_count_, deps);
}

backend::Event RefinementCoupler::fine_to_coarse(
    backend::Queue& fine_q,
    backend::Buffer& pop_c,
    backend::Buffer& ct_c,
    std::uint32_t parity_c,
    backend::Buffer& pop_f,
    backend::Buffer& ct_f,
    std::uint32_t parity_f,
    backend::Deps deps,
    backend::Buffer* nut_f,
    backend::Buffer* g_c,
    std::uint32_t parity_g_c,
    backend::Buffer* g_f,
    std::uint32_t parity_g_f) {
    if (covered_count_ == 0) return {};
    if ((spec_.lat_g != nullptr) != (g_c != nullptr && g_f != nullptr)) throw Error(ErrorKind::Internal, "refinement coupler: the scalar set is given to the restriction if and only if the coupler has one");
    backend::Kernel& k = prog_->kernel("refine_f2c");
    k.set("pop_c", pop_c);
    k.set("ct_c", ct_c);
    k.set("parity_c", parity_c);
    k.set("pop_f", pop_f);
    k.set("ct_f", ct_f);
    k.set("nut_f", nut_f != nullptr ? *nut_f : *snap_nut_[0]);
    k.set("parity_f", parity_f);
    set_relaxation_args(k, spec_);
    if (g_c != nullptr) {
        k.set("g_c", *g_c);
        k.set("parity_g_c", parity_g_c);
        k.set("g_f", *g_f);
        k.set("parity_g_f", parity_g_f);
        k.set("tauT_c", static_cast<float>(spec_.tauT_c));
        k.set("tauT_f", static_cast<float>(spec_.tauT_f));
    }
    return launch_list(fine_q, k, covered_count_, deps);
}

}
