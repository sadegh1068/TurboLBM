#include "sim/core/gpu_stats.hpp"

#include <algorithm>
#include <cmath>
#include <string>

#include "base/error.hpp"
#include "base/util.hpp"

namespace turbolbm::sim {

namespace {

constexpr std::uint32_t kWg = 64;

[[noreturn]] void bad_arg(const std::string& msg) {
    throw Error(ErrorKind::InvalidArgument, msg);
}

const char* kGpuStatsSource = R"CL(
#pragma OPENCL FP_CONTRACT OFF

static inline void neumaier_add(float* s, float* c, const float x) {
    const float t = (*s) + x;
    if (fabs(*s) >= fabs(x)) {
        *c += ((*s) - t) + x;
    } else {
        *c += (x - t) + (*s);
    }
    *s = t;
}

__kernel void zero_f32(__global float* dst, const ulong count) {
    const ulong gid = (ulong)get_global_id(0);
    if (gid < count) dst[gid] = 0.0f;
}

__kernel void extract_slice_f32(
    __global const float* src,
    __global const uint* z_list,
    __global float* dst,
    const uint nx_p, const uint ny_p, const ulong n_pad,
    const uint pad_x, const uint pad_y, const uint pad_z,
    const uint x0, const uint y0,
    const uint nx_c, const uint ny_c, const uint nz_sel,
    const uint n_comp)
{
    const ulong gid = (ulong)get_global_id(0);
    const ulong n_out_cells = (ulong)nx_c * (ulong)ny_c * (ulong)nz_sel;
    if (gid >= n_out_cells) return;
    const uint ix = (uint)(gid % (ulong)nx_c);
    const ulong rem = gid / (ulong)nx_c;
    const uint iy = (uint)(rem % (ulong)ny_c);
    const uint kz = (uint)(rem / (ulong)ny_c);
    const uint iz = z_list[kz];
    const ulong src_idx = (ulong)(pad_x + x0 + ix)
                        + (ulong)nx_p * ((ulong)(pad_y + y0 + iy)
                        + (ulong)ny_p * (ulong)(pad_z + iz));
    for (uint c = 0u; c < n_comp; ++c) {
        dst[(ulong)c * n_out_cells + gid] = src[(ulong)c * n_pad + src_idx];
    }
}

__kernel void extract_probe_lines_z_f32(
    __global const float* src,
    __global const uint* ij_list,
    __global float* dst,
    const uint nx_p, const uint ny_p, const ulong n_pad,
    const uint pad_x, const uint pad_y, const uint pad_z,
    const uint nz_int, const uint n_probes, const uint n_comp)
{
    const ulong gid = (ulong)get_global_id(0);
    const ulong total = (ulong)n_probes * (ulong)nz_int;
    if (gid >= total) return;
    const uint iz = (uint)(gid % (ulong)nz_int);
    const uint p  = (uint)(gid / (ulong)nz_int);
    const uint ix = ij_list[2u * p];
    const uint iy = ij_list[2u * p + 1u];
    const ulong src_idx = (ulong)(pad_x + ix)
                        + (ulong)nx_p * ((ulong)(pad_y + iy)
                        + (ulong)ny_p * (ulong)(pad_z + iz));
    const ulong dst_base = gid * (ulong)n_comp;
    for (uint c = 0u; c < n_comp; ++c) {
        dst[dst_base + (ulong)c] = src[(ulong)c * n_pad + src_idx];
    }
}

__kernel void accum_spanwise_stats_f32(
    __global const float* u_buf,
    __global const float* rho_buf,
    __global float* acc_sum,
    __global float* acc_comp,
    const uint nx_p, const uint ny_p, const ulong n_pad,
    const uint pad_x, const uint pad_y, const uint pad_z,
    const uint nx_i, const uint ny_i, const uint nz_i,
    const uint u_comp)
{
    const ulong gid = (ulong)get_global_id(0);
    const ulong n_xy = (ulong)nx_i * (ulong)ny_i;
    if (gid >= n_xy) return;
    const uint ix = (uint)(gid % (ulong)nx_i);
    const uint iy = (uint)(gid / (ulong)nx_i);
    const ulong stride_z = (ulong)nx_p * (ulong)ny_p;
    const ulong base_xy = (ulong)(pad_x + ix) + (ulong)nx_p * (ulong)(pad_y + iy)
                        + stride_z * (ulong)pad_z;

    float s0 = 0.0f, c0 = 0.0f;
    float s1 = 0.0f, c1 = 0.0f;
    float s2 = 0.0f, c2 = 0.0f;
    float s3 = 0.0f, c3 = 0.0f;
    float s4 = 0.0f, c4 = 0.0f;
    float s5 = 0.0f, c5 = 0.0f;
    float s6 = 0.0f, c6 = 0.0f;
    float s7 = 0.0f, c7 = 0.0f;
    float s8 = 0.0f, c8 = 0.0f;
    float s9 = 0.0f, c9 = 0.0f;

    for (uint iz = 0u; iz < nz_i; ++iz) {
        const ulong idx = base_xy + (ulong)iz * stride_z;
        const float ux = u_buf[idx];
        const float uy = (u_comp > 1u) ? u_buf[n_pad + idx] : 0.0f;
        const float uz = (u_comp > 2u) ? u_buf[2ul * n_pad + idx] : 0.0f;
        const float r  = rho_buf[idx];
        const float ux2 = ux * ux;
        const float uy2 = uy * uy;
        neumaier_add(&s0, &c0, ux);
        neumaier_add(&s1, &c1, uy);
        neumaier_add(&s2, &c2, uz);
        neumaier_add(&s3, &c3, ux2);
        neumaier_add(&s4, &c4, uy2);
        neumaier_add(&s5, &c5, uz * uz);
        neumaier_add(&s6, &c6, ux * uy);
        neumaier_add(&s7, &c7, ux2 * uy);
        neumaier_add(&s8, &c8, ux * uy2);
        neumaier_add(&s9, &c9, r);
    }

    const float inv_nz = 1.0f / (float)nz_i;
    const float vals[10] = {
        (s0 + c0) * inv_nz,
        (s1 + c1) * inv_nz,
        (s2 + c2) * inv_nz,
        (s3 + c3) * inv_nz,
        (s4 + c4) * inv_nz,
        (s5 + c5) * inv_nz,
        (s6 + c6) * inv_nz,
        (s7 + c7) * inv_nz,
        (s8 + c8) * inv_nz,
        (s9 + c9) * inv_nz,
    };

    for (uint k = 0u; k < 10u; ++k) {
        const ulong aidx = (ulong)k * n_xy + gid;
        float s = acc_sum[aidx];
        float c = acc_comp[aidx];
        neumaier_add(&s, &c, vals[k]);
        acc_sum[aidx] = s;
        acc_comp[aidx] = c;
    }
}
)CL";

}

GpuFieldOps::GpuFieldOps(backend::Device& dev) : dev_(&dev) {
    using turbolbm::ArgType;
    std::vector<backend::KernelSignature> sigs;

    sigs.push_back({"zero_f32", {
        {"dst", ArgType::buffer},
        {"count", ArgType::u64},
    }});

    sigs.push_back({"extract_slice_f32", {
        {"src", ArgType::buffer_const},
        {"z_list", ArgType::buffer_const},
        {"dst", ArgType::buffer},
        {"nx_p", ArgType::u32},
        {"ny_p", ArgType::u32},
        {"n_pad", ArgType::u64},
        {"pad_x", ArgType::u32},
        {"pad_y", ArgType::u32},
        {"pad_z", ArgType::u32},
        {"x0", ArgType::u32},
        {"y0", ArgType::u32},
        {"nx_c", ArgType::u32},
        {"ny_c", ArgType::u32},
        {"nz_sel", ArgType::u32},
        {"n_comp", ArgType::u32},
    }});

    sigs.push_back({"extract_probe_lines_z_f32", {
        {"src", ArgType::buffer_const},
        {"ij_list", ArgType::buffer_const},
        {"dst", ArgType::buffer},
        {"nx_p", ArgType::u32},
        {"ny_p", ArgType::u32},
        {"n_pad", ArgType::u64},
        {"pad_x", ArgType::u32},
        {"pad_y", ArgType::u32},
        {"pad_z", ArgType::u32},
        {"nz_int", ArgType::u32},
        {"n_probes", ArgType::u32},
        {"n_comp", ArgType::u32},
    }});

    sigs.push_back({"accum_spanwise_stats_f32", {
        {"u_buf", ArgType::buffer_const},
        {"rho_buf", ArgType::buffer_const},
        {"acc_sum", ArgType::buffer},
        {"acc_comp", ArgType::buffer},
        {"nx_p", ArgType::u32},
        {"ny_p", ArgType::u32},
        {"n_pad", ArgType::u64},
        {"pad_x", ArgType::u32},
        {"pad_y", ArgType::u32},
        {"pad_z", ArgType::u32},
        {"nx_i", ArgType::u32},
        {"ny_i", ArgType::u32},
        {"nz_i", ArgType::u32},
        {"u_comp", ArgType::u32},
    }});

    backend::BuildOptions bo;
    bo.deterministic = true;
    prog_ = dev_->build(kGpuStatsSource, sigs, bo);
}

GpuFieldOps::~GpuFieldOps() = default;

void GpuFieldOps::ensure_buf(std::unique_ptr<backend::Buffer>& b, std::uint64_t bytes) {
    const std::uint64_t alloc_bytes = std::max<std::uint64_t>(bytes, 16);
    if (b && b->size() >= alloc_bytes) return;
    backend::BufferDesc d;
    d.bytes = alloc_bytes;
    b = dev_->allocate(d);
}

std::vector<float> GpuFieldOps::extract_slice(
    backend::Queue& q,
    backend::Buffer& src,
    const GridLayout& layout,
    std::uint32_t components,
    std::array<std::uint32_t, 2> x_range,
    std::array<std::uint32_t, 2> y_range,
    std::span<const std::uint32_t> z_list)
{
    if (x_range[0] >= x_range[1] || x_range[1] > layout.interior[0])
        bad_arg("field_slice: x_range out of bounds");
    if (y_range[0] >= y_range[1] || y_range[1] > layout.interior[1])
        bad_arg("field_slice: y_range out of bounds");
    if (z_list.empty())
        bad_arg("field_slice: z_list must be non-empty");
    for (std::uint32_t iz : z_list) {
        if (iz >= layout.interior[2]) bad_arg("field_slice: z index " + std::to_string(iz) + " out of bounds");
    }

    const std::uint32_t nx_c = x_range[1] - x_range[0];
    const std::uint32_t ny_c = y_range[1] - y_range[0];
    const std::uint32_t nz_sel = static_cast<std::uint32_t>(z_list.size());
    const std::uint64_t n_out_cells = static_cast<std::uint64_t>(nx_c) * ny_c * nz_sel;
    const std::uint64_t total_floats = n_out_cells * components;
    const std::uint64_t n_pad = static_cast<std::uint64_t>(layout.padded[0]) * layout.padded[1] * layout.padded[2];

    const bool z_changed =
        !z_list_buf_ || cached_z_list_.size() != z_list.size() ||
        !std::equal(cached_z_list_.begin(), cached_z_list_.end(), z_list.begin());
    ensure_buf(z_list_buf_, z_list.size() * sizeof(std::uint32_t));
    ensure_buf(slice_out_buf_, total_floats * sizeof(float));

    if (z_changed) {
        cached_z_list_.assign(z_list.begin(), z_list.end());
        backend::Event w = q.write(*z_list_buf_, 0, cached_z_list_.size() * sizeof(std::uint32_t), cached_z_list_.data());
        w.wait();
    }

    backend::Kernel& k = prog_->kernel("extract_slice_f32");
    k.set("src", src);
    k.set("z_list", *z_list_buf_);
    k.set("dst", *slice_out_buf_);
    k.set("nx_p", layout.padded[0]);
    k.set("ny_p", layout.padded[1]);
    k.set("n_pad", n_pad);
    k.set("pad_x", layout.pad_lo[0]);
    k.set("pad_y", layout.pad_lo[1]);
    k.set("pad_z", layout.pad_lo[2]);
    k.set("x0", x_range[0]);
    k.set("y0", y_range[0]);
    k.set("nx_c", nx_c);
    k.set("ny_c", ny_c);
    k.set("nz_sel", nz_sel);
    k.set("n_comp", components);

    backend::Launch l;
    l.dims = 1;
    l.global = {round_up(n_out_cells, kWg), 1, 1};
    l.local = {kWg, 1, 1};
    (void)q.launch(k, l);

    std::vector<float> out(static_cast<std::size_t>(total_floats));
    backend::Event r = q.read(*slice_out_buf_, 0, total_floats * sizeof(float), out.data());
    r.wait();
    return out;
}

std::vector<float> GpuFieldOps::extract_probe_lines_z(
    backend::Queue& q,
    backend::Buffer& src,
    const GridLayout& layout,
    std::uint32_t components,
    std::span<const std::array<std::uint32_t, 2>> ij_list)
{
    if (ij_list.empty()) bad_arg("probe_lines_z: ij_list must be non-empty");
    std::vector<std::uint32_t> packed;
    packed.reserve(ij_list.size() * 2);
    for (const auto& ij : ij_list) {
        if (ij[0] >= layout.interior[0] || ij[1] >= layout.interior[1]) {
            bad_arg("probe_lines_z: probe (" + std::to_string(ij[0]) + ", " + std::to_string(ij[1]) + ") out of bounds");
        }
        packed.push_back(ij[0]);
        packed.push_back(ij[1]);
    }

    const std::uint32_t n_probes = static_cast<std::uint32_t>(ij_list.size());
    const std::uint32_t nz_int = layout.interior[2];
    const std::uint64_t total_items = static_cast<std::uint64_t>(n_probes) * nz_int;
    const std::uint64_t total_floats = total_items * components;
    const std::uint64_t n_pad = static_cast<std::uint64_t>(layout.padded[0]) * layout.padded[1] * layout.padded[2];

    const bool ij_changed =
        !ij_list_buf_ || cached_ij_list_ != packed;
    ensure_buf(ij_list_buf_, packed.size() * sizeof(std::uint32_t));
    ensure_buf(probe_out_buf_, total_floats * sizeof(float));

    if (ij_changed) {
        cached_ij_list_ = std::move(packed);
        backend::Event w = q.write(*ij_list_buf_, 0, cached_ij_list_.size() * sizeof(std::uint32_t), cached_ij_list_.data());
        w.wait();
    }

    backend::Kernel& k = prog_->kernel("extract_probe_lines_z_f32");
    k.set("src", src);
    k.set("ij_list", *ij_list_buf_);
    k.set("dst", *probe_out_buf_);
    k.set("nx_p", layout.padded[0]);
    k.set("ny_p", layout.padded[1]);
    k.set("n_pad", n_pad);
    k.set("pad_x", layout.pad_lo[0]);
    k.set("pad_y", layout.pad_lo[1]);
    k.set("pad_z", layout.pad_lo[2]);
    k.set("nz_int", nz_int);
    k.set("n_probes", n_probes);
    k.set("n_comp", components);

    backend::Launch l;
    l.dims = 1;
    l.global = {round_up(total_items, kWg), 1, 1};
    l.local = {kWg, 1, 1};
    (void)q.launch(k, l);

    std::vector<float> out(static_cast<std::size_t>(total_floats));
    backend::Event r = q.read(*probe_out_buf_, 0, total_floats * sizeof(float), out.data());
    r.wait();
    return out;
}

void GpuFieldOps::spanwise_reset(backend::Queue& q, SpanwiseStatsBuffer& buf, const GridLayout& layout) {
    const std::uint32_t nx = layout.interior[0];
    const std::uint32_t ny = layout.interior[1];
    const std::uint64_t n_floats = static_cast<std::uint64_t>(SpanwiseStatsBuffer::kChannels) * nx * ny;
    const std::uint64_t bytes = n_floats * sizeof(float);

    if (!buf.acc_sum || buf.acc_sum->size() < bytes || buf.nx != nx || buf.ny != ny) {
        backend::BufferDesc d;
        d.bytes = std::max<std::uint64_t>(bytes, 16);
        buf.acc_sum = dev_->allocate(d);
        buf.acc_comp = dev_->allocate(d);
        buf.nx = nx;
        buf.ny = ny;
    }
    buf.count = 0;

    backend::Kernel& zk = prog_->kernel("zero_f32");
    backend::Launch l;
    l.dims = 1;
    l.global = {round_up(n_floats, kWg), 1, 1};
    l.local = {kWg, 1, 1};

    zk.set("dst", *buf.acc_sum);
    zk.set("count", n_floats);
    (void)q.launch(zk, l);

    zk.set("dst", *buf.acc_comp);
    zk.set("count", n_floats);
    (void)q.launch(zk, l);
    q.flush();
}

void GpuFieldOps::spanwise_accum(
    backend::Queue& q,
    SpanwiseStatsBuffer& buf,
    backend::Buffer& u_buf,
    backend::Buffer& rho_buf,
    const GridLayout& layout,
    std::uint32_t u_components)
{
    if (!buf.acc_sum || buf.nx != layout.interior[0] || buf.ny != layout.interior[1]) {
        spanwise_reset(q, buf, layout);
    }

    const std::uint64_t n_pad = static_cast<std::uint64_t>(layout.padded[0]) * layout.padded[1] * layout.padded[2];
    const std::uint64_t n_xy = static_cast<std::uint64_t>(layout.interior[0]) * layout.interior[1];

    backend::Kernel& k = prog_->kernel("accum_spanwise_stats_f32");
    k.set("u_buf", u_buf);
    k.set("rho_buf", rho_buf);
    k.set("acc_sum", *buf.acc_sum);
    k.set("acc_comp", *buf.acc_comp);
    k.set("nx_p", layout.padded[0]);
    k.set("ny_p", layout.padded[1]);
    k.set("n_pad", n_pad);
    k.set("pad_x", layout.pad_lo[0]);
    k.set("pad_y", layout.pad_lo[1]);
    k.set("pad_z", layout.pad_lo[2]);
    k.set("nx_i", layout.interior[0]);
    k.set("ny_i", layout.interior[1]);
    k.set("nz_i", layout.interior[2]);
    k.set("u_comp", u_components);

    backend::Launch l;
    l.dims = 1;
    l.global = {round_up(n_xy, kWg), 1, 1};
    l.local = {kWg, 1, 1};
    (void)q.launch(k, l);
    q.flush();
    ++buf.count;
}

SpanwiseStatsResult GpuFieldOps::spanwise_read(backend::Queue& q, const SpanwiseStatsBuffer& buf) {
    SpanwiseStatsResult res;
    res.nx = buf.nx;
    res.ny = buf.ny;
    res.count = buf.count;
    const std::size_t n_xy = static_cast<std::size_t>(buf.nx) * buf.ny;
    res.u.assign(n_xy, 0.0f);
    res.v.assign(n_xy, 0.0f);
    res.w.assign(n_xy, 0.0f);
    res.urms.assign(n_xy, 0.0f);
    res.vrms.assign(n_xy, 0.0f);
    res.wrms.assign(n_xy, 0.0f);
    res.uv.assign(n_xy, 0.0f);
    res.uuv.assign(n_xy, 0.0f);
    res.uvv.assign(n_xy, 0.0f);
    res.rho.assign(n_xy, 0.0f);
    if (buf.count == 0 || !buf.acc_sum || n_xy == 0) return res;

    const std::size_t total = static_cast<std::size_t>(SpanwiseStatsBuffer::kChannels) * n_xy;
    std::vector<float> h_sum(total);
    std::vector<float> h_comp(total);
    q.read(*buf.acc_sum, 0, total * sizeof(float), h_sum.data()).wait();
    q.read(*buf.acc_comp, 0, total * sizeof(float), h_comp.data()).wait();

    const double inv_n = 1.0 / static_cast<double>(buf.count);
    const auto chan = [&](std::size_t k, std::size_t i) -> double {
        const std::size_t idx = k * n_xy + i;
        return (static_cast<double>(h_sum[idx]) + static_cast<double>(h_comp[idx])) * inv_n;
    };

    for (std::size_t i = 0; i < n_xy; ++i) {
        const double U = chan(0, i);
        const double V = chan(1, i);
        const double W = chan(2, i);
        const double uu = std::max(0.0, chan(3, i) - U * U);
        const double vv = std::max(0.0, chan(4, i) - V * V);
        const double ww = std::max(0.0, chan(5, i) - W * W);
        const double uv = chan(6, i) - U * V;
        const double uuv = chan(7, i) - 2.0 * U * uv - V * uu - U * U * V;
        const double uvv = chan(8, i) - 2.0 * V * uv - U * vv - U * V * V;
        const double rho = chan(9, i);

        res.u[i] = static_cast<float>(U);
        res.v[i] = static_cast<float>(V);
        res.w[i] = static_cast<float>(W);
        res.urms[i] = static_cast<float>(std::sqrt(uu));
        res.vrms[i] = static_cast<float>(std::sqrt(vv));
        res.wrms[i] = static_cast<float>(std::sqrt(ww));
        res.uv[i] = static_cast<float>(uv);
        res.uuv[i] = static_cast<float>(uuv);
        res.uvv[i] = static_cast<float>(uvv);
        res.rho[i] = static_cast<float>(rho);
    }
    return res;
}

}
