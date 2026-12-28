#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "backend/probe.hpp"
#include "l1_device.hpp"

#include "../../common/m52_plic_rig.hpp"

namespace turbolbm::test::m52 {

inline const char* test_kernels() {
    return R"CL(
float tst_plic_d0_trig(float V0, float nx, float ny, float nz) {
  float ax = fabs(nx), ay = fabs(ny), az = fabs(nz);
  float n1 = fmin(ax, fmin(ay, az));
  float n3 = fmax(ax, fmax(ay, az));
  float S = ax + ay + az;
  float n2 = S - n1 - n3;
  float V = 0.5f - fabs(V0 - 0.5f);
  float m1 = n1 / S, m2 = n2 / S, m3 = n3 / S;
  float m12 = m1 + m2;
  float alpha;
  if (m12 <= 2.0f * m3 * V) {
    alpha = m3 * V + 0.5f * m12;
  } else {
    float V1 = m1 * m1 / (6.0f * m2 * m3);
    if (V1 <= V && (V < V1 + (m2 - m1) / (2.0f * m3) || m1 < 1.17549435e-38f)) {
      alpha = 0.5f * (m1 + sqrt(m1 * m1 + 8.0f * m2 * m3 * (V - V1)));
    } else if (V < V1) {
      alpha = cbrt(6.0f * m1 * m2 * m3 * V);
    } else {
      float c, b, a;
      float V31 = (m3 * m3 * (3.0f * m12 - m3) + m1 * m1 * (m1 - 3.0f * m3) + m2 * m2 * (m2 - 3.0f * m3)) / (6.0f * m1 * m2 * m3);
      if (m3 < m12 && V >= V31) {
        c = 0.5f;
        b = 0.5f * (m1 * m1 + m2 * m2 + m3 * m3);
        a = 0.5f * (6.0f * m1 * m2 * m3 * V - m1 * m1 * m1 - m2 * m2 * m2 - m3 * m3 * m3);
      } else {
        c = m12;
        b = m1 * m1 + m2 * m2;
        a = 6.0f * m1 * m2 * m3 * V - m1 * m1 * m1 - m2 * m2 * m2;
      }
      float t = sqrt(fmax(c * c - b, 0.0f));
      float arg = clamp((c * c * c - 1.5f * b * c - 0.5f * a) / (t * t * t), -1.0f, 1.0f);
      alpha = c - 2.0f * t * sin(asin(arg) / 3.0f);
    }
  }
  float sgn = V0 > 0.5f ? 1.0f : (V0 < 0.5f ? -1.0f : 0.0f);
  return S * sgn * (0.5f - alpha);
}

KERNEL void tst_plic(GLOBAL float* in, GLOBAL float* out, uint n) {
  size_t i = get_global_id(0);
  if (i < n) out[i] = fs_plic_d0(in[4 * i], in[4 * i + 1], in[4 * i + 2], in[4 * i + 3]);
}

KERNEL void tst_plic_trig(GLOBAL float* in, GLOBAL float* out, uint n) {
  size_t i = get_global_id(0);
  if (i < n) out[i] = tst_plic_d0_trig(in[4 * i], in[4 * i + 1], in[4 * i + 2], in[4 * i + 3]);
}
)CL";
}

class DeviceD0 {
public:
    explicit DeviceD0(const std::string& cache_name) : dev_(turbolbm::backend::test_device()) {
        turbolbm::backend::fresh_cache_dir(cache_name);
        const std::string src = std::string(turbolbm::backend::portability_prologue()) + "\n" + read_text(clh_path()) + "\n" + test_kernels();
        const std::vector<turbolbm::backend::KernelSignature> sigs{
            {"tst_plic", {{"in", turbolbm::ArgType::buffer}, {"out", turbolbm::ArgType::buffer}, {"n", turbolbm::ArgType::u32}}},
            {"tst_plic_trig", {{"in", turbolbm::ArgType::buffer}, {"out", turbolbm::ArgType::buffer}, {"n", turbolbm::ArgType::u32}}}};
        prog_ = dev_.build(src, sigs, turbolbm::backend::BuildOptions{});
        queue_ = dev_.queue();
    }

    std::vector<float> run(const char* kernel, const std::vector<float>& packed) {
        const std::size_t total = packed.size() / 4;
        std::vector<float> out(total);
        constexpr std::size_t chunk = std::size_t{1} << 19;
        turbolbm::backend::Kernel& k = prog_->kernel(kernel);
        for (std::size_t first = 0; first < total; first += chunk) {
            const std::size_t n = std::min(chunk, total - first);
            auto in = dev_.allocate(turbolbm::backend::BufferDesc{n * 16u, false});
            auto ob = dev_.allocate(turbolbm::backend::BufferDesc{n * 4u, false});
            queue_->write(*in, 0, n * 16u, packed.data() + 4 * first);
            k.set("in", *in);
            k.set("out", *ob);
            k.set("n", static_cast<std::uint32_t>(n));
            turbolbm::backend::Launch l;
            l.dims = 1;
            l.global = {(n + 63) / 64 * 64, 1, 1};
            l.local = {64, 1, 1};
            queue_->launch(k, l).wait();
            queue_->read(*ob, 0, n * 4u, out.data() + first).wait();
            queue_->finish();
        }
        return out;
    }

private:
    turbolbm::backend::Device& dev_;
    std::unique_ptr<turbolbm::backend::Program> prog_;
    std::unique_ptr<turbolbm::backend::Queue> queue_;
};

inline void push_record(std::vector<float>& packed, float V0, const std::array<float, 3>& n) {
    packed.push_back(V0);
    packed.insert(packed.end(), n.begin(), n.end());
}

struct ErrorStats {
    double max = 0.0, sum = 0.0;
    std::size_t count = 0, nonfinite = 0, worst = 0;
    double mean() const { return count ? sum / static_cast<double>(count) : 0.0; }
    void add(double e, std::size_t index) {
        ++count;
        if (!std::isfinite(e)) {
            ++nonfinite;
            return;
        }
        sum += e;
        if (e > max) {
            max = e;
            worst = index;
        }
    }
};

}
