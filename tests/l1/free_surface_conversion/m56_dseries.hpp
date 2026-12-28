#pragma once

#include <cmath>
#include <filesystem>
#include <fstream>
#include <vector>

#include "m56_rig.hpp"

namespace turbolbm_m56 {

struct DSeries {
    double max_D = 0.0;
    double last_drift = 0.0;
    std::vector<double> drift;
    std::uint64_t n_fi = 0;
};

inline DSeries run_d_series(sm::Driver& d, int steps, int every, const std::filesystem::path& csv) {
    std::ofstream out(csv);
    out.precision(17);
    out << "step,M_tot,drift,N_FI,D\n";
    const MassSums m0 = mass_total(d);
    DSeries r;
    r.n_fi = m0.n_f + m0.n_i;
    double sum_n = static_cast<double>(r.n_fi);
    out << 0 << ',' << m0.mass << ",0," << r.n_fi << ",0\n";
    int i = 1;
    for (int t = every; t <= steps; t += every, ++i) {
        d.run(static_cast<std::uint64_t>(every), "writing");
        const MassSums ms = mass_total(d);
        sum_n += static_cast<double>(ms.n_f + ms.n_i);
        const double nbar = sum_n / (i + 1);
        turbolbm::Fixed128 df = ms.raw;
        df += -m0.raw;
        r.last_drift = df.to_double(ms.s);
        r.drift.push_back(r.last_drift);
        const double D = std::fabs(r.last_drift) / (std::ldexp(1.0, -24) * std::sqrt(std::max(static_cast<double>(t), 100.0) * nbar));
        r.max_D = std::max(r.max_D, D);
        out << t << ',' << ms.mass << ',' << r.last_drift << ',' << ms.n_f + ms.n_i << ',' << D << '\n';
    }
    return r;
}

}
