#include <algorithm>
#include <array>
#include <cmath>
#include "/workspace/flux.hpp"

namespace {
inline phys::State rk4_minute(const phys::Flux &fl, const phys::State &z, double cs, double sn) {
    auto add = [](const phys::State &a, const phys::State &b, double s) {
        phys::State r;
        for (int i = 0; i < 13; ++i) {
            r[i] = a[i] + s * b[i];
        }
        return r;
    };
    const phys::State k1 = fl.rate(z, cs, sn);
    const phys::State k2 = fl.rate(add(z, k1, 0.5), cs, sn);
    const phys::State k3 = fl.rate(add(z, k2, 0.5), cs, sn);
    const phys::State k4 = fl.rate(add(z, k3, 1.0), cs, sn);
    phys::State out;
    for (int i = 0; i < 13; ++i) {
        const double v = z[i] + (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0;
        out[i] = v < 0.0 ? 0.0 : v;
    }
    return out;
}
}  // namespace

extern "C" void sim_step(
    const double *p,
    double *z_io,
    int tick,
    double meal_g,
    double bolus_u,
    double *out_gp,
    double *out_gsc
) {
    const phys::Flux fl(p);
    phys::State z;
    for (int i = 0; i < 13; ++i) {
        z[i] = z_io[i];
    }
    z[0] += meal_g * 1000.0;
    z[10] += bolus_u * (6000.0 / phys::BW);
    const double ang = (2.0 * M_PI / 288.0) * static_cast<double>(tick);
    const double cs = std::cos(ang);
    const double sn = std::sin(ang);
    for (int m = 0; m < 5; ++m) {
        z = rk4_minute(fl, z, cs, sn);
    }
    for (int i = 0; i < 13; ++i) {
        z_io[i] = z[i];
    }
    *out_gp = z[3] / phys::V;
    *out_gsc = z[12] / phys::V;
}

extern "C" void sim_diag_grid(
    const double *p,
    const double *z0,
    int tick0,
    const double *sched_24,
    double fb,
    double fm,
    double *out_gsc_25x24
) {
    const phys::Flux fl(p);
    const double two_pi_288 = 2.0 * M_PI / 288.0;
    double cs_arr[24];
    double sn_arr[24];
    for (int h = 0; h < 24; ++h) {
        const double ang = two_pi_288 * static_cast<double>(tick0 + h);
        cs_arr[h] = std::cos(ang);
        sn_arr[h] = std::sin(ang);
    }
    for (int b = 0; b < 5; ++b) {
        for (int m = 0; m < 5; ++m) {
            phys::State z;
            for (int i = 0; i < 13; ++i) {
                z[i] = z0[i];
            }
            const int row = b * 5 + m;
            for (int h = 0; h < 24; ++h) {
                const double mg = sched_24[h] + (h == 0 ? 10.0 * static_cast<double>(m) * fm : 0.0);
                const double bu = (h == 0 ? 1.25 * static_cast<double>(b) * fb : 0.0);
                z[0] += mg * 1000.0;
                z[10] += bu * (6000.0 / phys::BW);
                for (int s = 0; s < 5; ++s) {
                    z = rk4_minute(fl, z, cs_arr[h], sn_arr[h]);
                }
                out_gsc_25x24[row * 24 + h] = z[12] / phys::V;
            }
        }
    }
}
