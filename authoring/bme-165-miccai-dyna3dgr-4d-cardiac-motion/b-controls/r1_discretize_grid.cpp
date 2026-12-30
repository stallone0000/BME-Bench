// Copyright (c) 2024 USTC BME Miracle Lab. MIT, see LICENSE.
#include "grid.hpp"

extern "C" void backward(int n, int d, int h, int w, const double* spacing,
                         const double* records, const double* grad_output,
                         double* gradients) {
    compute_intensity_forward_kernel(n, d, h, w, spacing, records,
        [&](int gaussian_idx, int grid_idx, double dz, double dx, double dy,
            double intensity_value) {
            const double* rec = records + 16 * gaussian_idx;
            const double* P = rec + 4;
            double* g_c = gradients + 13 * gaussian_idx;
            double* g_p = g_c + 4;
            const double gv = grad_output[grid_idx];
            const double peak = rec[3];
            double ep;
            if (peak != 0.0) {
                ep = intensity_value / peak;
            } else {
                const double power = -0.5 * (
                    dz * (P[0] * dz + P[1] * dx + P[2] * dy) +
                    dx * (P[3] * dz + P[4] * dx + P[5] * dy) +
                    dy * (P[6] * dz + P[7] * dx + P[8] * dy)
                );
                ep = std::exp(power);
            }
            g_c[3] += gv * ep;
            const double wv = 0.5 * gv * intensity_value;
            g_c[0] += wv * (2.0 * P[0] * dz + (P[1] + P[3]) * dx + (P[2] + P[6]) * dy);
            g_c[1] += wv * ((P[1] + P[3]) * dz + 2.0 * P[4] * dx + (P[5] + P[7]) * dy);
            g_c[2] += wv * ((P[2] + P[6]) * dz + (P[5] + P[7]) * dx + 2.0 * P[8] * dy);
            const double hwv = -0.5 * gv * intensity_value;
            g_p[0] += hwv * dz * dz;
            g_p[1] += hwv * dz * dx;
            g_p[2] += hwv * dz * dy;
            g_p[3] += hwv * dx * dz;
            g_p[4] += hwv * dx * dx;
            g_p[5] += hwv * dx * dy;
            g_p[6] += hwv * dy * dz;
            g_p[7] += hwv * dy * dx;
            g_p[8] += hwv * dy * dy;
        });
}
