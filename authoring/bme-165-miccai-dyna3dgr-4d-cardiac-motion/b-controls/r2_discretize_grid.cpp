// Copyright (c) 2024 USTC BME Miracle Lab. MIT, see LICENSE.
#include "grid.hpp"

extern "C" void backward(int n, int d, int h, int w, const double* spacing,
                         const double* records, const double* grad_output,
                         double* gradients) {
    compute_intensity_forward_kernel(n, d, h, w, spacing, records,
        [&](int g, int idx, double dz, double dx, double dy, double val) {
            const double* P = records + 16 * g + 4;
            const double peak = records[16 * g + 3];
            double* gr = gradients + 13 * g;
            const double cot = grad_output[idx];
            double e;
            if (peak != 0.0) {
                e = val / peak;
            } else {
                const double p = -0.5 * (
                    dz * (P[0] * dz + P[1] * dx + P[2] * dy) +
                    dx * (P[3] * dz + P[4] * dx + P[5] * dy) +
                    dy * (P[6] * dz + P[7] * dx + P[8] * dy)
                );
                e = std::exp(p);
            }
            const double wval = cot * val;
            gr[0] += wval * (P[0] * dz + 0.5 * (P[1] + P[3]) * dx + 0.5 * (P[2] + P[6]) * dy);
            gr[1] += wval * (0.5 * (P[3] + P[1]) * dz + P[4] * dx + 0.5 * (P[5] + P[7]) * dy);
            gr[2] += wval * (0.5 * (P[6] + P[2]) * dz + 0.5 * (P[7] + P[5]) * dx + P[8] * dy);
            gr[3] += cot * e;
            const double hw = -0.5 * wval;
            gr[4]  += hw * dz * dz;
            gr[5]  += hw * dz * dx;
            gr[6]  += hw * dz * dy;
            gr[7]  += hw * dx * dz;
            gr[8]  += hw * dx * dx;
            gr[9]  += hw * dx * dy;
            gr[10] += hw * dy * dz;
            gr[11] += hw * dy * dx;
            gr[12] += hw * dy * dy;
        });
}
