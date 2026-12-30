// Copyright (c) 2024 USTC BME Miracle Lab. MIT, see LICENSE.
#include "grid.hpp"

extern "C" void backward(int n, int d, int h, int w, const double* spacing,
                         const double* records, const double* grad_output,
                         double* gradients) {
    compute_intensity_forward_kernel(n, d, h, w, spacing, records,
        [&](int gaussian_idx, int grid_idx, double dz, double dx, double dy,
            double intensity_value) {
            const double* rec = records + 16 * gaussian_idx;
            const double* inv_cov = rec + 4;
            double* grad_gaussian_center = gradients + 13 * gaussian_idx;
            double* grad_inv_covariance = grad_gaussian_center + 4;
            double grad_output_val = grad_output[grid_idx];
            double vw = intensity_value * grad_output_val;
            double p01 = 0.5 * (inv_cov[1] + inv_cov[3]);
            double p02 = 0.5 * (inv_cov[2] + inv_cov[6]);
            double p12 = 0.5 * (inv_cov[5] + inv_cov[7]);
            grad_gaussian_center[0] += vw * (inv_cov[0] * dz + p01 * dx + p02 * dy);
            grad_gaussian_center[1] += vw * (p01 * dz + inv_cov[4] * dx + p12 * dy);
            grad_gaussian_center[2] += vw * (p02 * dz + p12 * dx + inv_cov[8] * dy);
            if (rec[3] != 0.0) {
                grad_gaussian_center[3] += vw / rec[3];
            }
            double r[3] = {dz, dx, dy};
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    grad_inv_covariance[3 * i + j] += -0.5 * r[i] * r[j] * vw;
                }
            }
        });
}
