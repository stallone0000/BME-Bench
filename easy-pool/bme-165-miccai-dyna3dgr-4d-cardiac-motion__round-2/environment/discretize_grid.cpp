// Copyright (c) 2024 USTC BME Miracle Lab. MIT, see LICENSE.
#include "grid.hpp"

extern "C" void backward(int n, int d, int h, int w, const double* spacing,
                         const double* records, const double* grad_output,
                         double* gradients) {
    compute_intensity_forward_kernel(n, d, h, w, spacing, records,
        [&](int gaussian_idx, int grid_idx, double dz, double dx, double dy,
            double intensity_value) {
            const double* inv_cov = records + 16 * gaussian_idx + 4;
            double* grad_gaussian_center = gradients + 13 * gaussian_idx;
            double* grad_inv_covariance = grad_gaussian_center + 4;
            double grad_output_val = grad_output[grid_idx];
            // TODO accumulate all 13 derivatives for this contribution.
        });
}
