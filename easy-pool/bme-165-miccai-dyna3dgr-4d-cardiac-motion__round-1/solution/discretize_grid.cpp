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
            const double peak = records[16*gaussian_idx+3];
            double unit = 0.;
            if (peak != 0.) {
                unit = intensity_value / peak;
            } else {
                const double r[] = {dz, dx, dy};
                for (int i=0; i<3; ++i)
                    for (int j=0; j<3; ++j)
                        unit += r[i]*inv_cov[3*i+j]*r[j];
                unit = std::exp(-.5*unit);
            }
            grad_gaussian_center[3] += grad_output_val * unit;
            double common_term = 0.5 * intensity_value * grad_output_val;
            grad_gaussian_center[0] += common_term * (2 * inv_cov[0] * dz + (inv_cov[1] + inv_cov[3]) * dx + (inv_cov[2] + inv_cov[6]) * dy);
            grad_gaussian_center[1] += common_term * ((inv_cov[3] + inv_cov[1]) * dz + 2 * inv_cov[4] * dx + (inv_cov[5] + inv_cov[7]) * dy);
            grad_gaussian_center[2] += common_term * ((inv_cov[6] + inv_cov[2]) * dz + (inv_cov[7] + inv_cov[5]) * dx + 2 * inv_cov[8] * dy);
            double grad_common = -0.5 * intensity_value * grad_output_val;
            grad_inv_covariance[0] += grad_common * dz * dz;
            grad_inv_covariance[1] += grad_common * dz * dx;
            grad_inv_covariance[2] += grad_common * dz * dy;
            grad_inv_covariance[3] += grad_common * dx * dz;
            grad_inv_covariance[4] += grad_common * dx * dx;
            grad_inv_covariance[5] += grad_common * dx * dy;
            grad_inv_covariance[6] += grad_common * dy * dz;
            grad_inv_covariance[7] += grad_common * dy * dx;
            grad_inv_covariance[8] += grad_common * dy * dy;
        });
}
