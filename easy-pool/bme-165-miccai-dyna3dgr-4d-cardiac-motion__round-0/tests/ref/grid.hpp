// Copyright (c) 2024 USTC BME Miracle Lab. MIT, see LICENSE.
// Serial port. Physical units and rotated support. Each record consists
// of center[3], peak, row-major precision[9] and physical half-box[3].
#pragma once
#include <algorithm>
#include <cmath>
using std::max;
using std::min;

template<class Visitor>
inline void compute_intensity_forward_kernel(
    int const_num_gaussians, int const_grid_size_z, int const_grid_size_x,
    int const_grid_size_y, const double* spacing, const double* records,
    Visitor visit) {
    for (int gaussian_idx = 0; gaussian_idx < const_num_gaussians; ++gaussian_idx) {
        const double* centers = records + 16 * gaussian_idx;
        const double* inv_cov = centers + 4;
        const double* extent = centers + 13;
        double mean_z = centers[0] / spacing[0];
        double mean_x = centers[1] / spacing[1];
        double mean_y = centers[2] / spacing[2];
        double expand_z = extent[0] / spacing[0];
        double expand_x = extent[1] / spacing[1];
        double expand_y = extent[2] / spacing[2];
        int z_start = max(0, (int)std::ceil(mean_z - expand_z));
        int x_start = max(0, (int)std::ceil(mean_x - expand_x));
        int y_start = max(0, (int)std::ceil(mean_y - expand_y));
        int z_end = min(const_grid_size_z-1, (int)std::floor(mean_z + expand_z));
        int x_end = min(const_grid_size_x-1, (int)std::floor(mean_x + expand_x));
        int y_end = min(const_grid_size_y-1, (int)std::floor(mean_y + expand_y));

        int grid_xy = const_grid_size_x * const_grid_size_y;
        double intensity = centers[3];
        for (int z = z_start; z <= z_end; ++z){
            for (int x = x_start; x <= x_end; ++x) {
                for (int y = y_start; y <= y_end; ++y){
                    int grid_idx = z * grid_xy + x * const_grid_size_y + y;
                    double dz = z * spacing[0] - centers[0];
                    double dx = x * spacing[1] - centers[1];
                    double dy = y * spacing[2] - centers[2];
                    double power = -0.5 * (
                        dz * (inv_cov[0] * dz + inv_cov[1] * dx + inv_cov[2] * dy) +
                        dx * (inv_cov[3] * dz + inv_cov[4] * dx + inv_cov[5] * dy) +
                        dy * (inv_cov[6] * dz + inv_cov[7] * dx + inv_cov[8] * dy)
                    );

                    // Compute the density value
                    double intensity_value = intensity * std::exp(power);
                    visit(gaussian_idx, grid_idx, dz, dx, dy, intensity_value);
                }
            }
        }
    }
}

extern "C" void render(int n, int d, int h, int w, const double* spacing,
                       const double* records, double* intensity_grid) {
    compute_intensity_forward_kernel(n, d, h, w, spacing, records,
        [&](int, int i, double, double, double, double value){
            intensity_grid[i] += value;
        });
}
