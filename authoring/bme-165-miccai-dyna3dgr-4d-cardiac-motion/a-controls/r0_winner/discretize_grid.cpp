// Copyright (c) 2024 USTC BME Miracle Lab. MIT, see LICENSE.
#include "grid.hpp"
#include <cstddef>

namespace {
inline void record_derivatives(const double* record, const double* offset,
                               double value, double amplitude_derivative,
                               double* gradient) {
    const double* precision = record + 4;
    for (int i = 0; i < 3; ++i) {
        double slope = 0.0;
        for (int j = 0; j < 3; ++j) {
            slope += (precision[3 * i + j] + precision[3 * j + i]) * offset[j];
            gradient[4 + 3 * i + j] -= 0.5 * value * offset[i] * offset[j];
        }
        gradient[i] += 0.5 * value * slope;
    }
    gradient[3] += amplitude_derivative;
}
}

extern "C" void backward(int n, int d, int h, int w, const double* spacing,
                         const double* records, const double* grad_output,
                         double* gradients) {
    std::fill(gradients, gradients + 13 * n, 0.0);
    compute_intensity_forward_kernel(n, d, h, w, spacing, records,
        [&](int gaussian_idx, int grid_idx, double dz, double dx, double dy,
            double intensity_value) {
            const double* record = records + 16 * gaussian_idx;
            const double* p = record + 4;
            const double offset[] = {dz, dx, dy};
            const double cotangent = grad_output[grid_idx];
            const double density = record[3] != 0.0 ? intensity_value / record[3] :
                std::exp(-0.5 * (dz * (p[0] * dz + p[1] * dx + p[2] * dy) +
                                 dx * (p[3] * dz + p[4] * dx + p[5] * dy) +
                                 dy * (p[6] * dz + p[7] * dx + p[8] * dy)));
            record_derivatives(record, offset, intensity_value * cotangent,
                               density * cotangent, gradients + 13 * gaussian_idx);
        });
}

// Linearization for the fitter. Columns are peak contrasts followed by
// component-major displacement and width controls.
extern "C" void cine_linearize(int n, int d, int h, int w, int m,
                               const double* spacing, const double* records,
                               const double* weights, const double* basis,
                               const double* width_factors,
                               const double* inverse_variances,
                               double* volume, float* jacobian) {
    const int columns = n + 6 * m;
    compute_intensity_forward_kernel(n, d, h, w, spacing, records,
        [&](int element, int voxel, double dz, double dx, double dy, double value) {
            volume[voxel] += value;
            const double* record = records + 16 * element;
            const double* p = record + 4;
            const double* b = basis + 9 * element;
            const double* factors = width_factors + 3 * element;
            const double* ivar = inverse_variances + 3 * element;
            float* row = jacobian + static_cast<std::size_t>(columns) * voxel;
            row[element] = static_cast<float>(value / record[3]);
            double derivative[6];
            for (int axis = 0; axis < 3; ++axis) {
                derivative[axis] = value *
                    (p[3 * axis] * dz + p[3 * axis + 1] * dx + p[3 * axis + 2] * dy);
                const double projected = b[axis] * dz + b[axis + 3] * dx + b[axis + 6] * dy;
                derivative[3 + axis] = value * projected * projected * ivar[axis] / factors[axis];
            }
            const double* response = weights + m * element;
            for (int component = 0; component < 6; ++component) {
                float* block = row + n + component * m;
                for (int node = 0; node < m; ++node) {
                    block[node] += static_cast<float>(derivative[component] * response[node]);
                }
            }
        });
}
