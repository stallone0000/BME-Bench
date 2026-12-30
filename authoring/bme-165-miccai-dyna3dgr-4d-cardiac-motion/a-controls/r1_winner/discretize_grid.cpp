// Copyright (c) 2024 USTC BME Miracle Lab. MIT, see LICENSE.
#include "grid.hpp"

extern "C" void backward(int n, int d, int h, int w, const double* spacing,
                         const double* records, const double* grad_output,
                         double* gradients) {
    compute_intensity_forward_kernel(n, d, h, w, spacing, records,
        [&](int element, int voxel, double dz, double dx, double dy,
            double value) {
            const double* record = records + 16 * element;
            const double* precision = record + 4;
            double* gradient = gradients + 13 * element;
            const double offset[] = {dz, dx, dy};
            const double cotangent = grad_output[voxel];
            const double weighted_density = cotangent * value;
            double quadratic = 0.0;
            for (int i = 0; i < 3; ++i) {
                double row = 0.0;
                double column = 0.0;
                for (int j = 0; j < 3; ++j) {
                    row += precision[3 * i + j] * offset[j];
                    column += precision[3 * j + i] * offset[j];
                    gradient[4 + 3 * i + j] -=
                        0.5 * weighted_density * offset[i] * offset[j];
                }
                gradient[i] += 0.5 * weighted_density * (row + column);
                quadratic += offset[i] * row;
            }
            gradient[3] += cotangent * std::exp(-0.5 * quadratic);
        });
}

// Rasterize element signals and the Jacobian of the frame's geometric controls.
// The chain array stores coefficients of the ten monomials in voxel offsets.
extern "C" void linearize(int n, int d, int h, int w, int parameters,
                          const double* spacing, const double* records,
                          const float* chain, float* elements, float* jacobian) {
    compute_intensity_forward_kernel(n, d, h, w, spacing, records,
        [&](int element, int voxel, double z, double x, double y, double value) {
            elements[voxel * n + element] = static_cast<float>(value);
            if (parameters == 0) {
                return;
            }
            const float scores[] = {
                static_cast<float>(value),
                static_cast<float>(value * z),
                static_cast<float>(value * x),
                static_cast<float>(value * y),
                static_cast<float>(value * z * z),
                static_cast<float>(value * z * x),
                static_cast<float>(value * z * y),
                static_cast<float>(value * x * x),
                static_cast<float>(value * x * y),
                static_cast<float>(value * y * y)
            };
            const float* coefficients = chain + element * 10 * parameters;
            float* row = jacobian + voxel * parameters;
            for (int j = 0; j < parameters; ++j) {
                float contribution = 0.0f;
                for (int k = 0; k < 10; ++k) {
                    contribution += scores[k] * coefficients[k * parameters + j];
                }
                row[j] += contribution;
            }
        });
}
