#include <algorithm>
#include <cmath>

using std::max;
using std::min;

namespace {

template <class Visitor>
inline void traverse_grid(
    int n, int d, int h, int w,
    const double* spacing,
    const double* records,
    Visitor visit) {
    const int grid_xy = h * w;
    for (int g = 0; g < n; ++g) {
        const double* rec = records + 16 * g;
        const double* inv_cov = rec + 4;
        const double* extent = rec + 13;

        const double mean_z = rec[0] / spacing[0];
        const double mean_x = rec[1] / spacing[1];
        const double mean_y = rec[2] / spacing[2];
        const double expand_z = extent[0] / spacing[0];
        const double expand_x = extent[1] / spacing[1];
        const double expand_y = extent[2] / spacing[2];

        const int z_start = max(0, (int)std::ceil(mean_z - expand_z));
        const int x_start = max(0, (int)std::ceil(mean_x - expand_x));
        const int y_start = max(0, (int)std::ceil(mean_y - expand_y));
        const int z_end = min(d - 1, (int)std::floor(mean_z + expand_z));
        const int x_end = min(h - 1, (int)std::floor(mean_x + expand_x));
        const int y_end = min(w - 1, (int)std::floor(mean_y + expand_y));

        const double peak = rec[3];
        for (int z = z_start; z <= z_end; ++z) {
            const double dz = z * spacing[0] - rec[0];
            for (int x = x_start; x <= x_end; ++x) {
                const double dx = x * spacing[1] - rec[1];
                for (int y = y_start; y <= y_end; ++y) {
                    const int idx = z * grid_xy + x * w + y;
                    const double dy = y * spacing[2] - rec[2];
                    const double power = -0.5 * (
                        dz * (inv_cov[0] * dz + inv_cov[1] * dx + inv_cov[2] * dy) +
                        dx * (inv_cov[3] * dz + inv_cov[4] * dx + inv_cov[5] * dy) +
                        dy * (inv_cov[6] * dz + inv_cov[7] * dx + inv_cov[8] * dy)
                    );
                    const double e = std::exp(power);
                    visit(g, idx, dz, dx, dy, e, peak * e, inv_cov);
                }
            }
        }
    }
}

}  // namespace

extern "C" void ref_render(
    int n, int d, int h, int w,
    const double* spacing,
    const double* records,
    double* out) {
    traverse_grid(
        n, d, h, w, spacing, records,
        [&](int, int idx, double, double, double, double, double val, const double*) {
            out[idx] += val;
        });
}

extern "C" void ref_backward(
    int n, int d, int h, int w,
    const double* spacing,
    const double* records,
    const double* cotangent,
    double* grads) {
    traverse_grid(
        n, d, h, w, spacing, records,
        [&](int g, int idx, double dz, double dx, double dy,
            double e, double val, const double* P) {
            const double cot = cotangent[idx];
            const double wval = cot * val;
            double* gr = grads + 13 * g;

            // Independent 3x3 precision P: d(-0.5 r^T P r)/dC = +0.5 (P + P^T) r
            const double pr_z = P[0] * dz + 0.5 * (P[1] + P[3]) * dx + 0.5 * (P[2] + P[6]) * dy;
            const double pr_x = 0.5 * (P[3] + P[1]) * dz + P[4] * dx + 0.5 * (P[5] + P[7]) * dy;
            const double pr_y = 0.5 * (P[6] + P[2]) * dz + 0.5 * (P[7] + P[5]) * dx + P[8] * dy;

            gr[0] += wval * pr_z;
            gr[1] += wval * pr_x;
            gr[2] += wval * pr_y;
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
