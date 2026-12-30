// Independent Role B reference C++17 volumetric Gaussian kernel and adjoint.
#include <algorithm>
#include <cmath>
using std::max;
using std::min;

extern "C" void ref_render(int n, int d, int h, int w, const double* spacing,
                           const double* records, double* out) {
    const int hw = h * w;
    for (int g = 0; g < n; ++g) {
        const double* rec = records + 16 * g;
        const double* P = rec + 4;
        const double* ext = rec + 13;
        const double mz = rec[0] / spacing[0];
        const double mx = rec[1] / spacing[1];
        const double my = rec[2] / spacing[2];
        const double ez = ext[0] / spacing[0];
        const double ex = ext[1] / spacing[1];
        const double ey = ext[2] / spacing[2];
        const int z0 = max(0, (int)std::ceil(mz - ez));
        const int x0 = max(0, (int)std::ceil(mx - ex));
        const int y0 = max(0, (int)std::ceil(my - ey));
        const int z1 = min(d - 1, (int)std::floor(mz + ez));
        const int x1 = min(h - 1, (int)std::floor(mx + ex));
        const int y1 = min(w - 1, (int)std::floor(my + ey));
        const double peak = rec[3];
        for (int z = z0; z <= z1; ++z) {
            const double dz = z * spacing[0] - rec[0];
            for (int x = x0; x <= x1; ++x) {
                const double dx = x * spacing[1] - rec[1];
                const int zx = z * hw + x * w;
                for (int y = y0; y <= y1; ++y) {
                    const double dy = y * spacing[2] - rec[2];
                    const double power = -0.5 * (
                        dz * (P[0] * dz + P[1] * dx + P[2] * dy) +
                        dx * (P[3] * dz + P[4] * dx + P[5] * dy) +
                        dy * (P[6] * dz + P[7] * dx + P[8] * dy)
                    );
                    out[zx + y] += peak * std::exp(power);
                }
            }
        }
    }
}

extern "C" void ref_backward(int n, int d, int h, int w, const double* spacing,
                             const double* records, const double* cot,
                             double* grads) {
    const int hw = h * w;
    for (int g = 0; g < n; ++g) {
        const double* rec = records + 16 * g;
        const double* P = rec + 4;
        const double* ext = rec + 13;
        double* gr = grads + 13 * g;
        const double mz = rec[0] / spacing[0];
        const double mx = rec[1] / spacing[1];
        const double my = rec[2] / spacing[2];
        const double ez = ext[0] / spacing[0];
        const double ex = ext[1] / spacing[1];
        const double ey = ext[2] / spacing[2];
        const int z0 = max(0, (int)std::ceil(mz - ez));
        const int x0 = max(0, (int)std::ceil(mx - ex));
        const int y0 = max(0, (int)std::ceil(my - ey));
        const int z1 = min(d - 1, (int)std::floor(mz + ez));
        const int x1 = min(h - 1, (int)std::floor(mx + ex));
        const int y1 = min(w - 1, (int)std::floor(my + ey));
        const double peak = rec[3];
        // Symmetrized precision for d(power)/d(center) = +0.5 * (P + P^T) r
        const double s00 = P[0];
        const double s01 = 0.5 * (P[1] + P[3]);
        const double s02 = 0.5 * (P[2] + P[6]);
        const double s11 = P[4];
        const double s12 = 0.5 * (P[5] + P[7]);
        const double s22 = P[8];
        for (int z = z0; z <= z1; ++z) {
            const double dz = z * spacing[0] - rec[0];
            for (int x = x0; x <= x1; ++x) {
                const double dx = x * spacing[1] - rec[1];
                const int zx = z * hw + x * w;
                for (int y = y0; y <= y1; ++y) {
                    const double dy = y * spacing[2] - rec[2];
                    const double power = -0.5 * (
                        dz * (P[0] * dz + P[1] * dx + P[2] * dy) +
                        dx * (P[3] * dz + P[4] * dx + P[5] * dy) +
                        dy * (P[6] * dz + P[7] * dx + P[8] * dy)
                    );
                    const double ep = std::exp(power);
                    const double gv = cot[zx + y];
                    gr[3] += gv * ep;
                    const double wv = gv * peak * ep;
                    gr[0] += wv * (s00 * dz + s01 * dx + s02 * dy);
                    gr[1] += wv * (s01 * dz + s11 * dx + s12 * dy);
                    gr[2] += wv * (s02 * dz + s12 * dx + s22 * dy);
                    const double hwv = -0.5 * wv;
                    gr[4]  += hwv * dz * dz;
                    gr[5]  += hwv * dz * dx;
                    gr[6]  += hwv * dz * dy;
                    gr[7]  += hwv * dx * dz;
                    gr[8]  += hwv * dx * dx;
                    gr[9]  += hwv * dx * dy;
                    gr[10] += hwv * dy * dz;
                    gr[11] += hwv * dy * dx;
                    gr[12] += hwv * dy * dy;
                }
            }
        }
    }
}
