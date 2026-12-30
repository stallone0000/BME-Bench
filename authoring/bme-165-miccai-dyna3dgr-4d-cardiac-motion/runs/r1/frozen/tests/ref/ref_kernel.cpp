#include <algorithm>
#include <cmath>

extern "C" void ref_render(int n, int d, int h, int w, const double* spacing,
                           const double* records, double* out) {
    const double sp0 = spacing[0], sp1 = spacing[1], sp2 = spacing[2];
    const int hw = h * w;
    for (int g = 0; g < n; ++g) {
        const double* rec = records + 16 * g;
        const double c0 = rec[0], c1 = rec[1], c2 = rec[2];
        const double peak = rec[3];
        const double* P = rec + 4;
        const double hb0 = rec[13], hb1 = rec[14], hb2 = rec[15];

        const double mz = c0 / sp0, mx = c1 / sp1, my = c2 / sp2;
        const double ez = hb0 / sp0, ex = hb1 / sp1, ey = hb2 / sp2;
        const int z0 = std::max(0, static_cast<int>(std::ceil(mz - ez)));
        const int x0 = std::max(0, static_cast<int>(std::ceil(mx - ex)));
        const int y0 = std::max(0, static_cast<int>(std::ceil(my - ey)));
        const int z1 = std::min(d - 1, static_cast<int>(std::floor(mz + ez)));
        const int x1 = std::min(h - 1, static_cast<int>(std::floor(mx + ex)));
        const int y1 = std::min(w - 1, static_cast<int>(std::floor(my + ey)));

        for (int z = z0; z <= z1; ++z) {
            const double dz = z * sp0 - c0;
            for (int x = x0; x <= x1; ++x) {
                const double dx = x * sp1 - c1;
                for (int y = y0; y <= y1; ++y) {
                    const double dy = y * sp2 - c2;
                    const double quad =
                        dz * (P[0] * dz + P[1] * dx + P[2] * dy) +
                        dx * (P[3] * dz + P[4] * dx + P[5] * dy) +
                        dy * (P[6] * dz + P[7] * dx + P[8] * dy);
                    const double val = peak * std::exp(-0.5 * quad);
                    out[z * hw + x * w + y] += val;
                }
            }
        }
    }
}

extern "C" void ref_backward(int n, int d, int h, int w, const double* spacing,
                             const double* records, const double* cotangent,
                             double* grads) {
    const double sp0 = spacing[0], sp1 = spacing[1], sp2 = spacing[2];
    const int hw = h * w;
    for (int g = 0; g < n; ++g) {
        const double* rec = records + 16 * g;
        const double c0 = rec[0], c1 = rec[1], c2 = rec[2];
        const double peak = rec[3];
        const double* P = rec + 4;
        const double hb0 = rec[13], hb1 = rec[14], hb2 = rec[15];
        double* out = grads + 13 * g;

        const double mz = c0 / sp0, mx = c1 / sp1, my = c2 / sp2;
        const double ez = hb0 / sp0, ex = hb1 / sp1, ey = hb2 / sp2;
        const int z0 = std::max(0, static_cast<int>(std::ceil(mz - ez)));
        const int x0 = std::max(0, static_cast<int>(std::ceil(mx - ex)));
        const int y0 = std::max(0, static_cast<int>(std::ceil(my - ey)));
        const int z1 = std::min(d - 1, static_cast<int>(std::floor(mz + ez)));
        const int x1 = std::min(h - 1, static_cast<int>(std::floor(mx + ex)));
        const int y1 = std::min(w - 1, static_cast<int>(std::floor(my + ey)));

        const double p01s = 0.5 * (P[1] + P[3]);
        const double p02s = 0.5 * (P[2] + P[6]);
        const double p12s = 0.5 * (P[5] + P[7]);

        for (int z = z0; z <= z1; ++z) {
            const double dz = z * sp0 - c0;
            for (int x = x0; x <= x1; ++x) {
                const double dx = x * sp1 - c1;
                for (int y = y0; y <= y1; ++y) {
                    const double dy = y * sp2 - c2;
                    const double quad =
                        dz * (P[0] * dz + P[1] * dx + P[2] * dy) +
                        dx * (P[3] * dz + P[4] * dx + P[5] * dy) +
                        dy * (P[6] * dz + P[7] * dx + P[8] * dy);
                    const double exv = std::exp(-0.5 * quad);
                    const double val = peak * exv;
                    const double cot = cotangent[z * hw + x * w + y];
                    const double vw = val * cot;

                    out[0] += vw * (P[0] * dz + p01s * dx + p02s * dy);
                    out[1] += vw * (p01s * dz + P[4] * dx + p12s * dy);
                    out[2] += vw * (p02s * dz + p12s * dx + P[8] * dy);
                    out[3] += exv * cot;

                    const double r[3] = {dz, dx, dy};
                    for (int i = 0; i < 3; ++i) {
                        for (int j = 0; j < 3; ++j) {
                            out[4 + 3 * i + j] += -0.5 * r[i] * r[j] * vw;
                        }
                    }
                }
            }
        }
    }
}
