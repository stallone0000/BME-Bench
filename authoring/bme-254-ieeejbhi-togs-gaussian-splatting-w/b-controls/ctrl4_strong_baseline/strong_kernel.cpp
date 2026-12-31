#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>

extern "C" {

// Exact forward + adjoint gradient wrt alpha[F,N], R[B], D[F,2], and GxG bilinear bg[F,G,G]
// under pseudo-Huber loss with parameter delta.
double eval_huber_fg(
    const double* uv,      // [F, N, 2]
    const double* axial,   // [F, N, 2, 2]
    const double* radial,  // [F, N, 2, 2]
    const double* alpha,   // [F, N]
    const int64_t* branch, // [N]
    const double* R,       // [B]
    const double* D,       // [F, 2]
    const double* bg,      // [F, G*G]
    const double* target,  // [F, H, H]
    int32_t F,
    int32_t N,
    int32_t B,
    int32_t H,
    int32_t G,
    double delta,
    double* g_alpha,       // [F, N]
    double* g_R,           // [B]
    double* g_D,           // [F, 2]
    double* g_bg           // [F, G*G]
) {
    const int32_t HH = H * H;
    const int32_t GG = G * G;
    std::fill(g_alpha, g_alpha + static_cast<int64_t>(F) * N, 0.0);
    std::fill(g_R, g_R + B, 0.0);
    std::fill(g_D, g_D + static_cast<int64_t>(F) * 2, 0.0);
    std::fill(g_bg, g_bg + static_cast<int64_t>(F) * GG, 0.0);

    std::vector<double> trans(HH);
    std::vector<double> dL_dpred(HH);

    double total_loss = 0.0;
    const double inv_d2 = 1.0 / (delta * delta);
    const double grid_scale = (H > 1) ? static_cast<double>(G - 1) / static_cast<double>(H - 1) : 0.0;

    for (int32_t f = 0; f < F; ++f) {
        std::fill(trans.begin(), trans.end(), 1.0);
        const double dx = D[f * 2 + 0];
        const double dy = D[f * 2 + 1];

        for (int32_t i = 0; i < N; ++i) {
            const double a_i = alpha[static_cast<int64_t>(f) * N + i];
            if (a_i <= 0.0) continue;
            const int64_t b = branch[i];
            const double r2 = R[b] * R[b];
            const int64_t uoff = (static_cast<int64_t>(f) * N + i) * 2;
            const double cx = uv[uoff + 0] + dx;
            const double cy = uv[uoff + 1] + dy;
            const int64_t coff = (static_cast<int64_t>(f) * N + i) * 4;
            const double s00 = axial[coff + 0] + r2 * radial[coff + 0];
            const double s01 = 0.5 * (axial[coff + 1] + axial[coff + 2])
                             + r2 * 0.5 * (radial[coff + 1] + radial[coff + 2]);
            const double s11 = axial[coff + 3] + r2 * radial[coff + 3];
            const double det = s00 * s11 - s01 * s01;
            if (!(det > 1e-12)) continue;
            const double inv_det = 1.0 / det;
            const double rx = 5.0 * std::sqrt(s00);
            const double ry = 5.0 * std::sqrt(s11);
            int32_t c0 = std::max(0, static_cast<int32_t>(std::floor(cx - rx)));
            int32_t c1 = std::min(H - 1, static_cast<int32_t>(std::ceil(cx + rx)));
            int32_t r0 = std::max(0, static_cast<int32_t>(std::floor(cy - ry)));
            int32_t r1 = std::min(H - 1, static_cast<int32_t>(std::ceil(cy + ry)));
            for (int32_t row = r0; row <= r1; ++row) {
                const double hy = static_cast<double>(row) - cy;
                double* tp = trans.data() + row * H;
                for (int32_t col = c0; col <= c1; ++col) {
                    const double hx = static_cast<double>(col) - cx;
                    const double q = (s11 * hx * hx - 2.0 * s01 * hx * hy + s00 * hy * hy) * inv_det;
                    if (q <= 25.0) {
                        const double cov = a_i * std::exp(-0.5 * q);
                        tp[col] *= (1.0 - cov);
                    }
                }
            }
        }

        const double* bgf = bg + static_cast<int64_t>(f) * GG;
        double* gbgf = g_bg + static_cast<int64_t>(f) * GG;
        const double* tgt = target + static_cast<int64_t>(f) * HH;

        for (int32_t row = 0; row < H; ++row) {
            const double fy = static_cast<double>(row) * grid_scale;
            const int32_t gy = std::min(G - 2, static_cast<int32_t>(fy));
            const double wy = fy - static_cast<double>(gy);
            for (int32_t col = 0; col < H; ++col) {
                const double fx = static_cast<double>(col) * grid_scale;
                const int32_t gx = std::min(G - 2, static_cast<int32_t>(fx));
                const double wx = fx - static_cast<double>(gx);
                const int32_t k = gy * G + gx;
                const double bval = (1.0 - wy) * ((1.0 - wx) * bgf[k] + wx * bgf[k + 1])
                                  + wy * ((1.0 - wx) * bgf[k + G] + wx * bgf[k + G + 1]);
                const int32_t p = row * H + col;
                const double res = (1.0 - trans[p]) + bval - tgt[p];
                const double t = std::sqrt(1.0 + res * res * inv_d2);
                total_loss += (res * res) / (1.0 + t);
                const double dl = res / t;
                dL_dpred[p] = dl;
                gbgf[k]         += (1.0 - wx) * (1.0 - wy) * dl;
                gbgf[k + 1]     += wx * (1.0 - wy) * dl;
                gbgf[k + G]     += (1.0 - wx) * wy * dl;
                gbgf[k + G + 1] += wx * wy * dl;
            }
        }

        double gd_x = 0.0, gd_y = 0.0;
        for (int32_t i = 0; i < N; ++i) {
            const double a_i = alpha[static_cast<int64_t>(f) * N + i];
            if (a_i <= 0.0) continue;
            const int64_t b = branch[i];
            const double rb = R[b];
            const double r2 = rb * rb;
            const int64_t uoff = (static_cast<int64_t>(f) * N + i) * 2;
            const double cx = uv[uoff + 0] + dx;
            const double cy = uv[uoff + 1] + dy;
            const int64_t coff = (static_cast<int64_t>(f) * N + i) * 4;
            const double r00 = radial[coff + 0];
            const double r01 = 0.5 * (radial[coff + 1] + radial[coff + 2]);
            const double r11 = radial[coff + 3];
            const double s00 = axial[coff + 0] + r2 * r00;
            const double s01 = 0.5 * (axial[coff + 1] + axial[coff + 2]) + r2 * r01;
            const double s11 = axial[coff + 3] + r2 * r11;
            const double det = s00 * s11 - s01 * s01;
            if (!(det > 1e-12)) continue;
            const double inv_det = 1.0 / det;
            const double p00 = s11 * inv_det;
            const double p01 = -s01 * inv_det;
            const double p11 = s00 * inv_det;

            const double t00 = p00 * r00 + p01 * r01;
            const double t01 = p00 * r01 + p01 * r11;
            const double t10 = p01 * r00 + p11 * r01;
            const double t11 = p01 * r01 + p11 * r11;
            const double m00 = t00 * p00 + t01 * p01;
            const double m01 = t00 * p01 + t01 * p11;
            const double m11 = t10 * p01 + t11 * p11;

            const double rx = 5.0 * std::sqrt(s00);
            const double ry = 5.0 * std::sqrt(s11);
            int32_t c0 = std::max(0, static_cast<int32_t>(std::floor(cx - rx)));
            int32_t c1 = std::min(H - 1, static_cast<int32_t>(std::ceil(cx + rx)));
            int32_t r0 = std::max(0, static_cast<int32_t>(std::floor(cy - ry)));
            int32_t r1 = std::min(H - 1, static_cast<int32_t>(std::ceil(cy + ry)));

            double ga = 0.0;
            double gr = 0.0;
            for (int32_t row = r0; row <= r1; ++row) {
                const double hy = static_cast<double>(row) - cy;
                for (int32_t col = c0; col <= c1; ++col) {
                    const double hx = static_cast<double>(col) - cx;
                    const double q = p00 * hx * hx + 2.0 * p01 * hx * hy + p11 * hy * hy;
                    if (q <= 25.0) {
                        const double e = std::exp(-0.5 * q);
                        const double cov = a_i * e;
                        const int32_t p = row * H + col;
                        const double denom = std::max(1.0 - cov, 1e-9);
                        const double dL_dcov = dL_dpred[p] * (trans[p] / denom);
                        ga += dL_dcov * e;
                        const double dL_dq = dL_dcov * (-0.5 * cov);
                        const double ux = p00 * hx + p01 * hy;
                        const double uy = p01 * hx + p11 * hy;
                        gd_x += dL_dq * (-2.0 * ux);
                        gd_y += dL_dq * (-2.0 * uy);
                        const double hMh = m00 * hx * hx + 2.0 * m01 * hx * hy + m11 * hy * hy;
                        gr += dL_dq * (-2.0 * rb * hMh);
                    }
                }
            }
            g_alpha[static_cast<int64_t>(f) * N + i] = ga;
            g_R[b] += gr;
        }
        g_D[f * 2 + 0] = gd_x;
        g_D[f * 2 + 1] = gd_y;
    }

    return total_loss;
}

}  // extern "C"
