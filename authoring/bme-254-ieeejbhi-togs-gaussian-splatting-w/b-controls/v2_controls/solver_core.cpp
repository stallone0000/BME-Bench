#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>

extern "C" {

// Forward + exact adjoint for 4D rotational angiography with flex (g,h), shift D,
// widths R, opacity P (piecewise linear on K knots), two-bank trail a[F,2] and
// persistence b[F,2], and per-frame smooth background bg[F,H,H].
// Loss is 0.5 * sum PseudoHuber(pred - image; delta) per pixel.
double eval_loss_and_grad(
    int F, int N, int B, int K, int H,
    const int64_t* branch,      // [N]
    const double* base,         // [N]
    const double* time_arr,     // [F]
    const double* uv,           // [F, N, 2]
    const double* axial_nodet,  // [F, N, 2, 2] (axial - 0.3 I)
    const double* radial,       // [F, N, 2, 2]
    const double* image,        // [F, H, H]
    const double* bg,           // [F, H, H]
    const double* P,            // [N, K]
    const double* R,            // [B]
    const double* D,            // [F, 2]
    const double* g_arr,        // [F]
    const double* h_arr,        // [F]
    const double* a_arr,        // [F, 2]
    const double* b_arr,        // [F, 2]
    double huber_delta,
    double* grad_P,             // [N, K]
    double* grad_R,             // [B]
    double* grad_D,             // [F, 2]
    double* grad_g,             // [F]
    double* grad_h,             // [F]
    double* grad_a,             // [F, 2]
    double* grad_b,             // [F, 2]
    double* grad_bg             // [F, H, H] (equals dL/dpred)
) {
    const int HH = H * H;
    const double o_pt = 0.5 * (H - 1);
    const double det_var = 0.3;

    std::memset(grad_P, 0, sizeof(double) * N * K);
    std::memset(grad_R, 0, sizeof(double) * B);
    std::memset(grad_D, 0, sizeof(double) * F * 2);
    std::memset(grad_g, 0, sizeof(double) * F);
    std::memset(grad_h, 0, sizeof(double) * F);
    std::memset(grad_a, 0, sizeof(double) * F * 2);
    std::memset(grad_b, 0, sizeof(double) * F * 2);

    std::vector<double> center(F * N * 2);
    std::vector<double> cov(F * N * 4);
    std::vector<double> op(F * N);
    std::vector<double> I_clean(F * HH);
    std::vector<double> T_buf(F * HH, 0.0);
    std::vector<double> S_buf(F * HH);
    std::vector<double> Y_buf(F * HH);

    // Interpolation indices for each frame
    std::vector<int> k1_arr(F), k2_arr(F);
    std::vector<double> wk_arr(F);
    for (int f = 0; f < F; ++f) {
        double vt = time_arr[f] * (K - 1);
        int x1 = static_cast<int>(vt);
        int x2 = static_cast<int>(std::ceil(vt));
        if (x1 < 0) x1 = 0;
        if (x2 >= K) x2 = K - 1;
        k1_arr[f] = x1;
        k2_arr[f] = x2;
        wk_arr[f] = vt - x1;
    }

    // 1. Forward splatting
    for (int f = 0; f < F; ++f) {
        const double m00 = 1.0 + g_arr[f];
        const double m01 = -h_arr[f];
        const double m10 = h_arr[f];
        const double m11 = 1.0 + g_arr[f];
        const double du_shift = D[2 * f + 0];
        const double dv_shift = D[2 * f + 1];
        const int x1 = k1_arr[f];
        const int x2 = k2_arr[f];
        const double wk = wk_arr[f];

        double* trans = I_clean.data() + static_cast<size_t>(f) * HH;
        for (int p = 0; p < HH; ++p) trans[p] = 1.0;

        for (int i = 0; i < N; ++i) {
            const int b = static_cast<int>(branch[i]);
            const double r2 = R[b] * R[b];
            const size_t fn = static_cast<size_t>(f) * N + i;

            const double u0 = uv[2 * fn + 0] - o_pt;
            const double v0 = uv[2 * fn + 1] - o_pt;
            const double cu = o_pt + m00 * u0 + m01 * v0 + du_shift;
            const double cv = o_pt + m10 * u0 + m11 * v0 + dv_shift;
            center[2 * fn + 0] = cu;
            center[2 * fn + 1] = cv;

            const double a00 = axial_nodet[4 * fn + 0] + r2 * radial[4 * fn + 0];
            const double a01 = axial_nodet[4 * fn + 1] + r2 * radial[4 * fn + 1];
            const double a10 = axial_nodet[4 * fn + 2] + r2 * radial[4 * fn + 2];
            const double a11 = axial_nodet[4 * fn + 3] + r2 * radial[4 * fn + 3];
            // M A M^T + 0.3 I
            const double t00 = m00 * a00 + m01 * a10;
            const double t01 = m00 * a01 + m01 * a11;
            const double t10 = m10 * a00 + m11 * a10;
            const double t11 = m10 * a01 + m11 * a11;

            const double s00 = t00 * m00 + t01 * m01 + det_var;
            const double s01 = t00 * m10 + t01 * m11;
            const double s10 = t10 * m00 + t11 * m01;
            const double s11 = t10 * m10 + t11 * m11 + det_var;
            cov[4 * fn + 0] = s00;
            cov[4 * fn + 1] = s01;
            cov[4 * fn + 2] = s10;
            cov[4 * fn + 3] = s11;

            const double alpha = base[i] + P[i * K + x1] + wk * (P[i * K + x2] - P[i * K + x1]);
            op[fn] = alpha;
            if (alpha == 0.0) continue;

            const double off = 0.5 * (s01 + s10);
            const double det = s00 * s11 - off * off;
            if (!(det > 1e-18)) continue;
            const double inv_det = 1.0 / det;
            const double i00 = s11 * inv_det;
            const double i01 = -off * inv_det;
            const double i11 = s00 * inv_det;

            const double ru = std::sqrt(25.0 * std::max(s00, 0.0)) + 1.0;
            const double rv = std::sqrt(25.0 * std::max(s11, 0.0)) + 1.0;
            int umin = std::max(0, static_cast<int>(std::floor(cu - ru)));
            int umax = std::min(H - 1, static_cast<int>(std::ceil(cu + ru)));
            int vmin = std::max(0, static_cast<int>(std::floor(cv - rv)));
            int vmax = std::min(H - 1, static_cast<int>(std::ceil(cv + rv)));
            if (umin > umax || vmin > vmax) continue;

            for (int v = vmin; v <= vmax; ++v) {
                const double dv = static_cast<double>(v) - cv;
                const double dv2 = dv * dv * i11;
                const double tdv = 2.0 * dv * i01;
                double* rowp = trans + v * H;
                for (int u = umin; u <= umax; ++u) {
                    const double du = static_cast<double>(u) - cu;
                    const double q = du * du * i00 + du * tdv + dv2;
                    if (q <= 25.0) {
                        const double w = alpha * std::exp(-0.5 * q);
                        rowp[u] *= (1.0 - w);
                    }
                }
            }
        }
        for (int p = 0; p < HH; ++p) trans[p] = 1.0 - trans[p];
    }

    // 2. Forward acquisition channel & loss
    double total_loss = 0.0;
    const double d2 = huber_delta * huber_delta;
    for (int f = 0; f < F; ++f) {
        const double* If = I_clean.data() + static_cast<size_t>(f) * HH;
        double* Tf = T_buf.data() + static_cast<size_t>(f) * HH;
        double* Sf = S_buf.data() + static_cast<size_t>(f) * HH;
        double* Yf = Y_buf.data() + static_cast<size_t>(f) * HH;
        const double* Yprev = (f > 0) ? (Y_buf.data() + static_cast<size_t>(f - 1) * HH) : nullptr;
        const double* bgf = bg + static_cast<size_t>(f) * HH;
        const double* imgf = image + static_cast<size_t>(f) * HH;
        double* gpred = grad_bg + static_cast<size_t>(f) * HH;

        const double a0 = a_arr[2 * f + 0], a1 = a_arr[2 * f + 1];
        const double b0 = b_arr[2 * f + 0], b1 = b_arr[2 * f + 1];

        for (int v = 0; v < H; ++v) {
            const int bank = v & 1;
            const double af = bank ? a1 : a0;
            const double bf = bank ? b1 : b0;
            const int dir = bank ? -1 : 1;
            const double* Irow = If + v * H;
            double* Trow = Tf + v * H;
            double* Srow = Sf + v * H;
            double* Yrow = Yf + v * H;
            const double* Yprow = Yprev ? (Yprev + v * H) : nullptr;
            const double* bgrow = bgf + v * H;
            const double* imgrow = imgf + v * H;
            double* gprow = gpred + v * H;

            for (int u = 0; u < H; ++u) {
                double tv = 0.0;
                int u1 = u - dir, u2 = u - 2 * dir, u3 = u - 3 * dir;
                if (u1 >= 0 && u1 < H) tv += 0.45 * Irow[u1];
                if (u2 >= 0 && u2 < H) tv += 0.33 * Irow[u2];
                if (u3 >= 0 && u3 < H) tv += 0.22 * Irow[u3];
                Trow[u] = tv;
                const double sv = (1.0 - af) * Irow[u] + af * tv;
                Srow[u] = sv;
                const double yp = Yprow ? Yprow[u] : 0.0;
                const double yv = (1.0 - bf) * sv + bf * yp;
                Yrow[u] = yv;

                const double res = (yv + bgrow[u]) - imgrow[u];
                const double s = std::sqrt(1.0 + (res * res) / d2);
                total_loss += d2 * (s - 1.0);
                gprow[u] = res / s;
            }
        }
    }

    // 3. Adjoint through acquisition channel (reverse time)
    std::vector<double> gY_next(HH, 0.0);
    std::vector<double> gS(HH);
    std::vector<double> gI_all(F * HH, 0.0);

    for (int f = F - 1; f >= 0; --f) {
        const double* If = I_clean.data() + static_cast<size_t>(f) * HH;
        const double* Tf = T_buf.data() + static_cast<size_t>(f) * HH;
        const double* Sf = S_buf.data() + static_cast<size_t>(f) * HH;
        const double* Yprev = (f > 0) ? (Y_buf.data() + static_cast<size_t>(f - 1) * HH) : nullptr;
        const double* gpred = grad_bg + static_cast<size_t>(f) * HH;
        double* gIf = gI_all.data() + static_cast<size_t>(f) * HH;

        const double a0 = a_arr[2 * f + 0], a1 = a_arr[2 * f + 1];
        const double b0 = b_arr[2 * f + 0], b1 = b_arr[2 * f + 1];
        double ga0 = 0.0, ga1 = 0.0, gb0 = 0.0, gb1 = 0.0;

        for (int v = 0; v < H; ++v) {
            const int bank = v & 1;
            const double af = bank ? a1 : a0;
            const double bf = bank ? b1 : b0;
            const int dir = bank ? -1 : 1;

            const double* Irow = If + v * H;
            const double* Trow = Tf + v * H;
            const double* Srow = Sf + v * H;
            const double* Yprow = Yprev ? (Yprev + v * H) : nullptr;
            const double* gprow = gpred + v * H;
            double* gYnrow = gY_next.data() + v * H;
            double* gSrow = gS.data() + v * H;
            double* gIrow = gIf + v * H;

            for (int u = 0; u < H; ++u) {
                const double gY = gprow[u] + gYnrow[u];
                const double yp = Yprow ? Yprow[u] : 0.0;
                const double db_contrib = gY * (yp - Srow[u]);
                if (bank) gb1 += db_contrib; else gb0 += db_contrib;

                const double gs = (1.0 - bf) * gY;
                gSrow[u] = gs;
                gYnrow[u] = bf * gY;

                const double da_contrib = gs * (Trow[u] - Irow[u]);
                if (bank) ga1 += da_contrib; else ga0 += da_contrib;
            }
            for (int u = 0; u < H; ++u) {
                double gi = (1.0 - af) * gSrow[u];
                int u1 = u + dir, u2 = u + 2 * dir, u3 = u + 3 * dir;
                if (u1 >= 0 && u1 < H) gi += af * 0.45 * gSrow[u1];
                if (u2 >= 0 && u2 < H) gi += af * 0.33 * gSrow[u2];
                if (u3 >= 0 && u3 < H) gi += af * 0.22 * gSrow[u3];
                gIrow[u] = gi;
            }
        }
        grad_a[2 * f + 0] = ga0;
        grad_a[2 * f + 1] = ga1;
        grad_b[2 * f + 0] = gb0;
        grad_b[2 * f + 1] = gb1;
    }

    // 4. Adjoint through splatting
    for (int f = 0; f < F; ++f) {
        const double* If = I_clean.data() + static_cast<size_t>(f) * HH;
        const double* gIf = gI_all.data() + static_cast<size_t>(f) * HH;
        const double m00 = 1.0 + g_arr[f];
        const double m01 = -h_arr[f];
        const double m10 = h_arr[f];
        const double m11 = 1.0 + g_arr[f];
        const int x1 = k1_arr[f];
        const int x2 = k2_arr[f];
        const double wk = wk_arr[f];

        double gDu = 0.0, gDv = 0.0, gg = 0.0, gh = 0.0;

        for (int i = 0; i < N; ++i) {
            const size_t fn = static_cast<size_t>(f) * N + i;
            const double alpha = op[fn];
            const double cu = center[2 * fn + 0];
            const double cv = center[2 * fn + 1];
            const double s00 = cov[4 * fn + 0];
            const double s01 = cov[4 * fn + 1];
            const double s10 = cov[4 * fn + 2];
            const double s11 = cov[4 * fn + 3];
            const double off = 0.5 * (s01 + s10);
            const double det = s00 * s11 - off * off;
            if (!(det > 1e-18)) continue;
            const double inv_det = 1.0 / det;
            const double i00 = s11 * inv_det;
            const double i01 = -off * inv_det;
            const double i11 = s00 * inv_det;

            const double ru = std::sqrt(25.0 * std::max(s00, 0.0)) + 1.0;
            const double rv = std::sqrt(25.0 * std::max(s11, 0.0)) + 1.0;
            int umin = std::max(0, static_cast<int>(std::floor(cu - ru)));
            int umax = std::min(H - 1, static_cast<int>(std::ceil(cu + ru)));
            int vmin = std::max(0, static_cast<int>(std::floor(cv - rv)));
            int vmax = std::min(H - 1, static_cast<int>(std::ceil(cv + rv)));
            if (umin > umax || vmin > vmax) continue;

            double g_alpha = 0.0;
            double g_cu = 0.0, g_cv = 0.0;
            double g_s00 = 0.0, g_s01 = 0.0, g_s11 = 0.0;

            for (int v = vmin; v <= vmax; ++v) {
                const double dv = static_cast<double>(v) - cv;
                const double dv2 = dv * dv * i11;
                const double tdv = 2.0 * dv * i01;
                const double* Irow = If + v * H;
                const double* gIrow = gIf + v * H;
                for (int u = umin; u <= umax; ++u) {
                    const double du = static_cast<double>(u) - cu;
                    const double q = du * du * i00 + du * tdv + dv2;
                    if (q <= 25.0) {
                        const double e = std::exp(-0.5 * q);
                        const double w = alpha * e;
                        const double denom = std::max(1.0 - w, 1e-12);
                        const double T_tot = 1.0 - Irow[u];
                        const double gw = gIrow[u] * (T_tot / denom);
                        g_alpha += gw * e;

                        const double gq = -0.5 * w * gw;
                        const double z0 = i00 * du + i01 * dv;
                        const double z1 = i01 * du + i11 * dv;
                        g_cu += -2.0 * gq * z0;
                        g_cv += -2.0 * gq * z1;
                        g_s00 += -gq * z0 * z0;
                        g_s01 += -gq * z0 * z1; // off-diagonal (both 01 and 10 get this)
                        g_s11 += -gq * z1 * z1;
                    }
                }
            }

            // Opacity -> P
            grad_P[i * K + x1] += g_alpha * (1.0 - wk);
            grad_P[i * K + x2] += g_alpha * wk;

            // Center -> D, M
            gDu += g_cu;
            gDv += g_cv;
            const double u0 = uv[2 * fn + 0] - o_pt;
            const double v0 = uv[2 * fn + 1] - o_pt;
            double dm00 = g_cu * u0;
            double dm01 = g_cu * v0;
            double dm10 = g_cv * u0;
            double dm11 = g_cv * v0;

            // Covariance -> M, C0 -> R
            const int b = static_cast<int>(branch[i]);
            const double r2 = R[b] * R[b];
            const double a00 = axial_nodet[4 * fn + 0] + r2 * radial[4 * fn + 0];
            const double a01 = axial_nodet[4 * fn + 1] + r2 * radial[4 * fn + 1];
            const double a10 = axial_nodet[4 * fn + 2] + r2 * radial[4 * fn + 2];
            const double a11 = axial_nodet[4 * fn + 3] + r2 * radial[4 * fn + 3];

            // Symmetrized G = [[g_s00, g_s01], [g_s01, g_s11]]
            // dM += 2 * G * M * A
            const double gm00 = g_s00 * m00 + g_s01 * m10;
            const double gm01 = g_s00 * m01 + g_s01 * m11;
            const double gm10 = g_s01 * m00 + g_s11 * m10;
            const double gm11 = g_s01 * m01 + g_s11 * m11;

            dm00 += 2.0 * (gm00 * a00 + gm01 * a10);
            dm01 += 2.0 * (gm00 * a01 + gm01 * a11);
            dm10 += 2.0 * (gm10 * a00 + gm11 * a10);
            dm11 += 2.0 * (gm10 * a01 + gm11 * a11);

            gg += dm00 + dm11;
            gh += dm10 - dm01;

            // dA = M^T * G * M
            const double mtg00 = m00 * g_s00 + m10 * g_s01;
            const double mtg01 = m00 * g_s01 + m10 * g_s11;
            const double mtg10 = m01 * g_s00 + m11 * g_s01;
            const double mtg11 = m01 * g_s01 + m11 * g_s11;

            const double da00 = mtg00 * m00 + mtg01 * m10;
            const double da01 = mtg00 * m01 + mtg01 * m11;
            const double da10 = mtg10 * m00 + mtg11 * m10;
            const double da11 = mtg10 * m01 + mtg11 * m11;

            const double d_r2 = da00 * radial[4 * fn + 0] + da01 * radial[4 * fn + 1]
                              + da10 * radial[4 * fn + 2] + da11 * radial[4 * fn + 3];
            grad_R[b] += 2.0 * R[b] * d_r2;
        }

        grad_D[2 * f + 0] = gDu;
        grad_D[2 * f + 1] = gDv;
        grad_g[f] = gg;
        grad_h[f] = gh;
    }

    return total_loss;
}

} // extern "C"
