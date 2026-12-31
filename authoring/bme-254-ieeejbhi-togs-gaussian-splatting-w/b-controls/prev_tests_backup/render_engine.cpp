#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>

extern "C" {

void render_stack_f64(
    int F,
    int N,
    int H,
    const double* uv,        // [F, N, 2] (u=col, v=row)
    const double* shifts,    // [F, 2] (du, dv)
    const double* axial,     // [F, N, 2, 2]
    const double* radial,    // [F, N, 2, 2]
    const int64_t* branch,   // [N]
    const double* R,         // [B]
    const double* opacities, // [F, N]
    double* out_images       // [F, H, H] [f, row=v, col=u]
) {
    const int HH = H * H;
    std::vector<double> trans(HH);

    for (int f = 0; f < F; ++f) {
        std::fill(trans.begin(), trans.end(), 1.0);
        const double du_shift = shifts[2 * f + 0];
        const double dv_shift = shifts[2 * f + 1];

        for (int i = 0; i < N; ++i) {
            const double op = opacities[f * N + i];
            if (op == 0.0) continue;

            const double rb = R[branch[i]];
            const double r2 = rb * rb;

            const int cov_idx = (f * N + i) * 4;
            const double s00 = axial[cov_idx + 0] + r2 * radial[cov_idx + 0];
            const double s01 = axial[cov_idx + 1] + r2 * radial[cov_idx + 1];
            const double s10 = axial[cov_idx + 2] + r2 * radial[cov_idx + 2];
            const double s11 = axial[cov_idx + 3] + r2 * radial[cov_idx + 3];
            const double off = 0.5 * (s01 + s10);
            const double det = s00 * s11 - off * off;
            if (det <= 0.0) continue;
            const double inv_det = 1.0 / det;
            const double i00 = s11 * inv_det;
            const double i01 = -off * inv_det;
            const double i11 = s00 * inv_det;

            const int uv_idx = (f * N + i) * 2;
            const double cu = uv[uv_idx + 0] + du_shift;
            const double cv = uv[uv_idx + 1] + dv_shift;

            const double rx = 5.0 * std::sqrt(std::max(0.0, s00)) + 1.0;
            const double ry = 5.0 * std::sqrt(std::max(0.0, s11)) + 1.0;

            int u0 = static_cast<int>(std::floor(cu - rx));
            int u1 = static_cast<int>(std::ceil(cu + rx));
            int v0 = static_cast<int>(std::floor(cv - ry));
            int v1 = static_cast<int>(std::ceil(cv + ry));

            if (u0 < 0) u0 = 0;
            if (u1 >= H) u1 = H - 1;
            if (v0 < 0) v0 = 0;
            if (v1 >= H) v1 = H - 1;
            if (u0 > u1 || v0 > v1) continue;

            for (int v = v0; v <= v1; ++v) {
                const double hv = static_cast<double>(v) - cv;
                const double q_vv = i11 * hv * hv;
                const double two_i01_hv = 2.0 * i01 * hv;
                double* row_trans = trans.data() + v * H;
                for (int u = u0; u <= u1; ++u) {
                    const double hu = static_cast<double>(u) - cu;
                    const double q = i00 * hu * hu + two_i01_hv * hu + q_vv;
                    if (q <= 25.0) {
                        const double cov = op * std::exp(-0.5 * q);
                        row_trans[u] *= (1.0 - cov);
                    }
                }
            }
        }

        double* dst = out_images + f * HH;
        for (int p = 0; p < HH; ++p) {
            dst[p] = 1.0 - trans[p];
        }
    }
}

void apply_channel_f64(
    int F,
    int H,
    const double* clean_I, // [F, H, H]
    const double* a,       // [F]
    const double* b,       // [F]
    double* out_Y          // [F, H, H]
) {
    const int HH = H * H;
    std::vector<double> prev_Y(HH, 0.0);

    for (int f = 0; f < F; ++f) {
        const double af = a[f];
        const double one_m_a = 1.0 - af;
        const double bf = b[f];
        const double one_m_b = 1.0 - bf;
        const double* If = clean_I + f * HH;
        double* Yf = out_Y + f * HH;

        for (int v = 0; v < H; ++v) {
            const double* Irow = If + v * H;
            double* Yrow = Yf + v * H;
            double* Prow = prev_Y.data() + v * H;
            for (int u = 0; u < H; ++u) {
                const double i1 = (u >= 1) ? Irow[u - 1] : 0.0;
                const double i2 = (u >= 2) ? Irow[u - 2] : 0.0;
                const double i3 = (u >= 3) ? Irow[u - 3] : 0.0;
                const double tf = 0.45 * i1 + 0.33 * i2 + 0.22 * i3;
                const double sf = one_m_a * Irow[u] + af * tf;
                const double yv = one_m_b * sf + bf * Prow[u];
                Yrow[u] = yv;
                Prow[u] = yv;
            }
        }
    }
}

} // extern "C"
