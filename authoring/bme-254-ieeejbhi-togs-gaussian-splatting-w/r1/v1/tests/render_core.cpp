#include <cmath>
#include <cstdint>
#include <algorithm>

extern "C" {

void render_stack(
    const double* uv,      // [F, N, 2] (col, row)
    const double* axial,   // [F, N, 2, 2]
    const double* radial,  // [F, N, 2, 2]
    const double* alpha,   // [F, N]
    const int64_t* branch, // [N]
    const double* R,       // [B]
    const double* D,       // [F, 2] (col, row)
    int32_t F,
    int32_t N,
    int32_t B,
    int32_t H,
    double* out            // [F, H, H] (frame, row, col)
) {
    (void)B;
    const int32_t HH = H * H;
    for (int32_t f = 0; f < F; ++f) {
        double* frame = out + static_cast<int64_t>(f) * HH;
        for (int32_t p = 0; p < HH; ++p) {
            frame[p] = 1.0;
        }
        const double dx = D[f * 2 + 0];
        const double dy = D[f * 2 + 1];

        for (int32_t i = 0; i < N; ++i) {
            const double a_i = alpha[static_cast<int64_t>(f) * N + i];
            if (a_i == 0.0) {
                continue;
            }
            const int64_t b = branch[i];
            const double r2 = R[b] * R[b];

            const int64_t uv_off = (static_cast<int64_t>(f) * N + i) * 2;
            const double cx = uv[uv_off + 0] + dx;
            const double cy = uv[uv_off + 1] + dy;

            const int64_t cov_off = (static_cast<int64_t>(f) * N + i) * 4;
            const double s00 = axial[cov_off + 0] + r2 * radial[cov_off + 0];
            const double s01 = 0.5 * (axial[cov_off + 1] + axial[cov_off + 2])
                             + r2 * 0.5 * (radial[cov_off + 1] + radial[cov_off + 2]);
            const double s11 = axial[cov_off + 3] + r2 * radial[cov_off + 3];

            const double det = s00 * s11 - s01 * s01;
            if (!(det > 0.0)) {
                continue;
            }
            const double inv_det = 1.0 / det;

            const double rx = 5.0 * std::sqrt(s00) + 1e-6;
            const double ry = 5.0 * std::sqrt(s11) + 1e-6;

            int32_t c0 = static_cast<int32_t>(std::floor(cx - rx));
            int32_t c1 = static_cast<int32_t>(std::ceil(cx + rx));
            int32_t r0 = static_cast<int32_t>(std::floor(cy - ry));
            int32_t r1 = static_cast<int32_t>(std::ceil(cy + ry));

            if (c0 < 0) c0 = 0;
            if (c1 >= H) c1 = H - 1;
            if (r0 < 0) r0 = 0;
            if (r1 >= H) r1 = H - 1;
            if (c0 > c1 || r0 > r1) {
                continue;
            }

            for (int32_t row = r0; row <= r1; ++row) {
                const double hy = static_cast<double>(row) - cy;
                const double hy2_s00 = s00 * hy * hy;
                const double two_s01_hy = 2.0 * s01 * hy;
                double* row_ptr = frame + static_cast<int64_t>(row) * H;
                for (int32_t col = c0; col <= c1; ++col) {
                    const double hx = static_cast<double>(col) - cx;
                    const double q = (s11 * hx * hx - two_s01_hy * hx + hy2_s00) * inv_det;
                    if (q <= 25.0) {
                        const double cov = a_i * std::exp(-0.5 * q);
                        row_ptr[col] *= (1.0 - cov);
                    }
                }
            }
        }

        for (int32_t p = 0; p < HH; ++p) {
            frame[p] = 1.0 - frame[p];
        }
    }
}

}  // extern "C"
