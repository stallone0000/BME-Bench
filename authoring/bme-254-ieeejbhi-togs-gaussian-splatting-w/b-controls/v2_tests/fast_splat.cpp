#include <cmath>
#include <cstdint>
#include <algorithm>

extern "C" {

// Exact float64 Gaussian splatting per CONTRACT.md:
//   q = d^T inv(cov) d
//   coverage = opacity * exp(-0.5 * q)  for q <= 25.0, else 0.0
//   I[v, u] = 1.0 - prod_{i=0}^{N-1} (1.0 - coverage_i)  (in exact input order)
//
// Inputs:
//   center:  [F, N, 2]  (col u, row v)
//   cov:     [F, N, 2, 2]
//   opacity: [F, N]
//   out:     [F, H, H]  indexed [frame, row, col]
void splat_frames_f64(
    int F,
    int N,
    int H,
    const double* center,
    const double* cov,
    const double* opacity,
    double* out
) {
    const int HH = H * H;
    for (int f = 0; f < F; ++f) {
        double* frame_out = out + static_cast<size_t>(f) * HH;
        for (int p = 0; p < HH; ++p) {
            frame_out[p] = 1.0; // transmittance
        }

        const double* c_f = center + static_cast<size_t>(f) * N * 2;
        const double* v_f = cov + static_cast<size_t>(f) * N * 4;
        const double* o_f = opacity + static_cast<size_t>(f) * N;

        for (int i = 0; i < N; ++i) {
            const double alpha = o_f[i];
            if (alpha == 0.0) continue;

            const double cu = c_f[2 * i + 0];
            const double cv = c_f[2 * i + 1];

            const double s00 = v_f[4 * i + 0];
            const double s01 = v_f[4 * i + 1];
            const double s10 = v_f[4 * i + 2];
            const double s11 = v_f[4 * i + 3];
            const double off = 0.5 * (s01 + s10);
            const double det = s00 * s11 - off * off;
            if (!(det > 0.0)) continue;

            const double inv_det = 1.0 / det;
            const double i00 = s11 * inv_det;
            const double i01 = -off * inv_det;
            const double i11 = s00 * inv_det;

            // Exact support ellipse bound for q <= 25:
            // |du| <= sqrt(25 * s00), |dv| <= sqrt(25 * s11). Add +1 px safety margin.
            const double ru = std::sqrt(25.0 * std::max(s00, 0.0)) + 1.0;
            const double rv = std::sqrt(25.0 * std::max(s11, 0.0)) + 1.0;

            int u0 = static_cast<int>(std::floor(cu - ru));
            int u1 = static_cast<int>(std::ceil(cu + ru));
            int v0 = static_cast<int>(std::floor(cv - rv));
            int v1 = static_cast<int>(std::ceil(cv + rv));

            if (u0 < 0) u0 = 0;
            if (u1 >= H) u1 = H - 1;
            if (v0 < 0) v0 = 0;
            if (v1 >= H) v1 = H - 1;
            if (u0 > u1 || v0 > v1) continue;

            for (int v = v0; v <= v1; ++v) {
                const double dv = static_cast<double>(v) - cv;
                const double dv2_i11 = dv * dv * i11;
                const double two_dv_i01 = 2.0 * dv * i01;
                double* row_ptr = frame_out + v * H;
                for (int u = u0; u <= u1; ++u) {
                    const double du = static_cast<double>(u) - cu;
                    const double q = du * du * i00 + du * two_dv_i01 + dv2_i11;
                    if (q <= 25.0) {
                        const double w = alpha * std::exp(-0.5 * q);
                        row_ptr[u] *= (1.0 - w);
                    }
                }
            }
        }

        for (int p = 0; p < HH; ++p) {
            frame_out[p] = 1.0 - frame_out[p];
        }
    }
}

} // extern "C"
