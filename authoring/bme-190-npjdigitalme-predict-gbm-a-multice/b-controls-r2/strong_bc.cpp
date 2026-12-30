// Control 4 (strong-competent-baseline): brightness-constancy additive-warp C++ kernel.
#include <cmath>
#include <algorithm>

static inline int weights(double x, int n, double* w, double* dw) {
    x = std::clamp(x, 1.0, n - 2.0001);
    int a = int(x);
    double t = x - a, s = 1.0 - t;
    w[0] = s * s * s / 6.0;
    w[3] = t * t * t / 6.0;
    w[1] = (4.0 - 6.0 * t * t + 3.0 * t * t * t) / 6.0;
    w[2] = 1.0 - w[0] - w[1] - w[3];
    dw[0] = -0.5 * s * s;
    dw[3] = 0.5 * t * t;
    dw[1] = -2.0 * t + 1.5 * t * t;
    dw[2] = -dw[0] - dw[1] - dw[3];
    return a - 1;
}

static inline double sample_cubic(int ny, int nz, const double* coeff, const int* n,
                                  const double* p, double* grad) {
    double a[4], b[4], c[4], da[4], db[4], dc[4];
    int x = weights(p[0], n[0] + 12, a, da);
    int y = weights(p[1], ny, b, db);
    int z = weights(p[2], nz, c, dc);
    double v = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
    for (int j = 0; j < 4; j++) {
        double hh = 0.0, hy = 0.0, hz = 0.0;
        for (int k = 0; k < 4; k++) {
            const double* r = coeff + (((x + j) * ny + y + k) * nz + z);
            double ww = 0.0, dd = 0.0;
            for (int l = 0; l < 4; l++) {
                ww += r[l] * c[l];
                dd += r[l] * dc[l];
            }
            hh += ww * b[k];
            hy += ww * db[k];
            hz += dd * b[k];
        }
        v += a[j] * hh;
        gx += da[j] * hh;
        gy += a[j] * hy;
        gz += a[j] * hz;
    }
    grad[0] = gx;
    grad[1] = gy;
    grad[2] = gz;
    return v;
}

extern "C" double strong_bc_loss(
    int nx, int ny, int nz, int count, double scale,
    const double* h, const double* centre, const double* coeff,
    const int* indices, const double* data, const double* pose,
    const double* field, double* df, double* dp, double* pred) {
    int n[] = {nx, ny, nz};
    int N = nx * ny * nz;
    int stride[] = {ny * nz, nz, 1};
    double total = 0.0;
    for (int i = 0; i < count; i++) {
        const int* id = indices + i * 3;
        int l = id[0] * stride[0] + id[1] * nz + id[2];
        double B_l = field[5 * N + l];
        double g0 = field[0 * N + l];
        double g1 = field[1 * N + l];
        double g2 = field[2 * N + l];
        for (int m = 0; m < 2; m++) {
            int packet = 4 * m + id[2 - m] % 4;
            const double* r = pose + 13 * packet;
            double* dr = dp + 13 * packet;
            double sign = 1.0 - 2.0 * m;
            double u[3], p[3], q[3];
            for (int d = 0; d < 3; d++) u[d] = id[d] * h[d] - centre[d];
            // Classical additive warp: q = c + t + R(y-c) + s*B*e, p = q + g(y)
            for (int d = 0; d < 3; d++) {
                q[d] = centre[d] + r[d];
                for (int j = 0; j < 3; j++) q[d] += r[4 + d * 3 + j] * u[j];
            }
            q[0] += sign * B_l;
            p[0] = (q[0] + g0) / h[0] + 6.0;
            p[1] = (q[1] + g1) / h[1] + 6.0;
            p[2] = (q[2] + g2) / h[2] + 6.0;

            double grad[3];
            double intensity = sample_cubic(
                ny + 12, nz + 12, coeff + m * (nx + 12) * (ny + 12) * (nz + 12), n, p, grad);
            // Brightness constancy (omits 1 + s*D0B compression factor!)
            double bias = 1.0 + 0.04 * field[(3 + m) * N + l];
            double shutter = 1.0 + r[3];
            double gain = bias * shutter;
            pred[2 * i + m] = intensity * gain;
            double residual = intensity * gain - data[2 * i + m];
            double root = std::sqrt(1.0 + residual * residual / (scale * scale));
            total += scale * scale * (root - 1.0);
            double w = residual / root;
            df[(3 + m) * N + l] += 0.04 * intensity * w * shutter;
            dr[3] += w * intensity * bias;
            for (int d = 0; d < 3; d++) {
                double gd = grad[d] * gain * w / h[d];
                df[d * N + l] += gd;
                dr[d] += gd;
                for (int j = 0; j < 3; j++) dr[4 + 3 * d + j] += gd * u[j];
            }
            df[5 * N + l] += sign * grad[0] * gain * w / h[0];
        }
    }
    return total;
}
