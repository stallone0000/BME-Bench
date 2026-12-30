#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include "model.hpp"

// Independent backward-Euler DAE reference solver for the 15-state singular-mass system.
// Solves:
//   f[i](t, x, p) = 0                        for i = 0..3
//   x[i] - prev[i] - dt * f[i](t, x, p) = 0  for i = 4..14
namespace ref_dae {

constexpr int N = 15;

inline bool eval_res(double t, double dt, const Params &p, const double *prev,
                     const double *x, double *r) {
    if (!std::isfinite(x[0]) || x[0] >= -1e-7) return false;
    if (!std::isfinite(x[1])) return false;
    if (!std::isfinite(x[2]) || x[2] <= 1e-7) return false;
    if (!std::isfinite(x[3]) || x[3] <= 1e-7) return false;
    for (int i = 4; i < N; ++i) {
        if (!std::isfinite(x[i]) || x[i] <= 1e-7) return false;
    }
    double f[N], o[16];
    model(t, x, p, f, o);
    for (int i = 0; i < N; ++i) {
        if (!std::isfinite(f[i])) return false;
    }
    for (int i = 0; i < 4; ++i) r[i] = f[i];
    for (int i = 4; i < N; ++i) r[i] = (x[i] - prev[i]) - dt * f[i];
    return true;
}

inline double scaled_merit(const double *r, const double *scale) {
    double s = 0.0;
    for (int i = 0; i < N; ++i) {
        double v = r[i] / scale[i];
        s += v * v;
    }
    return 0.5 * s;
}

inline double max_abs_res(const double *r) {
    double m = 0.0;
    for (int i = 0; i < N; ++i) m = std::max(m, std::abs(r[i]));
    return m;
}

inline bool solve_linear(double A[N][N], const double b[N], double dx[N]) {
    double M[N][N + 1];
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) M[i][j] = A[i][j];
        M[i][N] = b[i];
    }
    for (int col = 0; col < N; ++col) {
        int piv = col;
        double best = std::abs(M[col][col]);
        for (int row = col + 1; row < N; ++row) {
            double v = std::abs(M[row][col]);
            if (v > best) {
                best = v;
                piv = row;
            }
        }
        if (!(best > 1e-18)) return false;
        if (piv != col) {
            for (int j = col; j <= N; ++j) std::swap(M[col][j], M[piv][j]);
        }
        double inv = 1.0 / M[col][col];
        for (int row = col + 1; row < N; ++row) {
            double factor = M[row][col] * inv;
            if (factor == 0.0) continue;
            for (int j = col + 1; j <= N; ++j) M[row][j] -= factor * M[col][j];
        }
    }
    for (int i = N - 1; i >= 0; --i) {
        double sum = M[i][N];
        for (int j = i + 1; j < N; ++j) sum -= M[i][j] * dx[j];
        dx[i] = sum / M[i][i];
        if (!std::isfinite(dx[i])) return false;
    }
    return true;
}

inline bool newton_solve(double t, double dt, const Params &p, const double *prev,
                         double *x, int max_iter = 70) {
    static const double scale[N] = {
        10.0, 100.0, 10.0, 100.0,
        0.1, 0.1, 0.1,
        10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0
    };
    double r[N], r_try[N], x_try[N], J[N][N], rhs[N], dx[N];
    if (!eval_res(t, dt, p, prev, x, r)) return false;

    double lm = 0.0;
    for (int iter = 0; iter < max_iter; ++iter) {
        if (max_abs_res(r) < 1e-11) return true;
        double phi0 = scaled_merit(r, scale);

        for (int j = 0; j < N; ++j) {
            double xj = x[j];
            double h = 1e-7 * std::max(1.0, std::abs(xj));
            x[j] = xj + h;
            bool ok = eval_res(t, dt, p, prev, x, r_try);
            if (!ok) {
                h = -h;
                x[j] = xj + h;
                ok = eval_res(t, dt, p, prev, x, r_try);
            }
            x[j] = xj;
            if (!ok) return false;
            for (int i = 0; i < N; ++i) J[i][j] = (r_try[i] - r[i]) / h;
        }

        bool solved = false;
        if (lm == 0.0) {
            for (int i = 0; i < N; ++i) rhs[i] = -r[i];
            solved = solve_linear(J, rhs, dx);
        }
        if (!solved) {
            double JTJ[N][N], g[N];
            double damp = std::max(lm, 1e-8);
            for (int i = 0; i < N; ++i) {
                double gi = 0.0;
                for (int k = 0; k < N; ++k) gi -= (J[k][i] / scale[k]) * (r[k] / scale[k]);
                g[i] = gi;
                for (int j = 0; j < N; ++j) {
                    double s = 0.0;
                    for (int k = 0; k < N; ++k) s += (J[k][i] / scale[k]) * (J[k][j] / scale[k]);
                    JTJ[i][j] = s;
                }
                JTJ[i][i] += damp * (1.0 + JTJ[i][i]);
            }
            if (!solve_linear(JTJ, g, dx)) return false;
        }

        double max_rel = 0.0;
        for (int i = 0; i < 4; ++i) max_rel = std::max(max_rel, std::abs(dx[i]) / 2.0);
        for (int i = 4; i < 7; ++i) max_rel = std::max(max_rel, std::abs(dx[i]) / 0.5);
        for (int i = 7; i < N; ++i) {
            max_rel = std::max(max_rel, std::abs(dx[i]) / std::max(10.0, 0.5 * std::abs(x[i])));
        }
        double alpha = (max_rel > 1.0) ? (1.0 / max_rel) : 1.0;

        bool accepted = false;
        for (int ls = 0; ls < 20; ++ls) {
            for (int i = 0; i < N; ++i) x_try[i] = x[i] + alpha * dx[i];
            if (eval_res(t, dt, p, prev, x_try, r_try)) {
                double phi1 = scaled_merit(r_try, scale);
                if (phi1 < (1.0 - 1e-4 * alpha) * phi0 || max_abs_res(r_try) < 1e-11) {
                    std::copy_n(x_try, N, x);
                    std::copy_n(r_try, N, r);
                    accepted = true;
                    lm = 0.0;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            lm = (lm == 0.0) ? 1e-6 : lm * 10.0;
            if (lm > 1e7) return false;
        }
    }
    return max_abs_res(r) < 1e-9;
}

}  // namespace ref_dae

static bool advance(double t, double dt, const Params &p,
                    const double *prev, double *x) {
    if (!std::isfinite(t) || !std::isfinite(dt) || dt <= 0.0) return false;
    std::copy_n(prev, 15, x);
    if (ref_dae::newton_solve(t, dt, p, prev, x, 70)) return true;

    // Exact-endpoint homotopy on dt keeping prev fixed:
    // final stage solves R(t, dt, prev, x) = 0 identically.
    for (int stages : {4, 12}) {
        std::copy_n(prev, 15, x);
        bool ok = true;
        for (int s = 1; s <= stages; ++s) {
            double frac = static_cast<double>(s) / stages;
            if (!ref_dae::newton_solve(t, dt * frac, p, prev, x, 70)) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

// Helper symbol for verifier residual checking on candidate trajectories
extern "C" int check_step_residual(const double *q, double t, double dt,
                                   const double *prev, const double *x,
                                   double *res_out) {
    Params p;
    static_assert(sizeof(p) == NP * sizeof(double));
    std::memcpy(&p, q, sizeof(p));
    return ref_dae::eval_res(t, dt, p, prev, x, res_out) ? 1 : 0;
}
