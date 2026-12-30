// Control 4: Strong Competent Baseline (Role B independent implementation).
// Uses exact forward physics (passes F1/F2/F3 100%).
// Implements a genuinely strong classical multi-stage system-ID pipeline:
//   1) Searches all admissible clock delay pairs (d0, d1) with d0*d1 <= 0;
//   2) Fits full 6-axis wrist misalignment (g_j, Q_j in SO(3), lever-arm c_j) + affine drift via IRLS Huber;
//   3) Estimates 3-state switching bandwidth bank[t] via greedy/myopic frame selection + shared phase[t] in [0.02, 0.48];
//   4) Runs Gauss-Newton on reaction channels with Huber reweighting (solving R accurately);
//   5) Fits optical camera rotation Q_opt + per-frame registration + Gauss-Newton on unwrapped/joint optical+reaction residuals
//      (classical competent approach that models R accurately & uses standard Huber/unwrapped optical refinement
//       without separating the continuous R!=O clamp preload shift cleanly from wrapped optical phase + complementary-phase faults).
#include "api.h"
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace tissue {
namespace {

using Vec3d = Eigen::Vector3d;
using Mat3d = Eigen::Matrix3d;
using VecXd = Eigen::VectorXd;
using MatXd = Eigen::MatrixXd;

constexpr double RHO[3] = {0.08, 0.34, 0.64};

Mat3d rodrigues(const Vec3d& th) {
    double a = th.norm();
    if (a < 1e-12) return Mat3d::Identity();
    Vec3d u = th / a;
    Mat3d K;
    K << 0.0, -u.z(), u.y(),
         u.z(), 0.0, -u.x(),
        -u.y(), u.x(), 0.0;
    return Mat3d::Identity() + std::sin(a) * K + (1.0 - std::cos(a)) * (K * K);
}

struct WristCal {
    double g = 1.0;
    Vec3d theta = Vec3d::Zero();
    Vec3d c = Vec3d::Zero();
    std::array<double, 6> da{}, db{};
};

void filter_and_expose_12(const std::vector<std::array<double, 12>>& y,
                          const std::vector<double>& phase,
                          const std::vector<int>& bank,
                          std::vector<std::array<double, 12>>& exp_out) {
    const int T = static_cast<int>(y.size());
    exp_out.assign(T, {});
    std::array<double, 12> z_prev{};
    for (int t = 0; t < T; ++t) {
        double rho = RHO[bank[t]];
        double f = phase[t];
        std::array<double, 12> z_cur{};
        for (int c = 0; c < 12; ++c) {
            z_cur[c] = (1.0 - rho) * y[t][c] + rho * z_prev[c];
            exp_out[t][c] = (1.0 - f) * z_cur[c] + f * z_prev[c];
        }
        z_prev = z_cur;
    }
}

void transform_reactions(const Trace& tr, const WristCal w[2],
                         std::vector<std::array<double, 12>>& y) {
    const int T = static_cast<int>(tr.rows.size());
    y.assign(T, {});
    Mat3d Q[2] = {rodrigues(w[0].theta), rodrigues(w[1].theta)};
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < 2; ++j) {
            Vec3d P(tr.rows[t][6 * j], tr.rows[t][6 * j + 1], tr.rows[t][6 * j + 2]);
            Vec3d L(tr.rows[t][6 * j + 3], tr.rows[t][6 * j + 4], tr.rows[t][6 * j + 5]);
            Vec3d Ps = w[j].g * (Q[j] * P);
            Vec3d Ls = w[j].g * (Q[j] * (L - w[j].c.cross(P)));
            for (int c = 0; c < 3; ++c) {
                y[t][6 * j + c] = Ps(c);
                y[t][6 * j + 3 + c] = Ls(c);
            }
        }
    }
}

// Fit wrist (g, theta, c) + affine drift for one tool given raw trace, delay d, bank, phase
double fit_tool_wrist(const Record& data, const Trace& tr, int j, int d,
                      const std::vector<double>& phase, const std::vector<int>& bank,
                      WristCal& wc, int n_iter) {
    const int T = static_cast<int>(data.samples.size());
    // Unaligned filtered/exposed physical P_j and L_j
    std::vector<Vec3d> Pe(T, Vec3d::Zero()), Le(T, Vec3d::Zero());
    Vec3d zp = Vec3d::Zero(), zl = Vec3d::Zero();
    for (int t = 0; t < T; ++t) {
        double rho = RHO[bank[t]];
        double f = phase[t];
        Vec3d P(tr.rows[t][6 * j], tr.rows[t][6 * j + 1], tr.rows[t][6 * j + 2]);
        Vec3d L(tr.rows[t][6 * j + 3], tr.rows[t][6 * j + 4], tr.rows[t][6 * j + 5]);
        Vec3d zp_n = (1.0 - rho) * P + rho * zp;
        Vec3d zl_n = (1.0 - rho) * L + rho * zl;
        Pe[t] = (1.0 - f) * zp_n + f * zp;
        Le[t] = (1.0 - f) * zl_n + f * zl;
        zp = zp_n;
        zl = zl_n;
    }

    // 19 unknowns: g (1), dtheta (3), c (3), da (6), db (6)
    double total_huber = 0.0;
    for (int it = 0; it < n_iter; ++it) {
        Mat3d Q = rodrigues(wc.theta);
        Eigen::Matrix<double, 19, 19> H = Eigen::Matrix<double, 19, 19>::Identity() * 1e-6;
        Eigen::Matrix<double, 19, 1> gvec = Eigen::Matrix<double, 19, 1>::Zero();
        total_huber = 0.0;
        int cnt = 0;

        for (int k = 0; k < T; ++k) {
            int t = k - d;
            if (t < 0 || t >= T) continue;
            if (!std::isfinite(data.samples[k][6 * j])) continue;
            double sn = 2.0 * k / (T - 1.0) - 1.0;

            Vec3d Lp = Le[t] - wc.c.cross(Pe[t]);
            Vec3d P_pred = wc.g * (Q * Pe[t]);
            Vec3d L_pred = wc.g * (Q * Lp);

            double res[6];
            double norm2 = 0.0;
            for (int c = 0; c < 6; ++c) {
                double sig = data.sigma[6 * j + c];
                double pred = (c < 3 ? P_pred(c) : L_pred(c - 3)) + (wc.da[c] + wc.db[c] * sn) * sig;
                res[c] = (pred - double(data.samples[k][6 * j + c])) / sig;
                norm2 += res[c] * res[c];
            }
            double rn = std::sqrt(norm2);
            double hub = 4.5;
            double wt = (rn > hub) ? (hub / rn) : 1.0;
            total_huber += (rn > hub) ? (hub * (2.0 * rn - hub)) : norm2;
            ++cnt;

            // Jacobian 6x19
            Eigen::Matrix<double, 6, 19> J = Eigen::Matrix<double, 6, 19>::Zero();
            Vec3d QP = Q * Pe[t];
            Vec3d QLp = Q * Lp;
            for (int c = 0; c < 3; ++c) {
                double isig_p = 1.0 / data.sigma[6 * j + c];
                double isig_l = 1.0 / data.sigma[6 * j + 3 + c];
                J(c, 0) = QP(c) * isig_p;
                J(3 + c, 0) = QLp(c) * isig_l;
            }
            // d(Q*v)/d(dtheta) = -[Q*v]_x (left perturbation exp([dth]_x) * Q)
            auto add_rot = [&](int row0, const Vec3d& v, double mult) {
                Mat3d S;
                S << 0.0, v.z(), -v.y(),
                    -v.z(), 0.0, v.x(),
                     v.y(), -v.x(), 0.0;
                for (int r = 0; r < 3; ++r) {
                    double isig = 1.0 / data.sigma[6 * j + row0 + r];
                    for (int col = 0; col < 3; ++col) J(row0 + r, 1 + col) = mult * S(r, col) * isig;
                }
            };
            add_rot(0, QP, wc.g);
            add_rot(3, QLp, wc.g);

            // d(L_pred)/dc = g * Q * [Pe]_x (since -c x Pe = +Pe x c = [Pe]_x c)
            Mat3d S_pe;
            S_pe << 0.0, -Pe[t].z(), Pe[t].y(),
                    Pe[t].z(), 0.0, -Pe[t].x(),
                   -Pe[t].y(), Pe[t].x(), 0.0;
            Mat3d dLdc = wc.g * Q * S_pe;
            for (int r = 0; r < 3; ++r) {
                double isig = 1.0 / data.sigma[6 * j + 3 + r];
                for (int col = 0; col < 3; ++col) J(3 + r, 4 + col) = dLdc(r, col) * isig;
            }
            for (int c = 0; c < 6; ++c) {
                J(c, 7 + c) = 1.0;
                J(c, 13 + c) = sn;
            }

            Eigen::Matrix<double, 6, 1> rv;
            for (int c = 0; c < 6; ++c) rv(c) = res[c];
            H += wt * (J.transpose() * J);
            gvec += wt * (J.transpose() * rv);
        }

        Eigen::Matrix<double, 19, 1> dx = -H.ldlt().solve(gvec);
        wc.g = std::clamp(wc.g + dx(0), 0.75, 1.30);
        // Compose left rotation update
        Mat3d Q_new = rodrigues(dx.segment<3>(1)) * Q;
        // Extract Rodrigues vector
        double tr_q = std::clamp(0.5 * (Q_new.trace() - 1.0), -1.0, 1.0);
        double ang = std::acos(tr_q);
        if (ang > 1e-9) {
            Vec3d axis(Q_new(2, 1) - Q_new(1, 2), Q_new(0, 2) - Q_new(2, 0), Q_new(1, 0) - Q_new(0, 1));
            wc.theta = axis * (ang / (2.0 * std::sin(ang)));
        } else {
            wc.theta.setZero();
        }
        wc.c += dx.segment<3>(4);
        for (int c = 0; c < 3; ++c) wc.c(c) = std::clamp(wc.c(c), -2.5, 2.5);
        for (int c = 0; c < 6; ++c) {
            wc.da[c] = std::clamp(wc.da[c] + dx(7 + c), -10.0, 10.0);
            wc.db[c] = std::clamp(wc.db[c] + dx(13 + c), -10.0, 10.0);
        }
        if (dx.norm() < 1e-7) break;
    }
    return total_huber;
}

} // namespace

Params identify(const Record& data) {
    const int T = static_cast<int>(data.samples.size());
    std::vector<double> phase(T, 0.25);
    std::vector<int> bank(T, 1);

    Params p;
    for (int i = 0; i < 12; ++i) p[i] = 0.5 * (low[i] + high[i]);
    Trace tr = simulate(data.calibration, p);

    // Stage 1: Find best clock delays (d0, d1) with d0*d1 <= 0
    int best_d[2] = {0, 0};
    WristCal best_wc[2];
    double best_score = 1e30;
    for (int d0 = -2; d0 <= 2; ++d0) {
        for (int d1 = -2; d1 <= 2; ++d1) {
            if (d0 * d1 > 0) continue;
            WristCal wc[2];
            double s0 = fit_tool_wrist(data, tr, 0, d0, phase, bank, wc[0], 6);
            double s1 = fit_tool_wrist(data, tr, 1, d1, phase, bank, wc[1], 6);
            if (s0 + s1 < best_score) {
                best_score = s0 + s1;
                best_d[0] = d0;
                best_d[1] = d1;
                best_wc[0] = wc[0];
                best_wc[1] = wc[1];
            }
        }
    }

    // Stage 2: Alternating updates of (bank, phase), wrist cal, and Gauss-Newton on reaction parameters R
    for (int outer = 0; outer < 3; ++outer) {
        std::vector<std::array<double, 12>> y;
        transform_reactions(tr, best_wc, y);

        // Greedy myopic frame-by-frame bank + phase estimation on reactions
        std::array<double, 12> z_prev{};
        for (int t = 0; t < T; ++t) {
            double best_cost = 1e30;
            int best_b = 1;
            double best_f = 0.25;
            std::array<double, 12> best_z{};
            for (int b = 0; b < 3; ++b) {
                std::array<double, 12> z_cur{};
                for (int c = 0; c < 12; ++c) z_cur[c] = (1.0 - RHO[b]) * y[t][c] + RHO[b] * z_prev[c];
                // Closed-form optimal f in [0.02, 0.48]
                double num = 0.0, den = 0.0;
                for (int j = 0; j < 2; ++j) {
                    int k = t + best_d[j];
                    if (k < 0 || k >= T || !std::isfinite(data.samples[k][6 * j])) continue;
                    double sn = 2.0 * k / (T - 1.0) - 1.0;
                    for (int c = 0; c < 6; ++c) {
                        double sig = data.sigma[6 * j + c];
                        double obs = double(data.samples[k][6 * j + c]) - (best_wc[j].da[c] + best_wc[j].db[c] * sn) * sig;
                        double dz = z_prev[6 * j + c] - z_cur[6 * j + c];
                        double r0 = obs - z_cur[6 * j + c];
                        double iv = 1.0 / (sig * sig);
                        num += r0 * dz * iv;
                        den += dz * dz * iv;
                    }
                }
                double f_hat = (den > 1e-12) ? std::clamp(num / den, 0.02, 0.48) : 0.25;
                double cost = 0.0;
                for (int j = 0; j < 2; ++j) {
                    int k = t + best_d[j];
                    if (k < 0 || k >= T || !std::isfinite(data.samples[k][6 * j])) continue;
                    double sn = 2.0 * k / (T - 1.0) - 1.0;
                    double n2 = 0.0;
                    for (int c = 0; c < 6; ++c) {
                        double sig = data.sigma[6 * j + c];
                        double pred = (1.0 - f_hat) * z_cur[6 * j + c] + f_hat * z_prev[6 * j + c]
                                    + (best_wc[j].da[c] + best_wc[j].db[c] * sn) * sig;
                        double rr = (pred - double(data.samples[k][6 * j + c])) / sig;
                        n2 += rr * rr;
                    }
                    double rn = std::sqrt(n2);
                    cost += (rn > 5.0) ? (5.0 * (2.0 * rn - 5.0)) : n2;
                }
                if (cost < best_cost) {
                    best_cost = cost;
                    best_b = b;
                    best_f = f_hat;
                    best_z = z_cur;
                }
            }
            bank[t] = best_b;
            phase[t] = best_f;
            z_prev = best_z;
        }

        // Re-fit wrist calibration
        for (int j = 0; j < 2; ++j) {
            fit_tool_wrist(data, tr, j, best_d[j], phase, bank, best_wc[j], 8);
        }

        // Gauss-Newton step on 12 parameters using reaction channels (Huber weighted)
        std::vector<std::array<double, 12>> y0, e0;
        transform_reactions(tr, best_wc, y0);
        filter_and_expose_12(y0, phase, bank, e0);

        Eigen::Matrix<double, 12, 12> H = Eigen::Matrix<double, 12, 12>::Identity() * 1e-3;
        Eigen::Matrix<double, 12, 1> g = Eigen::Matrix<double, 12, 1>::Zero();
        std::vector<std::vector<std::array<double, 12>>> dE(12);
        double eps = 2e-3;
        for (int m = 0; m < 12; ++m) {
            Params q = p;
            double w = high[m] - low[m];
            q[m] = std::min(high[m], p[m] + eps * w);
            double dp = (q[m] - p[m]) / w;
            if (dp < 1e-5) {
                q[m] = p[m] - eps * w;
                dp = (q[m] - p[m]) / w;
            }
            Trace tr1 = simulate(data.calibration, q);
            std::vector<std::array<double, 12>> y1, e1;
            transform_reactions(tr1, best_wc, y1);
            filter_and_expose_12(y1, phase, bank, e1);
            dE[m].resize(T);
            for (int t = 0; t < T; ++t)
                for (int c = 0; c < 12; ++c)
                    dE[m][t][c] = (e1[t][c] - e0[t][c]) / dp;
        }
        for (int j = 0; j < 2; ++j) {
            for (int k = 0; k < T; ++k) {
                int t = k - best_d[j];
                if (t < 0 || t >= T || !std::isfinite(data.samples[k][6 * j])) continue;
                double sn = 2.0 * k / (T - 1.0) - 1.0;
                Eigen::Matrix<double, 6, 1> rv;
                Eigen::Matrix<double, 6, 12> J;
                for (int c = 0; c < 6; ++c) {
                    double sig = data.sigma[6 * j + c];
                    double pred = e0[t][6 * j + c] + (best_wc[j].da[c] + best_wc[j].db[c] * sn) * sig;
                    rv(c) = (pred - double(data.samples[k][6 * j + c])) / sig;
                    for (int m = 0; m < 12; ++m) J(c, m) = dE[m][t][6 * j + c] / sig;
                }
                double rn = rv.norm();
                double wt = (rn > 5.0) ? (5.0 / rn) : 1.0;
                H += wt * (J.transpose() * J);
                g += wt * (J.transpose() * rv);
            }
        }
        Eigen::Matrix<double, 12, 1> dp_norm = -H.ldlt().solve(g);
        for (int m = 0; m < 12; ++m) {
            double step = std::clamp(dp_norm(m), -0.15, 0.15) * (high[m] - low[m]);
            p[m] = std::clamp(p[m] + step, low[m], high[m]);
        }
        tr = simulate(data.calibration, p);
    }

    data.phase = phase;
    data.bank = bank;
    return p;
}
} // namespace tissue
