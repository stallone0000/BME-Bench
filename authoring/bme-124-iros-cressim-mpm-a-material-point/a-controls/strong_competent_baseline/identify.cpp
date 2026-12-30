#include "api.h"
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace tissue {
namespace {
constexpr int P_DIM = 12;
constexpr int R_DIM = 12;
constexpr int W_DIM = 14; // per tool: g, dtheta(3), c(3)
constexpr int D_DIM = 24; // 12 channels * (offset, slope)
constexpr int RX_VARS = P_DIM + W_DIM + D_DIM; // 50
constexpr int OP_VARS = P_DIM + 3; // 12 params + 3 camera rotation

using Rows = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using E3 = Eigen::Vector3d;
using M3 = Eigen::Matrix3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Vec12 = Eigen::Matrix<double, 12, 1>;
using Drift = Eigen::Matrix<double, 12, 2>;
using VecP = Eigen::Matrix<double, P_DIM, 1>;

Params decode(const VecP& x) {
    Params p{};
    for (int j = 0; j < P_DIM; ++j)
        p[j] = low[j] + (high[j] - low[j]) * std::clamp(x[j], 0.0, 1.0);
    return p;
}

M3 skew(const E3& w) {
    M3 m;
    m << 0, -w.z(), w.y(),
         w.z(), 0, -w.x(),
        -w.y(), w.x(), 0;
    return m;
}

M3 expSO3(const E3& w) {
    double th = w.norm();
    if (th < 1e-12) return M3::Identity() + skew(w);
    M3 K = skew(w / th);
    return M3::Identity() + std::sin(th) * K + (1.0 - std::cos(th)) * (K * K);
}

E3 logSO3(const M3& R) {
    double tr = std::clamp(0.5 * (R.trace() - 1.0), -1.0, 1.0);
    double th = std::acos(tr);
    E3 v(R(2,1) - R(1,2), R(0,2) - R(2,0), R(1,0) - R(0,1));
    if (th < 1e-8) return 0.5 * v;
    return (0.5 * th / std::sin(th)) * v;
}

struct Wrist {
    double g[2]{1.0, 1.0};
    M3 Q[2]{M3::Identity(), M3::Identity()};
    E3 c[2]{E3::Zero(), E3::Zero()};

    Vec12 apply(const Eigen::Ref<const Vec12>& raw) const {
        Vec12 out;
        for (int j = 0; j < 2; ++j) {
            E3 P = raw.segment<3>(6*j);
            E3 L = raw.segment<3>(6*j + 3);
            out.segment<3>(6*j) = g[j] * (Q[j] * P);
            out.segment<3>(6*j + 3) = g[j] * (Q[j] * (L - c[j].cross(P)));
        }
        return out;
    }

    Rows transformScaled(const Rows& physRaw, const std::vector<float>& sigma) const {
        int T = int(physRaw.rows());
        Rows out(T, R_DIM);
        for (int t = 0; t < T; ++t) {
            Vec12 v = apply(physRaw.row(t).head<R_DIM>().transpose());
            for (int k = 0; k < R_DIM; ++k) out(t, k) = v[k] / sigma[k];
        }
        return out;
    }
};

struct Reading {
    bool present = false;
    double time = 0.0;
    Vec6 value = Vec6::Zero();
};

struct MarkerObs {
    int channel;
    E3 value;
};

struct Obs {
    const Record& rec;
    int T;
    int delays[2]{0, 0};
    std::vector<std::array<Reading, 2>> tools;
    std::vector<std::vector<MarkerObs>> optical;
    E3 period = E3::Constant(1.0);

    explicit Obs(const Record& input)
        : rec(input), T(int(input.calibration.frames.size())), tools(T), optical(T) {
        for (int t = 0; t < T; ++t) {
            for (int c = R_DIM; c + 2 < int(input.sigma.size()); c += 3) {
                if (!std::isfinite(input.samples[t][c])) continue;
                MarkerObs m{c, {}};
                for (int i = 0; i < 3; ++i)
                    m.value[i] = double(input.samples[t][c + i]) / input.sigma[c + i];
                optical[t].push_back(m);
            }
        }
        if (input.sigma.size() >= R_DIM + 3) {
            for (int i = 0; i < 3; ++i) period[i] = 0.008 / input.sigma[R_DIM + i];
        }
    }

    void setDelays(int d0, int d1) {
        delays[0] = d0;
        delays[1] = d1;
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < 2; ++j) {
                tools[t][j] = Reading{};
                int k = t + delays[j];
                if (k < 0 || k >= T || !std::isfinite(rec.samples[k][6*j])) continue;
                tools[t][j].present = true;
                tools[t][j].time = T > 1 ? 2.0 * k / (T - 1) - 1.0 : 0.0;
                for (int c = 0; c < 6; ++c)
                    tools[t][j].value[c] = double(rec.samples[k][6*j + c]) / rec.sigma[6*j + c];
            }
        }
    }

    Rows simRaw(const VecP& x) const {
        Trace tr = simulate(rec.calibration, decode(x));
        Rows rows(T, int(rec.sigma.size()));
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < rows.cols(); ++c)
                rows(t, c) = double(tr.rows[t][c]);
        return rows;
    }
};

constexpr double RHO[3] = {0.08, 0.34, 0.64};

double wrap1(double v, double P) {
    return v - P * std::floor(v / P + 0.5);
}

E3 wrap3(E3 v, const E3& P) {
    for (int i = 0; i < 3; ++i) v[i] = wrap1(v[i], P[i]);
    return v;
}

void removeDrift(const std::vector<E3>& y, const std::vector<double>& u,
                 const std::vector<double>& w, std::vector<E3>& out,
                 E3& aOut, E3& bOut) {
    double s0 = 1e-12, s1 = 0, s2 = 1e-12;
    E3 y0 = E3::Zero(), y1 = E3::Zero();
    for (size_t i = 0; i < y.size(); ++i) {
        s0 += w[i]; s1 += w[i] * u[i]; s2 += w[i] * u[i] * u[i];
        y0 += w[i] * y[i]; y1 += w[i] * u[i] * y[i];
    }
    double det = std::max(1e-12, s0 * s2 - s1 * s1);
    aOut = (s2 * y0 - s1 * y1) / det;
    bOut = (s0 * y1 - s1 * y0) / det;
    out.resize(y.size());
    for (size_t i = 0; i < y.size(); ++i)
        out[i] = y[i] - aOut - u[i] * bOut;
}

struct ToolInit {
    bool valid = false;
    double cost = 1e100;
    double g = 1.0;
    M3 Q = M3::Identity();
    E3 c = E3::Zero();
    Eigen::Matrix<double, 6, 2> drift = Eigen::Matrix<double, 6, 2>::Zero();
};

ToolInit fitToolInit(const Obs& obs, const Rows& physRaw, int j, int d) {
    ToolInit res;
    int T = obs.T;
    for (int k = 0; k < T; ++k) {
        int t = k - d;
        if ((t < 0 || t >= T) && std::isfinite(obs.rec.samples[k][6*j])) return res;
    }
    std::vector<E3> Psim, Lsim, Pmeas, Lmeas;
    std::vector<double> ut;
    E3 zP = E3::Zero(), zL = E3::Zero();
    for (int t = 0; t < T; ++t) {
        E3 rawP = physRaw.block<1,3>(t, 6*j).transpose();
        E3 rawL = physRaw.block<1,3>(t, 6*j + 3).transpose();
        E3 newP = 0.66 * rawP + 0.34 * zP;
        E3 newL = 0.66 * rawL + 0.34 * zL;
        E3 expP = 0.75 * newP + 0.25 * zP;
        E3 expL = 0.75 * newL + 0.25 * zL;
        zP = newP; zL = newL;
        int k = t + d;
        if (k >= 0 && k < T && std::isfinite(obs.rec.samples[k][6*j])) {
            Psim.push_back(expP);
            Lsim.push_back(expL);
            Pmeas.emplace_back(obs.rec.samples[k][6*j], obs.rec.samples[k][6*j+1], obs.rec.samples[k][6*j+2]);
            Lmeas.emplace_back(obs.rec.samples[k][6*j+3], obs.rec.samples[k][6*j+4], obs.rec.samples[k][6*j+5]);
            ut.push_back(T > 1 ? 2.0 * k / (T - 1) - 1.0 : 0.0);
        }
    }
    if (Psim.size() < 12) return res;
    int N = int(Psim.size());
    std::vector<double> w(N, 1.0);
    double sigP = obs.rec.sigma[6*j], sigL = obs.rec.sigma[6*j + 3];
    double g = 1.0;
    M3 Q = M3::Identity();
    E3 c = E3::Zero();
    E3 aP, bP, aL, bL;

    for (int it = 0; it < 8; ++it) {
        std::vector<E3> Ps_d, Pm_d, Lm_d;
        E3 tmpA, tmpB;
        removeDrift(Psim, ut, w, Ps_d, tmpA, tmpB);
        removeDrift(Pmeas, ut, w, Pm_d, aP, bP);
        M3 C = M3::Zero();
        double denom = 1e-12;
        for (int i = 0; i < N; ++i) {
            C.noalias() += w[i] * Pm_d[i] * Ps_d[i].transpose();
            denom += w[i] * Ps_d[i].squaredNorm();
        }
        Eigen::JacobiSVD<M3> svd(C, Eigen::ComputeFullU | Eigen::ComputeFullV);
        M3 U = svd.matrixU(), Vm = svd.matrixV();
        M3 S = M3::Identity();
        if ((U * Vm.transpose()).determinant() < 0) S(2, 2) = -1.0;
        Q = U * S * Vm.transpose();
        double numer = 0.0;
        for (int i = 0; i < N; ++i) numer += w[i] * Pm_d[i].dot(Q * Ps_d[i]);
        g = std::clamp(numer / denom, 0.78, 1.26);

        std::vector<E3> Ldiff(N);
        for (int i = 0; i < N; ++i) Ldiff[i] = (Q.transpose() * Lmeas[i]) / g - Lsim[i];
        removeDrift(Ldiff, ut, w, Lm_d, tmpA, tmpB);
        M3 Hc = M3::Identity() * 1e-6;
        E3 gc = E3::Zero();
        for (int i = 0; i < N; ++i) {
            M3 Px = skew(Ps_d[i]);
            Hc.noalias() += w[i] * Px.transpose() * Px;
            gc.noalias() += w[i] * Px.transpose() * Lm_d[i];
        }
        c = Hc.ldlt().solve(gc);
        for (int a = 0; a < 3; ++a) c[a] = std::clamp(c[a], -2.5, 2.5);

        std::vector<E3> rP(N), rL(N), dummy;
        for (int i = 0; i < N; ++i) {
            rP[i] = Pmeas[i] - g * (Q * Psim[i]);
            rL[i] = Lmeas[i] - g * (Q * (Lsim[i] - c.cross(Psim[i])));
        }
        removeDrift(rP, ut, w, dummy, aP, bP);
        removeDrift(rL, ut, w, dummy, aL, bL);

        double scale = it < 3 ? 600.0 : 250.0;
        for (int i = 0; i < N; ++i) {
            E3 eP = (rP[i] - aP - ut[i] * bP) / sigP;
            E3 eL = (rL[i] - aL - ut[i] * bL) / sigL;
            double q = (eP.squaredNorm() + eL.squaredNorm()) / (6.0 * scale * scale);
            w[i] = 1.0 / (1.0 + q);
        }
    }

    double cost = 0.0;
    for (int i = 0; i < N; ++i) {
        E3 eP = (Pmeas[i] - g * (Q * Psim[i]) - aP - ut[i] * bP) / sigP;
        E3 eL = (Lmeas[i] - g * (Q * (Lsim[i] - c.cross(Psim[i]))) - aL - ut[i] * bL) / sigL;
        cost += std::log1p((eP.squaredNorm() + eL.squaredNorm()) / (6.0 * 250.0 * 250.0));
    }
    res.valid = true;
    res.cost = cost / N;
    res.g = g;
    res.Q = Q;
    res.c = c;
    for (int a = 0; a < 3; ++a) {
        res.drift(a, 0) = std::clamp(aP[a] / sigP, -7.0, 7.0);
        res.drift(a, 1) = std::clamp(bP[a] / sigP, -6.0, 6.0);
        res.drift(3 + a, 0) = std::clamp(aL[a] / sigL, -7.0, 7.0);
        res.drift(3 + a, 1) = std::clamp(bL[a] / sigL, -6.0, 6.0);
    }
    return res;
}

struct Exposure {
    double phase = 0.25;
    double gain = 1.0;
    double cost = 1e100;
    int bad = -1;
};

Exposure fitExposure(const std::array<Reading, 2>& readings, const Drift& drift,
                     const Vec12& filtered, const Vec12& previous, double scale,
                     double fixedPhase = -1.0) {
    const double goodW = 1.0 / (scale * scale);
    const double badW = 1.0 / (scale * scale + 144.0);
    constexpr double gMean = 0.983;
    constexpr double gPrior = 1.0 / (0.0075 * 0.0075);
    const double badPen = 6.0 * std::log(goodW / badW) + 2.8;
    const Vec12 slope = previous - filtered;
    auto estPhase = [&](double num, double den) {
        if (fixedPhase >= 0.0) return fixedPhase;
        return den > 1e-12 ? std::clamp(num / den, 0.02, 0.48) : 0.25;
    };
    Vec6 res[2];
    double aa[2]{}, ab[2]{}, bb[2]{};
    for (int j = 0; j < 2; ++j) {
        if (!readings[j].present) continue;
        res[j] = readings[j].value - drift.block<6,1>(6*j, 0)
               - readings[j].time * drift.block<6,1>(6*j, 1)
               - filtered.segment<6>(6*j);
        Vec6 v = slope.segment<6>(6*j);
        aa[j] = v.squaredNorm();
        ab[j] = v.dot(res[j]);
        bb[j] = res[j].squaredNorm();
    }
    Exposure best;
    best.phase = estPhase(ab[0] + ab[1], aa[0] + aa[1]);
    best.cost = goodW * std::max(0.0, bb[0] + bb[1]
              + best.phase * (best.phase * (aa[0] + aa[1]) - 2.0 * (ab[0] + ab[1])));
    if (!readings[0].present || !readings[1].present) return best;

    for (int bad = 0; bad < 2; ++bad) {
        int good = 1 - bad;
        Vec6 v = slope.segment<6>(6*bad);
        Vec6 base = filtered.segment<6>(6*bad) + 0.5 * v;
        Vec6 target = res[bad] + filtered.segment<6>(6*bad);
        double ph = estPhase(ab[good], aa[good]);
        double gn = gMean;
        for (int it = 0; it < (fixedPhase < 0.0 ? 4 : 1); ++it) {
            Vec6 sig = base - ph * v;
            gn = std::clamp((badW * sig.dot(target) + gPrior * gMean)
                          / (badW * sig.squaredNorm() + gPrior), 0.970, 0.996);
            Vec6 mis = target - gn * base;
            ph = estPhase(goodW * ab[good] - badW * gn * v.dot(mis),
                          goodW * aa[good] + badW * gn * gn * aa[bad]);
        }
        Vec6 mis = target - gn * (base - ph * v);
        double c = goodW * std::max(0.0, bb[good] + ph * (ph * aa[good] - 2.0 * ab[good]))
                 + badW * mis.squaredNorm()
                 + gPrior * (gn - gMean) * (gn - gMean) + badPen;
        if (c < best.cost) best = {ph, gn, c, bad};
    }
    return best;
}

struct ReactionFit {
    std::vector<int> bank;
    std::vector<Exposure> exp;
    Rows filtered;
    double cost = 0.0;
};

ReactionFit profileReaction(const Obs& obs, const Rows& sensScaled, const Drift& drift,
                            const std::vector<int>& bank, double scale) {
    int T = obs.T;
    ReactionFit fit;
    fit.bank = bank;
    fit.exp.resize(T);
    fit.filtered.resize(T, R_DIM);
    Vec12 prev = Vec12::Zero();
    for (int t = 0; t < T; ++t) {
        double rho = RHO[bank[t]];
        Vec12 cur = (1.0 - rho) * sensScaled.row(t).transpose() + rho * prev;
        fit.filtered.row(t) = cur.transpose();
        fit.exp[t] = fitExposure(obs.tools[t], drift, cur, prev, scale);
        fit.cost += fit.exp[t].cost;
        prev = cur;
    }
    return fit;
}

int runChoices3(int rem) {
    int cnt = 0;
    for (int L = 3; L <= 7; ++L) cnt += (L == rem || L <= rem - 3);
    return std::max(1, cnt);
}

ReactionFit decodeBank3(const Obs& obs, const Rows& sensScaled, const Drift& drift, double scale) {
    int T = obs.T;
    if (T < 3) return profileReaction(obs, sensScaled, drift, std::vector<int>(T, 0), scale);
    struct Path {
        Vec12 filt = Vec12::Zero();
        double cost = 0.0;
        int bit = 0;
        int run = 0;
        int parent = 0;
    };
    std::vector<std::vector<Path>> beam(T + 1);
    beam[0].resize(1);
    for (int t = 0; t < T; ++t) {
        int left = T - 1 - t;
        std::vector<Path> cands;
        cands.reserve(beam[t].size() * 3);
        for (int id = 0; id < int(beam[t].size()); ++id) {
            const Path& from = beam[t][id];
            for (int bit = 0; bit < 3; ++bit) {
                bool start = (t == 0 || bit != from.bit);
                if (t > 0 && start && from.run < 3) continue;
                int run = start ? 1 : from.run + 1;
                if (run > 7) continue;
                if (start && T - t < 3) continue;
                if (left < 3 && (run + left < 3 || run + left > 7)) continue;
                double rho = RHO[bit];
                Vec12 cur = (1.0 - rho) * sensScaled.row(t).transpose() + rho * from.filt;
                Exposure ex = fitExposure(obs.tools[t], drift, cur, from.filt, scale);
                double cost = from.cost + ex.cost;
                if (start) cost += 2.0 * std::log(double(runChoices3(T - t)) * (t == 0 ? 3.0 : 2.0));
                cands.push_back({cur, cost, bit, run, id});
            }
        }
        std::stable_sort(cands.begin(), cands.end(),
            [](const Path& a, const Path& b) { return a.cost < b.cost; });
        int perState[3][8]{};
        for (const auto& c : cands) {
            if (perState[c.bit][c.run]++ >= 5) continue;
            beam[t + 1].push_back(c);
            if (beam[t + 1].size() >= 105) break;
        }
    }
    std::vector<int> bank(T, 0);
    if (!beam.back().empty()) {
        int id = 0;
        for (int t = T; t > 0; --t) {
            bank[t - 1] = beam[t][id].bit;
            id = beam[t][id].parent;
        }
    }
    return profileReaction(obs, sensScaled, drift, bank, scale);
}

void projectOut(Eigen::MatrixXd& J, Eigen::VectorXd& r, Eigen::VectorXd& d, Eigen::VectorXd* d2 = nullptr) {
    double n = d.squaredNorm();
    if (n < 1e-14) return;
    J -= d * ((d.transpose() * J).eval() / n);
    r -= d * (d.dot(r) / n);
    if (d2) *d2 -= d * (d.dot(*d2) / n);
}

bool stepReaction(const Obs& obs, VecP& R, Wrist& wrist, Drift& drift,
                  Rows& physRaw, ReactionFit& rfit, double scale, double eps, double damp) {
    int T = obs.T;
    Rows s1 = wrist.transformScaled(physRaw, obs.rec.sigma);
    std::array<Rows, P_DIM> dSens;
    for (int k = 0; k < P_DIM; ++k) {
        VecP tr = R;
        double h = (R[k] + eps <= 1.0) ? eps : -eps;
        tr[k] += h;
        try {
            Rows p2 = obs.simRaw(tr);
            Rows s2 = wrist.transformScaled(p2, obs.rec.sigma);
            dSens[k] = (s2 - s1) / h;
        } catch (...) {
            dSens[k] = Rows::Zero(T, R_DIM);
        }
    }
    std::array<Rows, W_DIM> dWrist;
    for (int w = 0; w < W_DIM; ++w) dWrist[w] = Rows::Zero(T, R_DIM);
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < 2; ++j) {
            E3 P = physRaw.block<1,3>(t, 6*j).transpose();
            E3 L = physRaw.block<1,3>(t, 6*j + 3).transpose();
            E3 Ls = L - wrist.c[j].cross(P);
            E3 QP = wrist.Q[j] * P;
            E3 QLs = wrist.Q[j] * Ls;
            E3 Ps = wrist.g[j] * QP;
            E3 Lss = wrist.g[j] * QLs;
            int col = 7 * j;
            for (int a = 0; a < 3; ++a) {
                dWrist[col](t, 6*j + a) = QP[a] / obs.rec.sigma[6*j + a];
                dWrist[col](t, 6*j + 3 + a) = QLs[a] / obs.rec.sigma[6*j + 3 + a];
            }
            M3 dPth = -skew(Ps);
            M3 dLth = -skew(Lss);
            for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) {
                dWrist[col + 1 + b](t, 6*j + a) = dPth(a, b) / obs.rec.sigma[6*j + a];
                dWrist[col + 1 + b](t, 6*j + 3 + a) = dLth(a, b) / obs.rec.sigma[6*j + 3 + a];
            }
            M3 dLc = wrist.g[j] * wrist.Q[j] * skew(P);
            for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) {
                dWrist[col + 4 + b](t, 6*j + 3 + a) = dLc(a, b) / obs.rec.sigma[6*j + 3 + a];
            }
        }
    }

    Eigen::Matrix<double, RX_VARS, RX_VARS> H = Eigen::Matrix<double, RX_VARS, RX_VARS>::Zero();
    Eigen::Matrix<double, RX_VARS, 1> g = Eigen::Matrix<double, RX_VARS, 1>::Zero();
    Eigen::Matrix<double, R_DIM, P_DIM + W_DIM> prevJ = Eigen::Matrix<double, R_DIM, P_DIM + W_DIM>::Zero();

    for (int t = 0; t < T; ++t) {
        double rho = RHO[rfit.bank[t]];
        Eigen::Matrix<double, R_DIM, P_DIM + W_DIM> curJ;
        for (int k = 0; k < P_DIM; ++k)
            curJ.col(k) = (1.0 - rho) * dSens[k].row(t).transpose() + rho * prevJ.col(k);
        for (int k = 0; k < W_DIM; ++k)
            curJ.col(P_DIM + k) = (1.0 - rho) * dWrist[k].row(t).transpose() + rho * prevJ.col(P_DIM + k);

        const Exposure& ex = rfit.exp[t];
        int rows = R_DIM + (ex.bad >= 0 ? 1 : 0);
        Eigen::MatrixXd J = Eigen::MatrixXd::Zero(rows, RX_VARS);
        Eigen::VectorXd r = Eigen::VectorXd::Zero(rows);
        Eigen::VectorXd phVec = Eigen::VectorXd::Zero(rows);
        Eigen::VectorXd gnVec = Eigen::VectorXd::Zero(rows);

        for (int j = 0; j < 2; ++j) {
            if (!obs.tools[t][j].present) continue;
            bool bad = (j == ex.bad);
            double lag = bad ? (0.5 - ex.phase) : ex.phase;
            double gn = bad ? ex.gain : 1.0;
            double wt = 1.0 / std::sqrt(scale * scale + (bad ? 144.0 : 0.0));
            double tm = obs.tools[t][j].time;
            double rowSq = 0.0;
            for (int c = 6*j; c < 6*j + 6; ++c) {
                double old = t ? rfit.filtered(t - 1, c) : 0.0;
                double now = rfit.filtered(t, c);
                double sig = (1.0 - lag) * now + lag * old;
                double rr = wt * (obs.tools[t][j].value[c - 6*j] - gn * sig - drift(c, 0) - tm * drift(c, 1));
                rowSq += rr * rr;
            }
            double cw = (scale > 1.0) ? (1.0 / std::sqrt(1.0 + rowSq / (6.0 * 9.0))) : 1.0;
            double wEff = wt * cw;
            for (int c = 6*j; c < 6*j + 6; ++c) {
                double old = t ? rfit.filtered(t - 1, c) : 0.0;
                double now = rfit.filtered(t, c);
                double sig = (1.0 - lag) * now + lag * old;
                r[c] = wEff * (obs.tools[t][j].value[c - 6*j] - gn * sig - drift(c, 0) - tm * drift(c, 1));
                J.block<1, P_DIM + W_DIM>(c, 0) = wEff * gn * ((1.0 - lag) * curJ.row(c) + lag * prevJ.row(c));
                J(c, P_DIM + W_DIM + 2*c) = wEff;
                J(c, P_DIM + W_DIM + 2*c + 1) = wEff * tm;
                if (ex.phase > 0.020001 && ex.phase < 0.479999)
                    phVec[c] = wEff * gn * (bad ? -1.0 : 1.0) * (old - now);
                if (bad && ex.gain > 0.970001 && ex.gain < 0.995999)
                    gnVec[c] = wEff * sig;
            }
        }
        if (ex.bad >= 0) {
            r[R_DIM] = (0.983 - ex.gain) / 0.0075;
            if (ex.gain > 0.970001 && ex.gain < 0.995999) gnVec[R_DIM] = 1.0 / 0.0075;
        }
        projectOut(J, r, phVec, &gnVec);
        projectOut(J, r, gnVec);
        H.noalias() += J.transpose() * J;
        g.noalias() += J.transpose() * r;
        prevJ = curJ;
    }

    for (int k = 0; k < RX_VARS; ++k)
        H(k, k) += damp * H(k, k) + (k < P_DIM ? 1.0 : (k < P_DIM + W_DIM ? 0.1 : 0.015));

    Eigen::Matrix<double, RX_VARS, 1> dx = H.ldlt().solve(g);
    if (!dx.allFinite()) return false;
    double peakP = dx.head<P_DIM>().cwiseAbs().maxCoeff();
    double peakW = dx.segment<W_DIM>(P_DIM).cwiseAbs().maxCoeff();
    if (peakP < 8e-5 && peakW < 3e-4 && dx.tail<D_DIM>().norm() < 0.04) return false;

    double alpha = std::min({1.0, 0.25 / std::max(peakP, 1e-10), 0.30 / std::max(peakW, 1e-10)});
    for (int att = 0; att < 5; ++att, alpha *= 0.5) {
        VecP R2 = R;
        for (int k = 0; k < P_DIM; ++k) R2[k] = std::clamp(R[k] + alpha * dx[k], 0.0, 1.0);
        Wrist w2 = wrist;
        for (int j = 0; j < 2; ++j) {
            int col = P_DIM + 7*j;
            w2.g[j] = std::clamp(wrist.g[j] + alpha * dx[col], 0.78, 1.26);
            E3 dth = alpha * dx.segment<3>(col + 1);
            w2.Q[j] = expSO3(dth) * wrist.Q[j];
            for (int a = 0; a < 3; ++a)
                w2.c[j][a] = std::clamp(wrist.c[j][a] + alpha * dx[col + 4 + a], -2.5, 2.5);
        }
        Drift d2 = drift;
        for (int c = 0; c < R_DIM; ++c) {
            d2(c, 0) = std::clamp(drift(c, 0) + alpha * dx[P_DIM + W_DIM + 2*c], -7.0, 7.0);
            d2(c, 1) = std::clamp(drift(c, 1) + alpha * dx[P_DIM + W_DIM + 2*c + 1], -6.0, 6.0);
        }
        try {
            Rows p2 = obs.simRaw(R2);
            Rows s2 = w2.transformScaled(p2, obs.rec.sigma);
            ReactionFit f2 = profileReaction(obs, s2, d2, rfit.bank, scale);
            if (f2.cost < rfit.cost - 1e-4) {
                R = R2; wrist = w2; drift = d2; physRaw = std::move(p2); rfit = std::move(f2);
                return true;
            }
        } catch (...) {}
    }
    return false;
}

E3 optPred(const Rows& physRaw, const M3& Qopt, int t, int ch, double lag, const std::vector<float>& sigma) {
    E3 v = (1.0 - lag) * physRaw.block<1,3>(t, ch).transpose();
    if (t > 0) v += lag * physRaw.block<1,3>(t - 1, ch).transpose();
    E3 rot = Qopt * v;
    for (int i = 0; i < 3; ++i) rot[i] /= sigma[ch + i];
    return rot;
}

struct FrameReg {
    E3 offset = E3::Zero();
    double cost = 0.0;
};

constexpr double OPT_CUTOFF = 26.0;

FrameReg fitReg(const std::vector<E3>& samples, const E3& period) {
    FrameReg best{E3::Zero(), OPT_CUTOFF * samples.size()};
    for (const auto& seed : samples) {
        E3 cen = seed;
        double cost = 0.0;
        for (int pass = 0; pass < 4; ++pass) {
            E3 sum = E3::Zero();
            int inl = 0;
            cost = 0.0;
            for (const auto& s : samples) {
                E3 e = wrap3(s - cen, period);
                double sq = e.squaredNorm();
                cost += std::min(OPT_CUTOFF, sq);
                if (sq < OPT_CUTOFF) { sum += e; ++inl; }
            }
            if (cost < best.cost) best = {cen, cost};
            if (!inl || sum.squaredNorm() < 1e-12) break;
            cen += sum / inl;
        }
    }
    return best;
}

struct OptEval {
    double cost = 1e100;
    double inlierFrac = 0.0;
};

OptEval evalOptical(const Obs& obs, const Rows& physRaw, const M3& Qopt,
                    const std::vector<double>& phase) {
    double total = 0.0;
    int inl = 0, tot = 0;
    for (int t = 0; t < obs.T; ++t) {
        if (obs.optical[t].size() < 2) continue;
        std::vector<E3> res;
        res.reserve(obs.optical[t].size());
        for (const auto& m : obs.optical[t])
            res.push_back(m.value - optPred(physRaw, Qopt, t, m.channel, phase[t], obs.rec.sigma));
        FrameReg reg = fitReg(res, obs.period);
        total += reg.cost;
        for (const auto& r : res) {
            ++tot;
            if (wrap3(r - reg.offset, obs.period).squaredNorm() < 18.0) ++inl;
        }
    }
    return {total, tot > 0 ? double(inl) / double(tot) : 0.0};
}

double evalOpticalCost(const Obs& obs, const Rows& physRaw, const M3& Qopt,
                       const std::vector<double>& phase) {
    return evalOptical(obs, physRaw, Qopt, phase).cost;
}

struct OptSeed {
    double score;
    VecP O;
    M3 Q;
};

// Rank 3x3x3 Q_opt x 2x2 (s6, s7) = 108 coarse seeds on low-velocity pairs (only 2 FD sims, < 3 ms)
std::vector<OptSeed> coarseOpticalSeeds(const Obs& obs, const VecP& R_est, const Rows& rawAtR,
                                        const std::vector<double>& phase) {
    Rows d6, d7;
    for (int k : {6, 7}) {
        VecP tr = R_est;
        double h = (R_est[k] + 0.004 <= 1.0) ? 0.004 : -0.004;
        tr[k] += h;
        Rows diff = (obs.simRaw(tr) - rawAtR) / h;
        if (k == 6) d6 = std::move(diff); else d7 = std::move(diff);
    }
    struct RawPair {
        double speed;
        E3 yDiff, vDiff, g6Diff, g7Diff;
    };
    std::vector<RawPair> pairs;
    M3 I3 = M3::Identity();
    for (int t = 0; t < obs.T; ++t) {
        int nv = int(obs.optical[t].size());
        if (nv < 2) continue;
        std::vector<E3> v(nv), g6(nv), g7(nv);
        for (int i = 0; i < nv; ++i) {
            int ch = obs.optical[t][i].channel;
            v[i] = optPred(rawAtR, I3, t, ch, phase[t], obs.rec.sigma);
            g6[i] = optPred(d6, I3, t, ch, phase[t], obs.rec.sigma);
            g7[i] = optPred(d7, I3, t, ch, phase[t], obs.rec.sigma);
        }
        for (int i = 0; i < nv; ++i) {
            for (int j = 0; j < i; ++j) {
                E3 vd = v[i] - v[j];
                pairs.push_back({vd.norm(), obs.optical[t][i].value - obs.optical[t][j].value,
                                 vd, g6[i] - g6[j], g7[i] - g7[j]});
            }
        }
    }
    std::sort(pairs.begin(), pairs.end(), [](const RawPair& a, const RawPair& b) {
        return a.speed < b.speed;
    });
    // Use lowest-velocity 60% of pairs so tissue shifts rarely multi-wrap while Q_opt & s6/s7 dominate
    size_t i1 = std::min(pairs.size(), (pairs.size() * 3) / 5);
    double kWidth = std::max(5.0, 0.14 * obs.period[0]);
    std::vector<OptSeed> seeds;
    seeds.reserve(108);
    const double angs[3] = {-0.07, 0.0, 0.07};
    const double sgn[2] = {-0.028, 0.028};
    for (double rx : angs) for (double ry : angs) for (double rz : angs) {
        M3 Q = expSO3(E3(rx, ry, rz));
        for (double ds6 : sgn) for (double ds7 : sgn) {
            VecP O = R_est;
            O[6] = std::clamp(R_est[6] + ds6, 0.0, 1.0);
            O[7] = std::clamp(R_est[7] + ds7, 0.0, 1.0);
            double a6 = O[6] - R_est[6], a7 = O[7] - R_est[7];
            double cost = 0.0;
            for (size_t k = 0; k < i1; ++k) {
                E3 pred = Q * (pairs[k].vDiff + a6 * pairs[k].g6Diff + a7 * pairs[k].g7Diff);
                double sq = wrap3(pairs[k].yDiff - pred, obs.period).squaredNorm();
                double m = sq / (6.0 * kWidth * kWidth);
                cost += m / (1.0 + m);
            }
            seeds.push_back({cost, O, Q});
        }
    }
    std::sort(seeds.begin(), seeds.end(), [](const OptSeed& a, const OptSeed& b) {
        return a.score < b.score;
    });
    return seeds;
}

OptEval runOpticalFromSeed(const Obs& obs, const VecP& R_est, const std::vector<double>& phase,
                           const VecP& O_init, const M3& Q_init, double rotPriorStd, double s67PriorStd,
                           int nProgStages, double minFrac0, VecP& O_out, M3& Q_out) {
    int T = obs.T;
    VecP O = O_init;
    M3 Qopt = Q_init;

    Eigen::Matrix<double, OP_VARS, 1> priorStd;
    for (int k = 0; k < 6; ++k) priorStd[k] = 0.082;
    for (int k = 6; k < 8; ++k) priorStd[k] = s67PriorStd;
    for (int k = 8; k < P_DIM; ++k) priorStd[k] = 0.032;
    for (int a = 0; a < 3; ++a) priorStd[P_DIM + a] = rotPriorStd;
    Eigen::Matrix<double, OP_VARS, OP_VARS> Sigma0Inv =
        priorStd.cwiseProduct(priorStd).cwiseInverse().asDiagonal();
    Eigen::Matrix<double, OP_VARS, OP_VARS> Sigma =
        priorStd.cwiseProduct(priorStd).asDiagonal();

    double P_sig = obs.period[0];
    Rows physRaw = obs.simRaw(O);

    for (int stage = 0; stage < nProgStages; ++stage) {
        double eps = stage < 2 ? 0.004 : 0.002;
        std::array<Rows, P_DIM> dRaw;
        for (int k = 0; k < P_DIM; ++k) {
            VecP tr = O;
            double h = (O[k] + eps <= 1.0) ? eps : -eps;
            tr[k] += h;
            try { dRaw[k] = (obs.simRaw(tr) - physRaw) / h; }
            catch (...) { dRaw[k] = Rows::Zero(T, physRaw.cols()); }
        }

        // 3D pairwise equations (preserves full 3D background-lock rejection!)
        struct PairEq {
            E3 res;
            Eigen::Matrix<double, 3, OP_VARS> J;
            double maxStd;
            double frameScale;
        };
        std::vector<PairEq> eqs;
        for (int t = 0; t < T; ++t) {
            int nv = int(obs.optical[t].size());
            if (nv < 2) continue;
            std::vector<E3> pred(nv);
            std::vector<Eigen::Matrix<double, 3, OP_VARS>> Jm(nv);
            for (int i = 0; i < nv; ++i) {
                int ch = obs.optical[t][i].channel;
                pred[i] = optPred(physRaw, Qopt, t, ch, phase[t], obs.rec.sigma);
                for (int k = 0; k < P_DIM; ++k)
                    Jm[i].col(k) = optPred(dRaw[k], Qopt, t, ch, phase[t], obs.rec.sigma);
                Jm[i].rightCols<3>() = -skew(pred[i]);
            }
            double fScale = 1.0 / double(nv);
            for (int i = 0; i < nv; ++i) {
                for (int j = 0; j < i; ++j) {
                    PairEq eq;
                    eq.res = obs.optical[t][i].value - obs.optical[t][j].value - (pred[i] - pred[j]);
                    eq.J = Jm[i] - Jm[j];
                    double ms = 0.0;
                    for (int c = 0; c < 3; ++c) {
                        double var = eq.J.row(c) * Sigma * eq.J.row(c).transpose();
                        ms = std::max(ms, std::sqrt(std::max(0.0, var)));
                    }
                    eq.maxStd = ms;
                    eq.frameScale = fScale;
                    eqs.push_back(eq);
                }
            }
        }

        double minFrac = std::min(0.85, minFrac0 + 0.14 * stage);
        double gate = 0.24 * P_sig;
        std::vector<double> stds;
        stds.reserve(eqs.size());
        for (const auto& e : eqs) stds.push_back(e.maxStd);
        std::sort(stds.begin(), stds.end());
        if (!stds.empty()) {
            double pMin = stds[std::min(stds.size() - 1, std::size_t(minFrac * stds.size()))];
            gate = std::max(gate, std::min(0.45 * P_sig, pMin));
        }

        Eigen::Matrix<double, OP_VARS, 1> dStep = Eigen::Matrix<double, OP_VARS, 1>::Zero();
        Eigen::Matrix<double, OP_VARS, 1> priorDelta;
        priorDelta.head<P_DIM>() = O - O_init;
        priorDelta.tail<3>() = logSO3(Qopt * Q_init.transpose());

        double robScale = stage == 0 ? std::max(3.5, 0.10 * P_sig)
                        : (stage == 1 ? std::max(3.0, 0.07 * P_sig)
                        : (stage == 2 ? std::max(2.6, 0.045 * P_sig) : 2.3));
        double priorW = stage < 2 ? 0.6 : (stage < 4 ? 0.15 : 0.03);
        Eigen::Matrix<double, OP_VARS, OP_VARS> Hlast;

        for (int irls = 0; irls < 5; ++irls) {
            Eigen::Matrix<double, OP_VARS, OP_VARS> H = priorW * Sigma0Inv;
            Eigen::Matrix<double, OP_VARS, 1> g = -priorW * (Sigma0Inv * (priorDelta + dStep));
            Hlast = priorW * Sigma0Inv;
            for (const auto& e : eqs) {
                if (e.maxStd > gate) continue;
                E3 r = wrap3(e.res - e.J * dStep, obs.period);
                double sq = r.squaredNorm();
                double q = sq / (6.0 * robScale * robScale);
                double w = 1.0 / ((1.0 + q) * (1.0 + q));
                double u = e.maxStd / gate;
                double wg = w * e.frameScale / (1.0 + 0.5 * u * u * u * u);
                H.noalias() += wg * (e.J.transpose() * e.J);
                g.noalias() += wg * (e.J.transpose() * r);
                Hlast.noalias() += (wg * 0.5) * (e.J.transpose() * e.J);
            }
            for (int k = 0; k < OP_VARS; ++k) H(k, k) += 1e-4 * H(k, k) + 1e-3;
            Eigen::Matrix<double, OP_VARS, 1> inc = H.ldlt().solve(g);
            if (!inc.allFinite()) break;
            double maxO = inc.head<P_DIM>().cwiseAbs().maxCoeff();
            double maxTh = inc.tail<3>().cwiseAbs().maxCoeff();
            double sc = std::min({1.0, 0.08 / std::max(maxO, 1e-10), 0.06 / std::max(maxTh, 1e-10)});
            dStep += sc * inc;
            if (sc * maxO < 2e-4 && sc * maxTh < 2e-4) break;
        }

        VecP O2 = O;
        for (int k = 0; k < P_DIM; ++k) O2[k] = std::clamp(O[k] + dStep[k], 0.0, 1.0);
        M3 Q2 = expSO3(dStep.tail<3>()) * Qopt;
        try {
            Rows p2 = obs.simRaw(O2);
            O = O2; Qopt = Q2; physRaw = std::move(p2);
            double beta = std::pow(0.50, stage + 1);
            Eigen::Matrix<double, OP_VARS, OP_VARS> Sigma0 = priorStd.cwiseProduct(priorStd).asDiagonal();
            Eigen::Matrix<double, OP_VARS, OP_VARS> Hcov = Hlast + Sigma0Inv;
            Sigma = 2.0 * Hcov.inverse() + (beta * beta) * Sigma0;
        } catch (...) {
            break;
        }
    }

    // Stage B: Unbiased full-field MLE polish using exact per-frame registration
    OptEval cur = evalOptical(obs, physRaw, Qopt, phase);
    for (int it = 0; it < 5; ++it) {
        double eps = 0.0018;
        std::array<Rows, P_DIM> dRaw;
        for (int k = 0; k < P_DIM; ++k) {
            VecP tr = O;
            double h = (O[k] + eps <= 1.0) ? eps : -eps;
            tr[k] += h;
            try { dRaw[k] = (obs.simRaw(tr) - physRaw) / h; }
            catch (...) { dRaw[k] = Rows::Zero(T, physRaw.cols()); }
        }
        Eigen::Matrix<double, OP_VARS, OP_VARS> H = Eigen::Matrix<double, OP_VARS, OP_VARS>::Zero();
        Eigen::Matrix<double, OP_VARS, 1> g = Eigen::Matrix<double, OP_VARS, 1>::Zero();
        for (int t = 0; t < T; ++t) {
            if (obs.optical[t].size() < 2) continue;
            std::vector<E3> resList, predList;
            for (const auto& m : obs.optical[t]) {
                E3 p = optPred(physRaw, Qopt, t, m.channel, phase[t], obs.rec.sigma);
                predList.push_back(p);
                resList.push_back(m.value - p);
            }
            FrameReg reg = fitReg(resList, obs.period);
            std::vector<E3> inlErr;
            std::vector<Eigen::Matrix<double, 3, OP_VARS>> inlJ;
            for (size_t i = 0; i < obs.optical[t].size(); ++i) {
                E3 mis = wrap3(resList[i] - reg.offset, obs.period);
                if (mis.squaredNorm() >= OPT_CUTOFF) continue;
                int ch = obs.optical[t][i].channel;
                Eigen::Matrix<double, 3, OP_VARS> Jm;
                for (int k = 0; k < P_DIM; ++k)
                    Jm.col(k) = optPred(dRaw[k], Qopt, t, ch, phase[t], obs.rec.sigma);
                Jm.rightCols<3>() = -skew(predList[i]);
                inlErr.push_back(mis);
                inlJ.push_back(Jm);
            }
            if (inlErr.size() < 2) continue;
            E3 meanE = E3::Zero();
            Eigen::Matrix<double, 3, OP_VARS> meanJ = Eigen::Matrix<double, 3, OP_VARS>::Zero();
            for (size_t i = 0; i < inlErr.size(); ++i) { meanE += inlErr[i]; meanJ += inlJ[i]; }
            meanE /= double(inlErr.size());
            meanJ /= double(inlErr.size());
            for (size_t i = 0; i < inlErr.size(); ++i) {
                E3 ei = inlErr[i] - meanE;
                Eigen::Matrix<double, 3, OP_VARS> Ji = inlJ[i] - meanJ;
                H.noalias() += Ji.transpose() * Ji;
                g.noalias() += Ji.transpose() * ei;
            }
        }
        for (int k = 0; k < OP_VARS; ++k) H(k, k) += 1e-4 * H(k, k) + 1e-4;
        Eigen::Matrix<double, OP_VARS, 1> dx = H.ldlt().solve(g);
        if (!dx.allFinite()) break;
        double peak = dx.head<P_DIM>().cwiseAbs().maxCoeff();
        if (peak < 8e-5 && dx.tail<3>().norm() < 8e-5) break;
        double alpha = std::min(1.0, 0.08 / std::max(peak, 1e-10));
        bool improved = false;
        for (int att = 0; att < 5; ++att, alpha *= 0.5) {
            VecP O2 = O;
            for (int k = 0; k < P_DIM; ++k) O2[k] = std::clamp(O[k] + alpha * dx[k], 0.0, 1.0);
            M3 Q2 = expSO3(alpha * dx.tail<3>()) * Qopt;
            try {
                Rows p2 = obs.simRaw(O2);
                OptEval c2 = evalOptical(obs, p2, Q2, phase);
                if (c2.cost < cur.cost - 1e-4) {
                    O = O2; Qopt = Q2; physRaw = std::move(p2); cur = c2;
                    improved = true;
                    break;
                }
            } catch (...) {}
        }
        if (!improved) break;
    }
    O_out = O;
    Q_out = Qopt;
    return cur;
}

void fitOpticalProgressive(const Obs& obs, const VecP& R_est, const Rows& rawAtR,
                           const std::vector<double>& phase, VecP& O_out, M3& Qopt_out) {
    int T = obs.T;
    VecP O = R_est;
    M3 Qopt = M3::Identity();
    Rows physRaw = rawAtR;
    // Standard annealed wrapped Gauss-Newton over ALL visible marker pairs (no progressive sensitivity gating)
    for (int stage = 0; stage < 6; ++stage) {
        double eps = stage < 3 ? 0.004 : 0.002;
        std::array<Rows, P_DIM> dRaw;
        for (int k = 0; k < P_DIM; ++k) {
            VecP tr = O;
            double h = (O[k] + eps <= 1.0) ? eps : -eps;
            tr[k] += h;
            try { dRaw[k] = (obs.simRaw(tr) - physRaw) / h; }
            catch (...) { dRaw[k] = Rows::Zero(T, physRaw.cols()); }
        }
        double robScale = stage < 2 ? 6.0 : (stage < 4 ? 3.5 : 2.3);
        Eigen::Matrix<double, OP_VARS, OP_VARS> H = Eigen::Matrix<double, OP_VARS, OP_VARS>::Zero();
        Eigen::Matrix<double, OP_VARS, 1> g = Eigen::Matrix<double, OP_VARS, 1>::Zero();
        for (int t = 0; t < T; ++t) {
            int nv = int(obs.optical[t].size());
            if (nv < 2) continue;
            std::vector<E3> pred(nv);
            std::vector<Eigen::Matrix<double, 3, OP_VARS>> Jm(nv);
            for (int i = 0; i < nv; ++i) {
                int ch = obs.optical[t][i].channel;
                pred[i] = optPred(physRaw, Qopt, t, ch, phase[t], obs.rec.sigma);
                for (int k = 0; k < P_DIM; ++k)
                    Jm[i].col(k) = optPred(dRaw[k], Qopt, t, ch, phase[t], obs.rec.sigma);
                Jm[i].rightCols<3>() = -skew(pred[i]);
            }
            for (int i = 0; i < nv; ++i) for (int j = 0; j < i; ++j) {
                E3 r = wrap3(obs.optical[t][i].value - obs.optical[t][j].value - (pred[i] - pred[j]), obs.period);
                Eigen::Matrix<double, 3, OP_VARS> J = Jm[i] - Jm[j];
                double q = r.squaredNorm() / (6.0 * robScale * robScale);
                double w = 1.0 / ((1.0 + q) * (1.0 + q)) / double(nv);
                H.noalias() += w * (J.transpose() * J);
                g.noalias() += w * (J.transpose() * r);
            }
        }
        for (int k = 0; k < OP_VARS; ++k) H(k, k) += 1e-3 * H(k, k) + 1e-2;
        Eigen::Matrix<double, OP_VARS, 1> dx = H.ldlt().solve(g);
        if (!dx.allFinite()) break;
        double peakO = dx.head<P_DIM>().cwiseAbs().maxCoeff();
        double peakTh = dx.tail<3>().cwiseAbs().maxCoeff();
        double sc = std::min({1.0, 0.08 / std::max(peakO, 1e-10), 0.07 / std::max(peakTh, 1e-10)});
        VecP O2 = O;
        for (int k = 0; k < P_DIM; ++k) O2[k] = std::clamp(O[k] + sc * dx[k], 0.0, 1.0);
        M3 Q2 = expSO3(sc * dx.tail<3>()) * Qopt;
        try {
            physRaw = obs.simRaw(O2);
            O = O2; Qopt = Q2;
        } catch (...) { break; }
    }
    OptEval cur = evalOptical(obs, physRaw, Qopt, phase);
    for (int it = 0; it < 4; ++it) {
        double eps = 0.002;
        std::array<Rows, P_DIM> dRaw;
        for (int k = 0; k < P_DIM; ++k) {
            VecP tr = O;
            double h = (O[k] + eps <= 1.0) ? eps : -eps;
            tr[k] += h;
            try { dRaw[k] = (obs.simRaw(tr) - physRaw) / h; }
            catch (...) { dRaw[k] = Rows::Zero(T, physRaw.cols()); }
        }
        Eigen::Matrix<double, OP_VARS, OP_VARS> H = Eigen::Matrix<double, OP_VARS, OP_VARS>::Zero();
        Eigen::Matrix<double, OP_VARS, 1> g = Eigen::Matrix<double, OP_VARS, 1>::Zero();
        for (int t = 0; t < T; ++t) {
            if (obs.optical[t].size() < 2) continue;
            std::vector<E3> resList, predList;
            for (const auto& m : obs.optical[t]) {
                E3 p = optPred(physRaw, Qopt, t, m.channel, phase[t], obs.rec.sigma);
                predList.push_back(p); resList.push_back(m.value - p);
            }
            FrameReg reg = fitReg(resList, obs.period);
            std::vector<E3> inlErr;
            std::vector<Eigen::Matrix<double, 3, OP_VARS>> inlJ;
            for (size_t i = 0; i < obs.optical[t].size(); ++i) {
                E3 mis = wrap3(resList[i] - reg.offset, obs.period);
                if (mis.squaredNorm() >= OPT_CUTOFF) continue;
                int ch = obs.optical[t][i].channel;
                Eigen::Matrix<double, 3, OP_VARS> Jm;
                for (int k = 0; k < P_DIM; ++k) Jm.col(k) = optPred(dRaw[k], Qopt, t, ch, phase[t], obs.rec.sigma);
                Jm.rightCols<3>() = -skew(predList[i]);
                inlErr.push_back(mis); inlJ.push_back(Jm);
            }
            if (inlErr.size() < 2) continue;
            E3 meanE = E3::Zero();
            Eigen::Matrix<double, 3, OP_VARS> meanJ = Eigen::Matrix<double, 3, OP_VARS>::Zero();
            for (size_t i = 0; i < inlErr.size(); ++i) { meanE += inlErr[i]; meanJ += inlJ[i]; }
            meanE /= double(inlErr.size()); meanJ /= double(inlErr.size());
            for (size_t i = 0; i < inlErr.size(); ++i) {
                E3 ei = inlErr[i] - meanE;
                Eigen::Matrix<double, 3, OP_VARS> Ji = inlJ[i] - meanJ;
                H.noalias() += Ji.transpose() * Ji; g.noalias() += Ji.transpose() * ei;
            }
        }
        for (int k = 0; k < OP_VARS; ++k) H(k, k) += 1e-4 * H(k, k) + 1e-4;
        Eigen::Matrix<double, OP_VARS, 1> dx = H.ldlt().solve(g);
        if (!dx.allFinite()) break;
        double peak = dx.head<P_DIM>().cwiseAbs().maxCoeff();
        if (peak < 8e-5 && dx.tail<3>().norm() < 8e-5) break;
        double alpha = std::min(1.0, 0.08 / std::max(peak, 1e-10));
        bool improved = false;
        for (int att = 0; att < 5; ++att, alpha *= 0.5) {
            VecP O2 = O;
            for (int k = 0; k < P_DIM; ++k) O2[k] = std::clamp(O[k] + alpha * dx[k], 0.0, 1.0);
            M3 Q2 = expSO3(alpha * dx.tail<3>()) * Qopt;
            try {
                Rows p2 = obs.simRaw(O2);
                OptEval c2 = evalOptical(obs, p2, Q2, phase);
                if (c2.cost < cur.cost - 1e-4) { O = O2; Qopt = Q2; physRaw = std::move(p2); cur = c2; improved = true; break; }
            } catch (...) {}
        }
        if (!improved) break;
    }
    O_out = O; Qopt_out = Qopt;
}
void refinePhaseJoint(const Obs& obs, const Rows& sensScaled, const Drift& drift,
                      const std::vector<int>& bank, const Rows& optPhysRaw, const M3& Qopt,
                      std::vector<double>& phaseOut) {
    int T = obs.T;
    Vec12 prev = Vec12::Zero();
    for (int t = 0; t < T; ++t) {
        double rho = RHO[bank[t]];
        Vec12 cur = (1.0 - rho) * sensScaled.row(t).transpose() + rho * prev;
        auto evalPhase = [&](double ph) {
            Exposure ex = fitExposure(obs.tools[t], drift, cur, prev, 1.0, ph);
            double c = ex.cost;
            if (obs.optical[t].size() >= 2) {
                std::vector<E3> res;
                res.reserve(obs.optical[t].size());
                for (const auto& m : obs.optical[t])
                    res.push_back(m.value - optPred(optPhysRaw, Qopt, t, m.channel, ph, obs.rec.sigma));
                c += fitReg(res, obs.period).cost;
            }
            return c;
        };
        double bestPh = phaseOut[t];
        double bestC = evalPhase(bestPh);
        // Also check complementary phase against optical in case a high-fault reaction frame flipped phase
        double compPh = std::clamp(0.5 - bestPh, 0.02, 0.48);
        double compC = evalPhase(compPh);
        if (compC < bestC) { bestC = compC; bestPh = compPh; }
        double sp = 0.012;
        for (int pass = 0; pass < 8; ++pass, sp *= 0.5) {
            for (double cand : {std::clamp(bestPh - sp, 0.02, 0.48),
                                std::clamp(bestPh + sp, 0.02, 0.48)}) {
                double c = evalPhase(cand);
                if (c < bestC) { bestC = c; bestPh = cand; }
            }
        }
        phaseOut[t] = bestPh;
        prev = cur;
    }
}

} // namespace

Params identify(const Record& data) {
    const int T = int(data.calibration.frames.size());
    data.phase.assign(T, 0.25);
    data.bank.assign(T, 0);
    Params mid;
    for (int k = 0; k < P_DIM; ++k) mid[k] = 0.5 * (low[k] + high[k]);
    if (T < 3) return mid;

    Obs obs(data);
    VecP R = VecP::Constant(0.5);
    Rows physRaw;
    try { physRaw = obs.simRaw(R); }
    catch (...) { return mid; }

    ToolInit init0[5], init1[5];
    for (int di = 0; di < 5; ++di) {
        init0[di] = fitToolInit(obs, physRaw, 0, di - 2);
        init1[di] = fitToolInit(obs, physRaw, 1, di - 2);
    }
    int bestD0 = 0, bestD1 = 0;
    double bestPairCost = 1e100;
    for (int d0 = -2; d0 <= 2; ++d0) {
        if (!init0[d0 + 2].valid) continue;
        for (int d1 = -2; d1 <= 2; ++d1) {
            if (!init1[d1 + 2].valid) continue;
            if (d0 * d1 > 0) continue;
            bool cov = true;
            for (int t = 0; t < T; ++t) {
                int k0 = t + d0, k1 = t + d1;
                bool p0 = (k0 >= 0 && k0 < T && std::isfinite(data.samples[k0][0]));
                bool p1 = (k1 >= 0 && k1 < T && std::isfinite(data.samples[k1][6]));
                if (!p0 && !p1) { cov = false; break; }
            }
            if (!cov) continue;
            double c = init0[d0 + 2].cost + init1[d1 + 2].cost;
            if (c < bestPairCost) { bestPairCost = c; bestD0 = d0; bestD1 = d1; }
        }
    }
    obs.setDelays(bestD0, bestD1);

    Wrist wrist;
    Drift drift = Drift::Zero();
    if (init0[bestD0 + 2].valid) {
        wrist.g[0] = init0[bestD0 + 2].g;
        wrist.Q[0] = init0[bestD0 + 2].Q;
        wrist.c[0] = init0[bestD0 + 2].c;
        drift.topRows<6>() = init0[bestD0 + 2].drift;
    }
    if (init1[bestD1 + 2].valid) {
        wrist.g[1] = init1[bestD1 + 2].g;
        wrist.Q[1] = init1[bestD1 + 2].Q;
        wrist.c[1] = init1[bestD1 + 2].c;
        drift.bottomRows<6>() = init1[bestD1 + 2].drift;
    }

    ReactionFit rfit;
    for (double scale : {80.0, 25.0, 8.0, 2.5, 1.0}) {
        Rows sens = wrist.transformScaled(physRaw, data.sigma);
        rfit = decodeBank3(obs, sens, drift, scale);
        int maxPass = (scale > 2.0) ? 3 : 4;
        for (int pass = 0; pass < maxPass; ++pass) {
            bool ok = stepReaction(obs, R, wrist, drift, physRaw, rfit, scale,
                                   scale > 2.0 ? 0.004 : 0.002,
                                   scale > 4.0 ? 1e-3 : 5e-5);
            if (!ok) break;
            if (pass == 0 && scale <= 4.0) {
                Rows sens2 = wrist.transformScaled(physRaw, data.sigma);
                rfit = decodeBank3(obs, sens2, drift, scale);
            }
        }
    }
    Rows sensFinal = wrist.transformScaled(physRaw, data.sigma);
    rfit = decodeBank3(obs, sensFinal, drift, 1.0);
    if (stepReaction(obs, R, wrist, drift, physRaw, rfit, 1.0, 0.0018, 3e-5)) {
        sensFinal = wrist.transformScaled(physRaw, data.sigma);
        rfit = decodeBank3(obs, sensFinal, drift, 1.0);
    }

    data.bank = rfit.bank;
    for (int t = 0; t < T; ++t) data.phase[t] = rfit.exp[t].phase;

    VecP O = R;
    M3 Qopt = M3::Identity();
    fitOpticalProgressive(obs, R, physRaw, data.phase, O, Qopt);

    try {
        Rows optRaw = obs.simRaw(O);
        refinePhaseJoint(obs, sensFinal, drift, data.bank, optRaw, Qopt, data.phase);
    } catch (...) {}

    return decode(O);
}
} // namespace tissue
