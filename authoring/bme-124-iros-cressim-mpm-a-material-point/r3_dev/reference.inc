#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <vector>
namespace tissue {
namespace {
// Independent reference solver for fixture generation:
// Uses full-space primal-dual active-set iteration over (u_i, X, Q) directly
// (distinct from solution/contact.inc's reduced potential Semismooth Newton).
using V3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using V12 = Eigen::Matrix<double, 12, 1>;
using M12 = Eigen::Matrix<double, 12, 12>;
V3 v3(const V& a) { return {a[0], a[1], a[2]}; }
Mat3 skewR(const V3& r) {
    Mat3 m; m << 0, r.z(), -r.y(), -r.z(), 0, r.x(), r.y(), -r.x(), 0; return m;
}
} // namespace

void resolveRigidCollision(const Pair& tools, const std::vector<Site>& sites,
                           std::vector<Impulses>& impulses) {
    const size_t N = sites.size();
    const Clutch& cl = tools[0].clutch;
    V12 Minv, Mdiag, Xfree;
    for (int j = 0; j < 2; ++j) {
        Mdiag.segment<3>(6*j).setConstant(tools[j].mass);
        Mdiag.segment<3>(6*j+3) = v3(tools[j].inertia);
        Xfree.segment<3>(6*j) = v3(tools[j].free.v);
        Xfree.segment<3>(6*j+3) = v3(tools[j].free.w);
    }
    Eigen::Matrix<double, 2, 12> G;
    for (int l = 0; l < 2; ++l) for (int j = 0; j < 2; ++j) {
        V3 d = (j ? 1.0 : -1.0) * v3(cl.direction[l]);
        G.block<1,3>(l, 6*j) = d.transpose();
        G.block<1,3>(l, 6*j+3) = v3(cl.arm[l][j]).cross(d).transpose();
    }
    // Active set state: siteMode[i][j] in {0: stick, +1: +cap, -1: -cap}
    std::vector<std::array<int,2>> mode(N, {0, 0});
    int clutchMode = 0; // bit0=limb0 taut, bit1=limb1 taut, bit2=yielding
    V12 X = Xfree;
    std::vector<V3> u(N);
    for (size_t i = 0; i < N; ++i) u[i] = v3(sites[i].v);

    // Solve exact active-set linear system for fixed discrete contact & clutch modes
    auto solveActiveLinear = [&](const std::vector<std::array<int,2>>& md, int cm,
                                 V12& Xout, std::vector<V3>& uout, Eigen::Vector2d& Qout) {
        M12 H = Mdiag.asDiagonal();
        V12 rhs = Mdiag.cwiseProduct(Xfree);
        for (size_t i = 0; i < N; ++i) {
            const Site& s = sites[i];
            Mat3 Kn = Mat3::Identity();
            V3 rn = v3(s.v);
            Mat3 Deff[2];
            Eigen::Matrix<double, 3, 12> Rj[2];
            V3 cforce[2] = {V3::Zero(), V3::Zero()};
            Eigen::Matrix<double, 3, 12> sumDR = Eigen::Matrix<double, 3, 12>::Zero();
            for (int j = 0; j < 2; ++j) {
                Rj[j].setZero();
                if (!s.resistance[j]) { Deff[j].setZero(); continue; }
                V3 t = v3(s.tangent[j]);
                Mat3 tt = t * t.transpose();
                Mat3 Pp = Mat3::Identity() - tt;
                double r = s.resistance[j], d = s.drag[j], cap = s.yieldCap[j];
                if (md[i][j] == 0) {
                    Deff[j] = r * Pp + (r * d) * tt;
                } else {
                    Deff[j] = r * Pp;
                    cforce[j] = (double(md[i][j]) * r * cap) * t;
                }
                Rj[j].block<3,3>(0, 6*j).setIdentity();
                Rj[j].block<3,3>(0, 6*j+3) = skewR(v3(s.arm[j]));
                Kn += Deff[j];
                sumDR.noalias() += Deff[j] * Rj[j];
                rn += cforce[j];
            }
            Mat3 KnInv = Kn.inverse();
            Eigen::Matrix<double, 3, 12> Umap = KnInv * sumDR;
            V3 u0 = KnInv * rn;
            for (int j = 0; j < 2; ++j) {
                if (!s.resistance[j]) continue;
                Eigen::Matrix<double, 3, 12> Pmap = s.mass * Deff[j] * (Rj[j] - Umap);
                V3 p0 = s.mass * (cforce[j] - Deff[j] * u0);
                H.noalias() += Rj[j].transpose() * Pmap;
                rhs.noalias() -= Rj[j].transpose() * p0;
            }
        }
        Eigen::Vector2d act(cm & 1 ? 1.0 : 0.0, cm & 2 ? 1.0 : 0.0);
        double k = 3200.0, hard = 120.0, dt = cl.dt;
        Eigen::Matrix2d Kc = k * act.asDiagonal();
        Eigen::Vector2d f = Kc * Eigen::Vector2d(cl.trial[0], cl.trial[1]);
        if ((cm & 4) && act.sum() > 0.0) {
            double r = k / (hard + k * act.sum());
            f -= act * (r * (f.sum() - 85.0 - hard * cl.paid));
            Kc -= (k * r) * (act * act.transpose());
        }
        H.noalias() += (dt * dt) * (G.transpose() * Kc * G);
        rhs.noalias() -= dt * (G.transpose() * f);
        Xout = H.ldlt().solve(rhs);

        // Recover u and Q strictly matching mode cm
        Eigen::Vector2d e = Eigen::Vector2d(cl.trial[0], cl.trial[1]) + dt * (G * Xout);
        double slip = ((cm & 4) && act.sum() > 0.0)
            ? (k * act.dot(e) - 85.0 - hard * cl.paid) / (hard + k * act.sum())
            : 0.0;
        for (int l = 0; l < 2; ++l) Qout[l] = act[l] > 0.5 ? dt * k * (e[l] - slip) : 0.0;

        for (size_t i = 0; i < N; ++i) {
            const Site& s = sites[i];
            Mat3 Kn = Mat3::Identity();
            V3 rn = v3(s.v);
            for (int j = 0; j < 2; ++j) {
                if (!s.resistance[j]) continue;
                V3 t = v3(s.tangent[j]);
                Mat3 tt = t * t.transpose();
                Mat3 Pp = Mat3::Identity() - tt;
                double r = s.resistance[j], d = s.drag[j], cap = s.yieldCap[j];
                V3 Uj = Xout.segment<3>(6*j) + Xout.segment<3>(6*j+3).cross(v3(s.arm[j]));
                if (md[i][j] == 0) {
                    Mat3 D = r * Pp + (r * d) * tt;
                    Kn += D;
                    rn += D * Uj;
                } else {
                    Mat3 D = r * Pp;
                    Kn += D;
                    rn += D * Uj + (double(md[i][j]) * r * cap) * t;
                }
            }
            uout[i] = Kn.ldlt().solve(rn);
        }
    };

    Eigen::Vector2d Q = Eigen::Vector2d::Zero();
    // Active-set fixed-point iteration with exact clutch mode enumeration per contact active set
    for (int outer = 0; outer < 40; ++outer) {
        // Find exact consistent clutch mode for current contact active set
        int bestCm = -1;
        double bestErr = 1e100;
        V12 bestX = X;
        std::vector<V3> bestU = u;
        Eigen::Vector2d bestQ = Q;
        for (int cm = 0; cm < 8; ++cm) {
            V12 Xt; std::vector<V3> ut(N); Eigen::Vector2d Qt;
            solveActiveLinear(mode, cm, Xt, ut, Qt);
            if (Qt.minCoeff() < -1e-9) continue;
            Qt = Qt.cwiseMax(0.0);
            Eigen::Vector2d e0 = Eigen::Vector2d(cl.trial[0], cl.trial[1]) + cl.dt * (G * Xt);
            double sl = std::max(0.0, ((Qt[0] + Qt[1]) / cl.dt - 85.0) / 120.0 - cl.paid);
            if ((sl > 1e-11) != bool(cm & 4)) continue;
            Eigen::Vector2d E(std::max(0.0, e0[0] - sl), std::max(0.0, e0[1] - sl));
            double err = (Qt - 3200.0 * cl.dt * E).squaredNorm();
            if (err < bestErr) {
                bestErr = err; bestCm = cm; bestX = Xt; bestU = std::move(ut); bestQ = Qt;
            }
            if (err < 1e-24) break;
        }
        X = bestX; u = std::move(bestU); Q = bestQ; clutchMode = bestCm;

        int changed = 0;
        for (size_t i = 0; i < N; ++i) {
            const Site& s = sites[i];
            for (int j = 0; j < 2; ++j) {
                if (!s.resistance[j]) continue;
                V3 Uj = X.segment<3>(6*j) + X.segment<3>(6*j+3).cross(v3(s.arm[j]));
                double wp = (Uj - u[i]).dot(v3(s.tangent[j]));
                double ax = s.drag[j] * wp;
                double cap = s.yieldCap[j];
                int nxt = 0;
                if (ax > cap + 1e-12) nxt = 1;
                else if (ax < -cap - 1e-12) nxt = -1;
                else if (std::abs(ax) >= cap - 1e-12 && mode[i][j] != 0 && (ax * mode[i][j] > 0)) nxt = mode[i][j];
                if (nxt != mode[i][j]) { mode[i][j] = nxt; ++changed; }
            }
        }
        if (changed == 0) break;
    }

    cl.tension = {Q[0], Q[1]};
    for (size_t i = 0; i < N; ++i) {
        const Site& s = sites[i];
        for (int j = 0; j < 2; ++j) {
            if (!s.resistance[j]) { impulses[i][j] = V(); continue; }
            V3 t = v3(s.tangent[j]);
            V3 Uj = X.segment<3>(6*j) + X.segment<3>(6*j+3).cross(v3(s.arm[j]));
            V3 w = Uj - u[i];
            double wp = w.dot(t);
            V3 wperp = w - wp * t;
            double ax = std::clamp(double(s.drag[j]) * wp, -double(s.yieldCap[j]), double(s.yieldCap[j]));
            V3 p = double(s.mass) * double(s.resistance[j]) * (wperp + ax * t);
            impulses[i][j] = V(float(p.x()), float(p.y()), float(p.z()));
        }
    }
}
}
