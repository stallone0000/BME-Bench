// BSD-3-Clause. Full notice in the accompanying UPSTREAM-LICENSE.
#pragma once
#include "shape_functions.h"
namespace tissue {
    CR_FORCE_INLINE CR_CUDA_HOST CR_CUDA_DEVICE Vec3f computeVelocityAtRigidBody(
        const Vec3f &linearVelocity,
        const Vec3f &angularVelocity,
        const Vec3f &worldRelativePosition)
    {
        Vec3f angularContribution = angularVelocity.cross(worldRelativePosition);

        return linearVelocity + angularContribution;
    }

    /**
     * Accumulate the momentum on the rigid body. Torques are converted to relative to the origin.
     */
    template <bool IsCuda>
    CR_FORCE_INLINE CR_CUDA_HOST CR_CUDA_DEVICE void addMomentumToRigidBody(
        const Vec3f &momentum,
        const Vec3f &localPosition,
        float4 &shapeForce,
        float4 &shapeTorque)
    {
        if constexpr (IsCuda)
        {
            atomicAdd(&shapeForce.x, momentum.x());
            atomicAdd(&shapeForce.y, momentum.y());
            atomicAdd(&shapeForce.z, momentum.z());

            Vec3f torque = localPosition.cross(momentum);
            atomicAdd(&shapeTorque.x, torque.x());
            atomicAdd(&shapeTorque.y, torque.y());
            atomicAdd(&shapeTorque.z, torque.z());
        }
        else
        {
            shapeForce += momentum;
            shapeTorque += localPosition.cross(momentum);
        }
    }
}

// Extension point
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
namespace tissue {
namespace {
using E3 = Eigen::Vector3d;
using M3 = Eigen::Matrix3d;
using V12 = Eigen::Matrix<double, 12, 1>;
using M12 = Eigen::Matrix<double, 12, 12>;
using M3x12 = Eigen::Matrix<double, 3, 12>;
using M2x12 = Eigen::Matrix<double, 2, 12>;

inline E3 toE(const V& a) { return E3(a[0], a[1], a[2]); }
inline V toV(const E3& a) { return V(float(a[0]), float(a[1]), float(a[2])); }
inline M3 crossMat(const E3& r) {
    M3 m;
    m << 0, r.z(), -r.y(),
        -r.z(), 0, r.x(),
         r.y(), -r.x(), 0;
    return m;
}

inline double huberPot(double s, double alpha, double cap) {
    double a = std::abs(s);
    double s0 = cap / alpha;
    if (a <= s0) return 0.5 * alpha * s * s;
    return cap * a - 0.5 * cap * s0;
}

struct SitePre {
    double mass;
    E3 v0;
    bool active[2];
    double r[2], d[2], cap[2];
    E3 t[2], arm[2];
    M3 Pperp[2], tt[2], Rang[2];
};

// Solve 3-variable strictly convex nodal equilibrium for fixed tool velocities U[0], U[1].
// Returns nodal velocity u, site potential energy, impulses per unit mass p_hat[2], and stick flags.
inline double solveNode(const SitePre& s, const E3 U[2], E3& u, E3 phat[2], bool stick[2]) {
    if (s.active[0] && !s.active[1]) {
        const E3& t = s.t[0];
        double w0p = (U[0] - s.v0).dot(t);
        E3 w0perp = (U[0] - s.v0) - w0p * t;
        E3 u_perp = (s.v0 - s.v0.dot(t)*t) + (s.r[0] / (1.0 + s.r[0])) * w0perp;
        double rd = s.r[0] * s.d[0];
        double c = s.r[0] * s.cap[0];
        double ax = (rd / (1.0 + rd)) * w0p;
        if (std::abs(ax) <= c) {
            stick[0] = true;
            u = u_perp + (s.v0.dot(t) + ax) * t;
            phat[0] = (s.r[0] / (1.0 + s.r[0])) * w0perp + ax * t;
        } else {
            stick[0] = false;
            double sgn = ax > 0 ? 1.0 : -1.0;
            u = u_perp + (s.v0.dot(t) + sgn * c) * t;
            phat[0] = (s.r[0] / (1.0 + s.r[0])) * w0perp + (sgn * c) * t;
        }
        phat[1].setZero();
        stick[1] = false;
        E3 w = U[0] - u;
        double wp = w.dot(t);
        E3 wpr = w - wp * t;
        return s.mass * (0.5 * (u - s.v0).squaredNorm()
                       + 0.5 * s.r[0] * wpr.squaredNorm()
                       + huberPot(wp, rd, c));
    }
    if (s.active[1] && !s.active[0]) {
        const E3& t = s.t[1];
        double w0p = (U[1] - s.v0).dot(t);
        E3 w0perp = (U[1] - s.v0) - w0p * t;
        E3 u_perp = (s.v0 - s.v0.dot(t)*t) + (s.r[1] / (1.0 + s.r[1])) * w0perp;
        double rd = s.r[1] * s.d[1];
        double c = s.r[1] * s.cap[1];
        double ax = (rd / (1.0 + rd)) * w0p;
        if (std::abs(ax) <= c) {
            stick[1] = true;
            u = u_perp + (s.v0.dot(t) + ax) * t;
            phat[1] = (s.r[1] / (1.0 + s.r[1])) * w0perp + ax * t;
        } else {
            stick[1] = false;
            double sgn = ax > 0 ? 1.0 : -1.0;
            u = u_perp + (s.v0.dot(t) + sgn * c) * t;
            phat[1] = (s.r[1] / (1.0 + s.r[1])) * w0perp + (sgn * c) * t;
        }
        phat[0].setZero();
        stick[0] = false;
        E3 w = U[1] - u;
        double wp = w.dot(t);
        E3 wpr = w - wp * t;
        return s.mass * (0.5 * (u - s.v0).squaredNorm()
                       + 0.5 * s.r[1] * wpr.squaredNorm()
                       + huberPot(wp, rd, c));
    }
    // Both tools active on shared node: solve strictly convex 3D problem via Semismooth Newton.
    M3 Hbase = M3::Identity() + s.r[0]*s.Pperp[0] + s.r[1]*s.Pperp[1];
    E3 rhsBase = s.v0 + s.r[0]*s.Pperp[0]*U[0] + s.r[1]*s.Pperp[1]*U[1];
    // Start with linear stick guess
    M3 H0 = Hbase + (s.r[0]*s.d[0])*s.tt[0] + (s.r[1]*s.d[1])*s.tt[1];
    E3 rhs0 = rhsBase + (s.r[0]*s.d[0])*s.tt[0]*U[0] + (s.r[1]*s.d[1])*s.tt[1]*U[1];
    u = H0.ldlt().solve(rhs0);
    for (int it = 0; it < 12; ++it) {
        M3 H = Hbase;
        E3 grad = u - s.v0;
        for (int j = 0; j < 2; ++j) {
            E3 w = U[j] - u;
            double wp = w.dot(s.t[j]);
            double rd = s.r[j] * s.d[j];
            double c = s.r[j] * s.cap[j];
            double ax = rd * wp;
            E3 p = s.r[j] * (w - wp * s.t[j]);
            if (std::abs(ax) < c) {
                stick[j] = true;
                p += ax * s.t[j];
                H += rd * s.tt[j];
            } else {
                stick[j] = false;
                p += (ax > 0 ? c : -c) * s.t[j];
            }
            phat[j] = p;
            grad -= p;
        }
        if (grad.squaredNorm() < 1e-26) break;
        E3 du = -H.ldlt().solve(grad);
        // Evaluate exact 3D nodal potential for line search if needed
        auto pot = [&](const E3& uu) {
            double val = 0.5 * (uu - s.v0).squaredNorm();
            for (int j = 0; j < 2; ++j) {
                E3 w = U[j] - uu;
                double wp = w.dot(s.t[j]);
                val += 0.5 * s.r[j] * (w - wp * s.t[j]).squaredNorm()
                     + huberPot(wp, s.r[j]*s.d[j], s.r[j]*s.cap[j]);
            }
            return val;
        };
        double f0 = pot(u), slope = grad.dot(du), alpha = 1.0;
        while (alpha > 1e-6 && pot(u + alpha * du) > f0 + 1e-4 * alpha * slope) alpha *= 0.5;
        u += alpha * du;
    }
    double val = 0.5 * (u - s.v0).squaredNorm();
    for (int j = 0; j < 2; ++j) {
        E3 w = U[j] - u;
        double wp = w.dot(s.t[j]);
        double rd = s.r[j] * s.d[j];
        double c = s.r[j] * s.cap[j];
        double ax = rd * wp;
        stick[j] = (std::abs(ax) < c);
        double axc = std::clamp(ax, -c, c);
        phat[j] = s.r[j] * (w - wp * s.t[j]) + axc * s.t[j];
        val += 0.5 * s.r[j] * (w - wp * s.t[j]).squaredNorm() + huberPot(wp, rd, c);
    }
    return s.mass * val;
}

inline double evalClutch(const Clutch& c, const M2x12& G, const V12& X,
                         Eigen::Vector2d& Q, double& delta,
                         V12* gradOut, M12* hessOut) {
    const double dt = c.dt;
    const double k = 3200.0, y0 = 85.0, h = 120.0;
    Eigen::Vector2d e0 = Eigen::Vector2d(c.trial[0], c.trial[1]) + dt * (G * X);
    double yth = y0 + h * c.paid;
    double e0p = std::max(0.0, e0[0]), e1p = std::max(0.0, e0[1]);
    delta = 0.0;
    if (k * (e0p + e1p) > yth) {
        double hi = std::max(e0[0], e0[1]);
        double lo = std::min(e0[0], e0[1]);
        double d2 = (k * (e0[0] + e0[1]) - yth) / (2.0 * k + h);
        if (d2 < lo) {
            delta = std::max(0.0, d2);
        } else {
            double d1 = (k * hi - yth) / (k + h);
            delta = std::max(0.0, d1);
        }
    }
    Eigen::Vector2d E(std::max(0.0, e0[0] - delta), std::max(0.0, e0[1] - delta));
    Q = (dt * k) * E;
    double pot = 0.5 * k * (E[0]*E[0] + E[1]*E[1])
               + y0 * delta + 0.5 * h * ((c.paid + delta)*(c.paid + delta) - c.paid*c.paid);
    if (gradOut) *gradOut += G.transpose() * Q;
    if (hessOut) {
        Eigen::Vector2d act(E[0] > 0.0 ? 1.0 : 0.0, E[1] > 0.0 ? 1.0 : 0.0);
        Eigen::Matrix2d Kc = k * act.asDiagonal();
        if (delta > 0.0 && act.sum() > 0.0) {
            double r = k / (h + k * act.sum());
            Kc -= (k * r) * (act * act.transpose());
        }
        hessOut->noalias() += (dt * dt) * (G.transpose() * Kc * G);
    }
    return pot;
}
} // namespace

void resolveRigidCollision(const Pair& tools, const std::vector<Site>& sites,
                           std::vector<Impulses>& impulses) {
    V12 Mdiag, Xfree;
    for (int j = 0; j < 2; ++j) {
        Mdiag.segment<3>(6*j).setConstant(tools[j].mass);
        Mdiag.segment<3>(6*j+3) = toE(tools[j].inertia);
        Xfree.segment<3>(6*j) = toE(tools[j].free.v);
        Xfree.segment<3>(6*j+3) = toE(tools[j].free.w);
    }
    const Clutch& clutch = tools[0].clutch;
    M2x12 G;
    for (int l = 0; l < 2; ++l) {
        for (int j = 0; j < 2; ++j) {
            E3 d = (j ? 1.0 : -1.0) * toE(clutch.direction[l]);
            G.block<1,3>(l, 6*j) = d.transpose();
            G.block<1,3>(l, 6*j+3) = toE(clutch.arm[l][j]).cross(d).transpose();
        }
    }
    std::vector<SitePre> pre(sites.size());
    for (size_t i = 0; i < sites.size(); ++i) {
        const Site& s = sites[i];
        auto& p = pre[i];
        p.mass = s.mass;
        p.v0 = toE(s.v);
        for (int j = 0; j < 2; ++j) {
            p.active[j] = s.resistance[j] > 0;
            p.r[j] = s.resistance[j];
            p.d[j] = s.drag[j];
            p.cap[j] = s.yieldCap[j];
            p.t[j] = toE(s.tangent[j]);
            p.arm[j] = toE(s.arm[j]);
            p.tt[j] = p.t[j] * p.t[j].transpose();
            p.Pperp[j] = M3::Identity() - p.tt[j];
            p.Rang[j] = crossMat(p.arm[j]);
        }
    }

    auto eval = [&](const V12& X, V12* grad, M12* hess,
                    std::vector<Impulses>* outImp, Eigen::Vector2d* outQ) {
        V12 dX = X - Xfree;
        double pot = 0.5 * dX.dot(Mdiag.cwiseProduct(dX));
        if (grad) *grad = Mdiag.cwiseProduct(dX);
        if (hess) *hess = Mdiag.asDiagonal();
        Eigen::Vector2d Q;
        double delta = 0.0;
        pot += evalClutch(clutch, G, X, Q, delta, grad, hess);
        if (outQ) *outQ = Q;

        E3 v[2] = {X.segment<3>(0), X.segment<3>(6)};
        E3 w[2] = {X.segment<3>(3), X.segment<3>(9)};
        for (size_t i = 0; i < pre.size(); ++i) {
            const auto& s = pre[i];
            E3 U[2];
            for (int j = 0; j < 2; ++j)
                if (s.active[j]) U[j] = v[j] + w[j].cross(s.arm[j]);
            E3 u, phat[2];
            bool stick[2];
            pot += solveNode(s, U, u, phat, stick);
            if (outImp) {
                (*outImp)[i][0] = s.active[0] ? toV(s.mass * phat[0]) : V();
                (*outImp)[i][1] = s.active[1] ? toV(s.mass * phat[1]) : V();
            }
            if (grad) {
                for (int j = 0; j < 2; ++j) {
                    if (!s.active[j]) continue;
                    E3 imp = s.mass * phat[j];
                    grad->segment<3>(6*j) += imp;
                    grad->segment<3>(6*j+3) += s.arm[j].cross(imp);
                }
            }
            if (hess) {
                M3 Deff[2];
                M3 Hn = M3::Identity();
                for (int j = 0; j < 2; ++j) {
                    if (!s.active[j]) { Deff[j].setZero(); continue; }
                    Deff[j] = s.r[j] * s.Pperp[j];
                    if (stick[j]) Deff[j] += (s.r[j] * s.d[j]) * s.tt[j];
                    Hn += Deff[j];
                }
                M3 HnInv = Hn.inverse();
                for (int j = 0; j < 2; ++j) {
                    if (!s.active[j]) continue;
                    M3 Wj = s.mass * Deff[j];
                    M3 Cj = Wj * HnInv;
                    M3 self = Wj - Cj * Deff[j];
                    M3 selfA = self * s.Rang[j];
                    int o = 6 * j;
                    hess->block<3,3>(o, o) += self;
                    hess->block<3,3>(o, o+3) += selfA;
                    hess->block<3,3>(o+3, o) += selfA.transpose();
                    hess->block<3,3>(o+3, o+3).noalias() += s.Rang[j].transpose() * selfA;
                    if (j == 1 && s.active[0]) {
                        M3 cross = -Cj * Deff[0];
                        M3 crossA0 = cross * s.Rang[0];
                        M3 A1Tcross = s.Rang[1].transpose() * cross;
                        M3 A1TcrossA0 = A1Tcross * s.Rang[0];
                        hess->block<3,3>(6, 0) += cross;
                        hess->block<3,3>(6, 3) += crossA0;
                        hess->block<3,3>(9, 0) += A1Tcross;
                        hess->block<3,3>(9, 3) += A1TcrossA0;
                        hess->block<3,3>(0, 6) += cross.transpose();
                        hess->block<3,3>(3, 6) += crossA0.transpose();
                        hess->block<3,3>(0, 9) += A1Tcross.transpose();
                        hess->block<3,3>(3, 9) += A1TcrossA0.transpose();
                    }
                }
            }
        }
        return pot;
    };

    V12 X = Xfree;
    V12 grad;
    M12 hess;
    for (int it = 0; it < 25; ++it) {
        double f0 = eval(X, &grad, &hess, nullptr, nullptr);
        if (grad.cwiseAbs().maxCoeff() < 1e-10) break;
        V12 step = -hess.ldlt().solve(grad);
        double slope = grad.dot(step);
        if (slope >= 0) step = -grad;
        double alpha = 1.0;
        while (alpha > 1e-8) {
            double f1 = eval(X + alpha * step, nullptr, nullptr, nullptr, nullptr);
            if (f1 <= f0 + 1e-4 * alpha * slope) break;
            alpha *= 0.5;
        }
        X += alpha * step;
    }
    Eigen::Vector2d Q;
    eval(X, nullptr, nullptr, &impulses, &Q);
    clutch.tension = {Q[0], Q[1]};
}
}
