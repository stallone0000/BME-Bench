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

#include <Eigen/Cholesky>
#include <Eigen/LU>

namespace tissue {
namespace {
using Vector3 = Eigen::Vector3d;
using Matrix3 = Eigen::Matrix3d;
using TwistVector = Eigen::Matrix<double, 12, 1>;
using SystemMatrix = Eigen::Matrix<double, 12, 12>;
using AttachmentMatrix = Eigen::Matrix<double, 12, 2>;

Vector3 worldVector(const V& v) {
    return {v.x(), v.y(), v.z()};
}

Matrix3 angularMap(const V& r) {
    Matrix3 map;
    map << 0, r.z(), -r.y(), -r.z(), 0, r.x(), r.y(), -r.x(), 0;
    return map;
}

struct NodalResponse {
    Matrix3 drag[2];
    Matrix3 velocityResponse;
};

Eigen::Vector2d solveClutch(const Clutch& clutch, const Eigen::Matrix2d& compliance,
                            const Eigen::Vector2d& extension) {
    const double dt = clutch.dt;
    const double yield = dt * (85 + 120 * clutch.paid);
    const double releaseCompliance = 1 / (120 * dt);
    const Eigen::Matrix2d elastic =
        Eigen::Matrix2d::Identity() / (3200 * dt) + dt * compliance;
    for (int slip = 0; slip < 2; ++slip) {
        const Eigen::Matrix2d matrix = elastic.array() + slip * releaseCompliance;
        const Eigen::Vector2d rhs = extension.array() + slip * yield * releaseCompliance;
        for (int active = 0; active < 4; ++active) {
            Eigen::Vector2d q = Eigen::Vector2d::Zero();
            if (active == 3) {
                q = matrix.inverse() * rhs;
            } else if (active) {
                const int limb = active - 1;
                q[limb] = rhs[limb] / matrix(limb, limb);
            }
            const Eigen::Vector2d gap = matrix * q - rhs;
            const double excess = q.sum() - yield;
            constexpr double tolerance = 1.e-11;
            if (q.minCoeff() >= -tolerance && gap.minCoeff() >= -tolerance &&
                (slip ? excess >= -tolerance : excess <= tolerance)) {
                return q.cwiseMax(0);
            }
        }
    }
    return Eigen::Vector2d::Zero();
}
}

void resolveRigidCollision(const Pair& tools, const std::vector<Site>& sites,
                           std::vector<Impulses>& impulses) {
    TwistVector inertia, free;
    for (int j = 0; j < 2; ++j) {
        inertia.segment<3>(6*j).setConstant(tools[j].mass);
        inertia.segment<3>(6*j+3) = worldVector(tools[j].inertia);
        free.segment<3>(6*j) = worldVector(tools[j].free.v);
        free.segment<3>(6*j+3) = worldVector(tools[j].free.w);
    }
    SystemMatrix system = inertia.asDiagonal();
    TwistVector rhs = inertia.cwiseProduct(free);

    // Eliminate each nodal velocity before assembling the rigid system.
    std::vector<NodalResponse> response(sites.size());
    for (size_t i = 0; i < sites.size(); ++i) {
        const Site& s = sites[i];
        auto& local = response[i];
        Matrix3 angular[2];
        for (int j = 0; j < 2; ++j) {
            angular[j] = angularMap(s.arm[j]);
            const Vector3 axis = worldVector(s.tangent[j]);
            local.drag[j] = s.resistance[j] *
                (Matrix3::Identity() + (double(s.drag[j]) - 1) * axis * axis.transpose());
        }
        local.velocityResponse =
            (Matrix3::Identity() + local.drag[0] + local.drag[1]).inverse();
        const Vector3 incoming = local.velocityResponse * worldVector(s.v);
        for (int j = 0; j < 2; ++j) {
            if (!s.resistance[j]) continue;
            const int offset = 6*j;
            const Matrix3 weighted = double(s.mass) * local.drag[j];
            const Matrix3 coupled = weighted * local.velocityResponse;
            const Vector3 source = weighted * incoming;
            rhs.segment<3>(offset) += source;
            rhs.segment<3>(offset+3).noalias() += angular[j].transpose() * source;

            const Matrix3 self = weighted - coupled * local.drag[j];
            const Matrix3 selfAngular = self * angular[j];
            system.block<3,3>(offset, offset) += self;
            system.block<3,3>(offset+3, offset).noalias() += selfAngular.transpose();
            system.block<3,3>(offset+3, offset+3).noalias() +=
                angular[j].transpose() * selfAngular;
            if (j == 1 && s.resistance[0]) {
                const Matrix3 cross = -coupled * local.drag[0];
                const Matrix3 crossAngular = cross * angular[0];
                system.block<3,3>(6, 0) += cross;
                system.block<3,3>(6, 3) += crossAngular;
                system.block<3,3>(9, 0).noalias() += angular[1].transpose() * cross;
                system.block<3,3>(9, 3).noalias() += angular[1].transpose() * crossAngular;
            }
        }
    }

    const Clutch& clutch = tools[0].clutch;
    AttachmentMatrix attachment;
    for (int l = 0; l < 2; ++l) {
        for (int j = 0; j < 2; ++j) {
            const Vector3 direction = (j ? -1. : 1.) * worldVector(clutch.direction[l]);
            attachment.block<3,1>(6*j,l) = direction;
            attachment.block<3,1>(6*j+3,l) =
                angularMap(clutch.arm[l][j]).transpose() * direction;
        }
    }

    Eigen::LLT<SystemMatrix> factor(system);
    const TwistVector base = factor.solve(rhs);
    const AttachmentMatrix transfer = factor.solve(attachment);
    const Eigen::Vector2d extension =
        Eigen::Vector2d(clutch.trial[0], clutch.trial[1]) -
        clutch.dt * attachment.transpose() * base;
    const Eigen::Vector2d tension = solveClutch(clutch, attachment.transpose()*transfer, extension);
    clutch.tension = {tension[0], tension[1]};
    const TwistVector final = base + transfer*tension;

    for (size_t i = 0; i < sites.size(); ++i) {
        const Site& s = sites[i];
        const auto& local = response[i];
        const Vector3 initial = worldVector(s.v);
        Vector3 relative[2];
        for (int j = 0; j < 2; ++j) {
            relative[j] = final.segment<3>(6*j) +
                angularMap(s.arm[j])*final.segment<3>(6*j+3) - initial;
        }
        const Vector3 change = local.velocityResponse *
            (local.drag[0]*relative[0] + local.drag[1]*relative[1]);
        for (int j = 0; j < 2; ++j) {
            const Vector3 p = double(s.mass) * local.drag[j] * (relative[j] - change);
            impulses[i][j] = V(p.x(), p.y(), p.z());
        }
    }
}
}
