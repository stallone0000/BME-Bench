// BSD-3-Clause. Full notice in the accompanying UPSTREAM-LICENSE.
#pragma once
#include "shape_functions.h"
#include <Eigen/Cholesky>
#include <Eigen/LU>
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
namespace tissue {
void resolveRigidCollision(const Pair& tools, const std::vector<Site>& sites,
                           std::vector<Impulses>& impulses) {
    using Eigen::Matrix3d;
    using Eigen::Vector3d;
    using Map = Eigen::Matrix<double,3,6>;
    using System = Eigen::Matrix<double,12,12>;
    using Twists = Eigen::Matrix<double,12,1>;

    const auto vector = [](const V& v) { return Vector3d(v.x(), v.y(), v.z()); };
    const auto velocityMap = [](const V& r) {
        Map map;
        map << 1, 0, 0, 0, r.z(), -r.y(),
               0, 1, 0, -r.z(), 0, r.x(),
               0, 0, 1, r.y(), -r.x(), 0;
        return map;
    };
    const Matrix3d identity = Matrix3d::Identity();
    struct Node {
        Matrix3d self[2], cross;
    };
    std::vector<Node> nodes(sites.size());
    System system = System::Zero();
    Twists rhs;
    for (int j = 0; j < 2; ++j) {
        const auto& body = tools[j];
        system.diagonal().segment<3>(6*j).setConstant(body.mass);
        system.diagonal().segment<3>(6*j+3) = vector(body.inertia);
        rhs.segment<3>(6*j) = body.mass * vector(body.free.v);
        rhs.segment<3>(6*j+3) = vector(body.inertia).cwiseProduct(vector(body.free.w));
    }

    // Eliminate the nodal velocity locally. The remaining unknowns are the
    // two final body twists, with each nodal block scaled by its mass.
    for (size_t i = 0; i < sites.size(); ++i) {
        const auto& site = sites[i];
        auto& node = nodes[i];
        const bool coupled = site.resistance[0] > 0 && site.resistance[1] > 0;
        if (coupled) {
            Matrix3d drag[2];
            for (int j = 0; j < 2; ++j) {
                const auto tangent = vector(site.tangent[j]);
                const double r = site.resistance[j];
                drag[j] = r * identity + (r * (site.drag[j]-1.)) * tangent * tangent.transpose();
            }
            const Matrix3d inverse = (identity + drag[0] + drag[1]).inverse();
            const Matrix3d first = drag[0] * inverse;
            const Matrix3d second = drag[1] * inverse;
            node.self[0] = drag[0] - first * drag[0];
            node.self[1] = drag[1] - second * drag[1];
            node.cross = -first * drag[1];

            const Map a = velocityMap(site.arm[0]);
            const Map b = velocityMap(site.arm[1]);
            system.block<6,6>(6,0).noalias() += site.mass * b.transpose() * node.cross.transpose() * a;
            rhs.head<6>().noalias() += site.mass * a.transpose() * node.cross * vector(site.v);
            rhs.tail<6>().noalias() += site.mass * b.transpose() * node.cross.transpose() * vector(site.v);
        }
        for (int j = 0; j < 2; ++j) {
            const double r = site.resistance[j];
            if (r == 0) continue;
            if (!coupled) {
                const double transverse = r / (1. + r);
                const double axial = r * site.drag[j] / (1. + r * site.drag[j]);
                const auto tangent = vector(site.tangent[j]);
                node.self[j] = transverse * identity + (axial-transverse) * tangent * tangent.transpose();
            }
            const Map map = velocityMap(site.arm[j]);
            const Eigen::Matrix<double,6,3> block = site.mass * map.transpose() * node.self[j];
            system.block<6,6>(6*j,6*j).noalias() += block * map;
            rhs.segment<6>(6*j).noalias() += block * vector(site.v);
        }
    }

    const Twists twist = system.llt().solve(rhs);
    for (size_t i = 0; i < sites.size(); ++i) {
        const auto& site = sites[i];
        const auto& node = nodes[i];
        Vector3d relative[2], exchange[2];
        for (int j = 0; j < 2; ++j) {
            impulses[i][j] = V();
            if (site.resistance[j] == 0) continue;
            relative[j] = velocityMap(site.arm[j]) * twist.segment<6>(6*j) - vector(site.v);
            exchange[j] = node.self[j] * relative[j];
        }
        if (site.resistance[0] > 0 && site.resistance[1] > 0) {
            exchange[0].noalias() += node.cross * relative[1];
            exchange[1].noalias() += node.cross.transpose() * relative[0];
        }
        for (int j = 0; j < 2; ++j) {
            if (site.resistance[j] == 0) continue;
            const Vector3d impulse = site.mass * exchange[j];
            impulses[i][j] = V(impulse.x(), impulse.y(), impulse.z());
        }
    }
}
}
