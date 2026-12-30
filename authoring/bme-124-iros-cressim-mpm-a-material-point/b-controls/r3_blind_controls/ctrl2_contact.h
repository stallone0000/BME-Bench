// Control 2 contact stub: uncoupled explicit penalty ignoring simultaneous rigid-body inertia and clutch coupling.
#pragma once
#include "shape_functions.h"
#include <algorithm>
namespace tissue {
    CR_FORCE_INLINE CR_CUDA_HOST CR_CUDA_DEVICE Vec3f computeVelocityAtRigidBody(
        const Vec3f &linearVelocity, const Vec3f &angularVelocity, const Vec3f &worldRelativePosition) {
        return linearVelocity + angularVelocity.cross(worldRelativePosition);
    }
    template <bool IsCuda>
    CR_FORCE_INLINE CR_CUDA_HOST CR_CUDA_DEVICE void addMomentumToRigidBody(
        const Vec3f &momentum, const Vec3f &localPosition, float4 &shapeForce, float4 &shapeTorque) {
        shapeForce += momentum;
        shapeTorque += localPosition.cross(momentum);
    }
}
namespace tissue {
void resolveRigidCollision(const Pair& tools, const std::vector<Site>& sites,
                           std::vector<Impulses>& impulses) {
    tools[0].clutch.tension = {0.0, 0.0};
    for (size_t i = 0; i < sites.size(); ++i) {
        for (int j = 0; j < 2; ++j) {
            if (sites[i].resistance[j] <= 0.0f) {
                impulses[i][j] = V(0, 0, 0);
                continue;
            }
            V U = tools[j].free.v + tools[j].free.w.cross(sites[i].arm[j]);
            V w = U - sites[i].v;
            float r = sites[i].resistance[j];
            impulses[i][j] = w * (sites[i].mass * r / (1.0f + r));
        }
    }
}
}
