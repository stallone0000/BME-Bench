// BSD-3-Clause. Full notice in the accompanying UPSTREAM-LICENSE.
#pragma once
#include "shape_functions.h"
namespace tissue {
    CR_FORCE_INLINE CR_CUDA_HOST CR_CUDA_DEVICE void mlsMpmParticleToGrid(
        const float integrationStepSize,
        const Vec3f &gravity,
        const Vec3f &gridBoundMin,
        const float invCellSize,
        const float cellSize,
        const Vec3i &numNodesPerDim,
        const float4 &particlePositionMass,
        const float initialVolume,
        const Mat3x3f &gradientDeformationTensor,
        const Mat3x3f &particleAffineMomentum,
        const Mat3x3f &stress,
        Vec3f &particleVelocity,
        float4 *CR_RESTRICT nodeMomentumVelocityMass)
    {
        Mat3x3f weights;

        // Weights
        const Vec3f scaledPos = ( particlePositionMass - gridBoundMin) * invCellSize;
        const Vec3i baseCoord = ( scaledPos - Vec3f(0.5f)).cast<int>(); // Lower-left
        const Vec3f fx = scaledPos - baseCoord.cast<float>();

        // Weights
        computeQuadraticBSplineWeights(fx, weights);

        // Particle external force (gravity only)
        particleVelocity += gravity * integrationStepSize;

        // Note: the stress is Kirchhoff
        const Mat3x3f V_M_stress_Increment = -integrationStepSize * 4 * invCellSize * invCellSize * initialVolume * stress;
        const float particleMass = particlePositionMass.w;
        const Mat3x3f affine = V_M_stress_Increment + particleAffineMomentum * particleMass;

        for (int i = 0; i < 3; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                for (int k = 0; k < 3; k++)
                {
                    Vec3i nodeCoord = baseCoord + Vec3i(i, j, k);
                    if (nodeCoord.x() < 0 || nodeCoord.x() >= numNodesPerDim.x() ||
                        nodeCoord.y() < 0 || nodeCoord.y() >= numNodesPerDim.y() ||
                        nodeCoord.z() < 0 || nodeCoord.z() >= numNodesPerDim.z())
                    {
                        continue;
                    }

                    const Vec3f nodeParticleDistance = (Vec3f(i, j, k) - fx) * cellSize;

                    const int nodeIdx = nodeCoord.x() + nodeCoord.y() * numNodesPerDim.x() + nodeCoord.z() * numNodesPerDim.x() * numNodesPerDim.y();

                    const float weight = weights(i, 0) * weights(j, 1) * weights(k, 2);

                    // Scatter mass
                    const float weightedMass = weight * particleMass;

                    nodeMomentumVelocityMass[nodeIdx].w += weightedMass;
                    nodeMomentumVelocityMass[nodeIdx] += (particleVelocity * particleMass + affine * nodeParticleDistance) * weight;
                }
            }
        }
    }

    CR_FORCE_INLINE CR_CUDA_HOST CR_CUDA_DEVICE void mlsMpmGridToParticle(
        const Vec3f gridBoundMin,
        const float invCellSize,
        const float cellSize,
        const Vec3i numNodesPerDim,
        const float integrationStepSize,
        const float4 *CR_RESTRICT nodeMomentumVelocityMass,
        float4 &particlePositionMass,
        Vec3f &particleVelocity,
        Mat3x3f &gradientDeformationTensor,
        Mat3x3f &particleAffineMomentum)
    {
        Vec3f scaledPos = (particlePositionMass - gridBoundMin) * invCellSize;
        Vec3i baseCoord = (scaledPos - Vec3f(0.5f)).cast<int>();
        Vec3f fx = scaledPos - baseCoord.cast<float>();

        Mat3x3f weights;
        computeQuadraticBSplineWeights(fx, weights);

        Vec3f particleVelocityCumulation;
        Mat3x3f affineMomentumCumulation;
        for (int i = 0; i < 3; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                for (int k = 0; k < 3; k++)
                {
                    Vec3i nodeCoord = baseCoord + Vec3i(i, j, k);
                    if (nodeCoord.x() < 0 || nodeCoord.x() >= numNodesPerDim.x() ||
                        nodeCoord.y() < 0 || nodeCoord.y() >= numNodesPerDim.y() ||
                        nodeCoord.z() < 0 || nodeCoord.z() >= numNodesPerDim.z())
                    {
                        continue;
                    }

                    int nodeIdx = nodeCoord.x() + nodeCoord.y() * numNodesPerDim.x() + nodeCoord.z() * numNodesPerDim.x() * numNodesPerDim.y();
                    Vec3f nodeVel = nodeMomentumVelocityMass[nodeIdx];
                    Vec3f nodeParticleDistance = (Vec3f(i, j, k) - fx) * cellSize;

                    float weight = weights(i, 0) * weights(j, 1) * weights(k, 2);

                    // Update particle velocity in the PIC way
                    particleVelocityCumulation += nodeVel * weight;

                    // Update affine momentum
                    affineMomentumCumulation += Vec3f(nodeVel * weight).outerProduct(nodeParticleDistance);
                }
            }
        }
        // Update velocity
        particleVelocity = particleVelocityCumulation;

        // Update APIC affine momentum
        particleAffineMomentum = 4 * invCellSize * invCellSize * affineMomentumCumulation;

        // Position integration (symplectic)
        particlePositionMass += particleVelocity * integrationStepSize;
        // Update gradient deformation tensor F
        gradientDeformationTensor.leftMulInPlace(Mat3x3f::Identity() + particleAffineMomentum * integrationStepSize);
    }
}
