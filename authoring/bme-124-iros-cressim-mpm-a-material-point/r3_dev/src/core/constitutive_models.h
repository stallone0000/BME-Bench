// BSD-3-Clause. Full notice in the accompanying UPSTREAM-LICENSE.
#pragma once
#include "shape_functions.h"
#include <algorithm>
#include <cmath>
namespace tissue {
    CR_CUDA_HOST CR_CUDA_DEVICE CR_FORCE_INLINE void computeNeoHookeanStress(
        const Mat3x3f &gradientDeformationTensor,
        const float &lambda,
        const float &mu,
        Mat3x3f &particleStressTensor)
    {
        float J = gradientDeformationTensor.determinant();
        if (J < 1e-6)
            J = 1e-6;
        const Mat3x3f b = gradientDeformationTensor * gradientDeformationTensor.transpose(); // Left Cauchy-Green tensor

        // Convert to Kirchhoff stress
        particleStressTensor = mu * (b - Mat3x3f::Identity()) + Mat3x3f::Scalar(lambda * log(J)); // Convert to Kirchhoff stress
    }
}

// Extension point
namespace tissue {
M computeStress(const M& F, M& memory, float& peakStrain, float mu, float fraction, float retention) {
    double f00=F(0,0), f01=F(0,1), f02=F(0,2);
    double f10=F(1,0), f11=F(1,1), f12=F(1,2);
    double f20=F(2,0), f21=F(2,1), f22=F(2,2);
    double det = f00*(f11*f22 - f12*f21) - f01*(f10*f22 - f12*f20) + f02*(f10*f21 - f11*f20);
    double J = std::max(det, 1e-6);
    double trb = f00*f00+f01*f01+f02*f02 + f10*f10+f11*f11+f12*f12 + f20*f20+f21*f21+f22*f22;
    double W = std::max(0.0, 0.5*(trb - 3.0) - std::log(J));
    if (float(W) > peakStrain) peakStrain = float(W);
    double excess = std::max(0.0, double(peakStrain) - 0.0004);
    double damage = 0.50 * (1.0 - std::exp(-excess / 0.0018));
    float scale = float(1.0 - damage);
    M intact, vol;
    computeNeoHookeanStress(F, 0.0f, mu, intact);
    M branch = scale * intact;
    M result = branch + M::Scalar(3.0f * mu * std::log(float(J))) - fraction * memory;
    memory = retention * memory + (1.0f - retention) * branch;
    return result;
}
}
