// BSD-3-Clause. Full notice in the accompanying UPSTREAM-LICENSE.
#pragma once
#include "shape_functions.h"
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

namespace tissue {
M computeStress(const M& F,M& history,float mu,float f,float r){
 M elastic,shear;
 computeNeoHookeanStress(F,3*mu,mu,elastic);
 computeNeoHookeanStress(F,0,mu,shear);
 M result=elastic-f*history;
 history=r*history+(1-r)*shear;
 return result;
}
}
