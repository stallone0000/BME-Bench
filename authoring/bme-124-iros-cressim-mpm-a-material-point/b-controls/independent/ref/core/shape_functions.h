// BSD-3-Clause. Full notice in the accompanying UPSTREAM-LICENSE.
#ifndef CR_SHAPE_FUNCTIONS_H
#define CR_SHAPE_FUNCTIONS_H

#include "vec3.h"
#include "mat33.h"
#include "preprocessor.h"

namespace tissue
{
    /**
     * @brief Quadratic B-spline interpolation weights
     */
    CR_CUDA_HOST CR_CUDA_DEVICE CR_FORCE_INLINE static void computeQuadraticBSplineWeights(const Vec3f &fx, Mat3x3f &w)
    {
        w(0, 0) = 0.5f * powf(1.5f - fx.x(), 2);
        w(1, 0) = 0.75f - powf(fx.x() - 1.0f, 2);
        w(2, 0) = 0.5f * powf(fx.x() - 0.5f, 2);

        w(0, 1) = 0.5f * powf(1.5f - fx.y(), 2);
        w(1, 1) = 0.75f - powf(fx.y() - 1.0f, 2);
        w(2, 1) = 0.5f * powf(fx.y() - 0.5f, 2);

        w(0, 2) = 0.5f * powf(1.5f - fx.z(), 2);
        w(1, 2) = 0.75f - powf(fx.z() - 1.0f, 2);
        w(2, 2) = 0.5f * powf(fx.z() - 0.5f, 2);
    }

    /**
     * @brief Quadratic B-spline interpolation weights gradient
     */
    CR_CUDA_HOST CR_CUDA_DEVICE CR_FORCE_INLINE static void computeQuadraticBSplineWeightGradients(const Vec3f &fx, Mat3x3f &dw)
    {
        dw(0, 0) = fx.x() - 1.5;
        dw(1, 0) = 2.0f * (1.0f - fx.x());
        dw(2, 0) = fx.x() - 0.5f;

        dw(0, 1) = fx.y() - 1.5;
        dw(1, 1) = 2.0f * (1.0f - fx.y());
        dw(2, 1) = fx.y() - 0.5f;

        dw(0, 2) = fx.z() - 1.5;
        dw(1, 2) = 2.0f * (1.0f - fx.z());
        dw(2, 2) = fx.z() - 0.5f;
    }
}

#endif // !SHAPE_FUNCTIONS_H
