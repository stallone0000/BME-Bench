// BSD-3-Clause. Full notice in the accompanying UPSTREAM-LICENSE.
#pragma once
#include "shape_functions.h"
namespace tissue {

inline float arc(Vec3f localPosition, float4 params0, Vec3f* tangentDirection) {
    constexpr float CR_EPS=1.1920929e-7f;
    float4 sdfGradientDistance;
    // An arc is located on the X-Z plane, centered at origin with unit radius
    // The arc starts at params0.x, and ends at params0.y in radian
    // Must be within (-pi, pi)
    // Points that do not project on the arc are discarded.
    float angleLower = params0.x;
    float angleUpper = params0.y;

    float pointAngle = atan2f(localPosition.z(), localPosition.x());

    if (pointAngle < angleLower || pointAngle > angleUpper)
    {
        sdfGradientDistance.x = 0;
        sdfGradientDistance.y = 1;
        sdfGradientDistance.z = 0;
        sdfGradientDistance.w = nanf("0");
        return NAN;
    }

    Vec3f projectedPoint(cosf(pointAngle), 0, sinf(pointAngle));
    Vec3f projectionToPoint = localPosition - projectedPoint;
    float distance = projectionToPoint.norm();
    sdfGradientDistance = (projectionToPoint / fmaxf(distance, CR_EPS)).data;
    sdfGradientDistance.w = distance;
    if (tangentDirection)
    {
        tangentDirection->x() = -projectedPoint.z();
        tangentDirection->y() = 0;
        tangentDirection->z() = projectedPoint.x();
    }


    return sdfGradientDistance.w;
}
inline float strand(Vec3f localPosition, const float4* sdfGridData, Vec3f* tangentDirection) {
    constexpr float CR_EPS=1.1920929e-7f;
    constexpr float CR_MAX_F32=3.4028234e38f;
    constexpr int sdfDataOffset=-1, sdfDataSize=6;
    float4 sdfGradientDistance;
    // Loop over points and cast the query point to each line segment
    int closestSegmentPointIdx = 0;
    Vec3f closestPoint;
    float closestDistance = CR_MAX_F32;
    Vec3f point0;
    Vec3f point1;
    for (int p = sdfDataOffset + 1; p < sdfDataOffset + sdfDataSize - 1; ++p)
    {
        point0 = sdfGridData[p];
        point1 = sdfGridData[p + 1];
        Vec3f lineVec = point1 - point0;

        // Cast to point on line
        Vec3f pointVec = localPosition - point0;

        float t = pointVec.dot(lineVec) / lineVec.squaredNorm();
        t = fmaxf(0.0f, fminf(1.0f, t)); // Clamp t to [0,1]

        Vec3f projectedPoint = point0 + lineVec * t;
        float distance = (localPosition - projectedPoint).norm();

        if (distance < closestDistance)
        {
            closestDistance = distance;
            closestPoint = projectedPoint;
            closestSegmentPointIdx = p;
        }
    }

    point0 = sdfGridData[sdfDataOffset + 1];
    if ((closestPoint - point0).squaredNorm() < CR_EPS || (closestPoint - point1).squaredNorm() < CR_EPS)
    {
        return NAN;
    }

    Vec3f gradient = localPosition - closestPoint;
    gradient.normalize();
    if (tangentDirection)
    {
        *tangentDirection = sdfGridData[closestSegmentPointIdx] - sdfGridData[closestSegmentPointIdx + 1];
        tangentDirection->normalize();
    }

    sdfGradientDistance = gradient.data;
    sdfGradientDistance.w = closestDistance;

    return sdfGradientDistance.w;
}
}
