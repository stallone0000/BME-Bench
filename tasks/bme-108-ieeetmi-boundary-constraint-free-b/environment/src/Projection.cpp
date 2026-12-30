#include "Engine.h"
#include <cfloat>

void ForceDrivenRegistration::ClosestPoint(Pt3D point, Pt3D &closestPt, double* barycentric, double&minDistance, int &minFaceID)
{

    Pt3D v0, v1, v2, d0, e0, e1, testPt;
    double a, b, c, d, e, det, s, t, distance;
    size_t nodeID;
    minDistance = DBL_MAX;
    minFaceID = -1;

    s = 0.0;
    t = 0.0;

    for (int i = 0; i < m_nMatchingSurfaceElements; i++)
    {
        nodeID = (size_t)m_MatchingSurfaceElements[i].nodeIDs[0];
        v0.x = (double)m_updateNodePositions[3 * nodeID];
        v0.y = (double)m_updateNodePositions[3 * nodeID + 1];
        v0.z = (double)m_updateNodePositions[3 * nodeID + 2];

        nodeID = (size_t)m_MatchingSurfaceElements[i].nodeIDs[1];
        v1.x = (double)m_updateNodePositions[3 * nodeID];
        v1.y = (double)m_updateNodePositions[3 * nodeID + 1];
        v1.z = (double)m_updateNodePositions[3 * nodeID + 2];

        nodeID = (size_t)m_MatchingSurfaceElements[i].nodeIDs[2];
        v2.x = (double)m_updateNodePositions[3 * nodeID];
        v2.y = (double)m_updateNodePositions[3 * nodeID + 1];
        v2.z = (double)m_updateNodePositions[3 * nodeID + 2];

        double bound = 0;
        for (int j=0; j<3; ++j) {
            const double p = j==0 ? point.x : j==1 ? point.y : point.z;
            const auto& box = bounds[i];
            double gap = std::max({0., box[j]-p, p-box[j+3]});
            bound += gap*gap;
        }
        if (bound >= minDistance) continue;
        d0.x = v0.x - point.x;  d0.y = v0.y - point.y;  d0.z = v0.z - point.z;

        e0.x = v1.x - v0.x;  e0.y = v1.y - v0.y;  e0.z = v1.z - v0.z;

        e1.x = v2.x - v0.x;  e1.y = v2.y - v0.y;  e1.z = v2.z - v0.z;

        a = e0.x * e0.x + e0.y * e0.y + e0.z * e0.z;

        b = e0.x * e1.x + e0.y * e1.y + e0.z * e1.z;

        c = e1.x * e1.x + e1.y * e1.y + e1.z * e1.z;

        d = e0.x * d0.x + e0.y * d0.y + e0.z * d0.z;

        e = e1.x * d0.x + e1.y * d0.y + e1.z * d0.z;

        det = a * c - b * b;
        s = b * e - c * d;
        t = b * d - a * e;

        if (s + t < det)
        {
            if (s < 0.0)
            {
                if (t < 0.0)
                {
                    if (d < 0.0)
                    {
                        s = std::clamp(-d / a, 0.0, 1.0);
                        t = 0.0;
                    }
                    else
                    {
                        s = 0.0;
                        t = std::clamp(-e / c, 0.0, 1.0);
                    }
                }
                else
                {
                    s = 0.0;
                    t = std::clamp(-e / c, 0.0, 1.0);
                }
            }
            else if( t < 0.0)
            {
                s = std::clamp(-d/a, 0.0, 1.0);
                t = 0.0;
            }
            else
            {
                s /= det;
                t /= det;
            }
        }
        else
        {
            if (s < 0.0)
            {
                double tmp0 = b + d;
                double tmp1 = c + e;
                if (tmp1 > tmp0)
                {
                    double numer = tmp1 - tmp0;
                    double denom = a - 2.0 * b + c;
                    s = std::clamp(numer / denom, 0.0, 1.0);
                    t = 1 - s;
                }
                else
                {
                    t = std::clamp(-e / c, 0.0, 1.0);
                    s = 0.0;
                }
            }
            else if (t < 0.0)
            {
                if (a + d > b + e)
                {
                    double numer = c + e - b - d;
                    double denom = a - 2.0 * b + c;
                    s = std::clamp(numer / denom, 0.0, 1.0);
                    t = 1.0 - s;
                }
                else
                {
                    s = std::clamp(-d / a, 0.0, 1.0);
                    t = 0.0;
                }
            }
            else
            {
                double numer = c + e - b - d;
                double denom = a - 2.0 * b + c;
                s = std::clamp(numer / denom, 0.0, 1.0);
                t = 1.0 - s;
            }
        }

        testPt.x = v0.x + e0.x * s + e1.x * t;
        testPt.y = v0.y + e0.y * s + e1.y * t;
        testPt.z = v0.z + e0.z * s + e1.z * t;
        distance = (testPt.x - point.x) * (testPt.x - point.x) + (testPt.y - point.y) * (testPt.y - point.y) +
            (testPt.z - point.z) * (testPt.z - point.z);

        if (distance < minDistance)
        {
            minDistance = distance;
            minFaceID = i;
            closestPt.x = testPt.x;
            closestPt.y = testPt.y;
            closestPt.z = testPt.z;

            barycentric[0] = 1.0 - s - t;
            barycentric[1] = s;
            barycentric[2] = t;
        }

    }

    minDistance = sqrt(minDistance);

    return;
}
