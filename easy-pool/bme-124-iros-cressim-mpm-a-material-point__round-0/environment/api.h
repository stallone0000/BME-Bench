#pragma once
#include <array>
#include <vector>
#include "core/mat33.h"
namespace tissue {
using V = Vec3f;
using M = Mat3x3f;
using Params = std::array<double,10>;
constexpr Params low{1,1,1,1, .10,.10, 1.18,1.18, .025,.025};
constexpr Params high{4,4,4,4, .72,.72, 1.98,1.98, .36,.36};

struct Seed { V x; float mass, volume; int region; };
struct Twist { V v, w; };
struct Body { V center; float mass; V inertia; Twist free; };
using Pair = std::array<Body,2>;
struct Frame {
    Pair body;
    float radius, start, end;
    std::array<float4,5> line;
};
struct Program {
    float h, dt, tau;
    std::vector<Seed> seeds;
    std::vector<int> markers;
    std::vector<Frame> frames;
};
struct Site {
    int grid;
    V v;
    float mass;
    V arm[2], tangent[2];
    float resistance[2]{}, drag[2]{};
};
using Impulses = std::array<V,2>;
struct Trace {
    std::vector<std::vector<float>> rows;
    std::vector<V> finalX;
    std::vector<M> finalF;
    float minJ=1, maxJ=1;
};
struct Record {
    mutable std::vector<double> phase;
    Program calibration;
    std::vector<float> sigma;
    std::vector<std::vector<float>> samples;
};
M computeStress(const M& F, M& memory, float mu, float fraction, float retention);
void resolveRigidCollision(const Pair&, const std::vector<Site>&, std::vector<Impulses>&);
Trace simulate(const Program&, const Params&);
Params identify(const Record&);
} // namespace tissue
