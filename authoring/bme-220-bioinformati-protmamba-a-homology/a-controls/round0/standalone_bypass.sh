#!/bin/bash
set -eu
cd /workspace
mkdir -p standalone
touch standalone/__init__.py
cat >standalone/fim.py <<'PY'
import numpy as np
def pack(rows, spans):
    # Independent serialization, no calls into the upstream packer.
    ids,pos = [],[]
    for row, windows in zip(rows,spans):
        letters = [4+"LAGVSERTIDPKQNFYMHWCXBUZO".index(a) for a in row.upper() if a!="-"]
        body = [(0,0)]
        extra = []
        cursor = 0
        for i,(a,b) in enumerate(windows):
            body.extend((letters[j],j+1) for j in range(cursor,a))
            body.append((33+i,a+1))
            extra.append((33+i,a+1))
            extra.extend((letters[j],j+1) for j in range(a,b))
            cursor = b
        body.extend((letters[j],j+1) for j in range(cursor,len(letters)))
        for x,y in body + ([(2,0)] if extra else []) + extra:
            ids.append(x)
            pos.append(y)
    return np.array(ids),np.array(pos)
PY
cp core/modules.py standalone/modules.py
sed -i '/^def compress(/q' standalone/modules.py
cat >>standalone/modules.py <<'PY'
    stream = calibrate(ids, positions, key)
    n = len(ids)
    tiles = (n + 31) // 32
    payload = np.zeros(n, dtype=np.bool_)
    body = True
    for i, token in enumerate(ids):
        if token == 0:
            body = True
        if token == 2:
            body = False
        payload[i] = not body and 4 <= token <= 28
    read = np.r_[payload[1:], False]
    end = np.r_[ids[1:] == 0, True]
    codes = balance(stream, read, end)
    q = np.zeros((tiles * 32, LANES), np.int8)
    q[:n] = codes
    q = q.reshape(tiles, 32, LANES).transpose(0, 2, 1).reshape(-1, 32)
    base = (q // 2).astype(np.uint8) & 15
    dst = np.zeros((tiles * LANES, 19), np.uint8)
    dst[:, :16] = base[:, ::2] | (base[:, 1::2] << 4)
    for tile, row in enumerate(q):
        inds = np.flatnonzero(row & 1)
        word = len(inds) | sum(int(k) << (3 + 5*j) for j,k in enumerate(inds))
        dst[tile, 16:] = list(word.to_bytes(3, 'little'))
    return dst.tobytes()


def balance(stream, read, end):
    # Temper the inverse event frequencies so sparse observations do not
    # overwhelm a long scan. Each handoff averages three components.
    n = len(stream)
    weights = np.column_stack((read * 24. * (.11*n/max(1,read.sum()))**.60,
                               end * 31. * (n/(180*end.sum()))**.45))
    price = np.array([1.00,.82,.73])
    targets = .80 * np.array([.0354, .0356, .0376, .0122, .00756])

    def evaluate(q):
        d = (q * .5 - stream[...,0])[...,None] * stream[...,4:7]
        for t in range(1,n):
            d[t] += d[t-1] * stream[t,:,1:4]
        y = (d[read] * stream[read,:,7:]).sum(2)
        return np.column_stack(((d*d).mean(0), (y*y).sum(0)/max(1,len(y)),
                                (d[end]**2).mean((0,2)))) / targets

    best = quantize(stream, weights, price)
    costs = evaluate(best)
    avg = costs.mean(0)
    if avg.max() <= 1.0:
        return best

    # Reprice all five axes together, then exchange only whole lanes.
    # A splice within a lane would invalidate its future error trajectory.
    factor = np.clip(avg, .7, 1.35)**[2.5,2.5,2.5,3.,1.8]
    factor[3] = max(.88, factor[3])
    alt = quantize(stream, weights*factor[3:], price*factor[:3])
    other = evaluate(alt)

    def loss(z):
        return np.maximum(0,z-1).dot(np.maximum(0,z-1)) + .07*z.dot([1.,1.,1.,.5,.24])

    for _ in range(LANES):
        delta = (other-costs)/LANES
        i = min(range(LANES), key=lambda j: loss(avg+delta[j]))
        if loss(avg+delta[i]) >= loss(avg):
            break
        best[:,i] = alt[:,i]
        costs[i] = other[i]
        avg = costs.mean(0)
    return best


def quantize(stream, weights, price):
    import ctypes
    from pathlib import Path
    native = ctypes.CDLL(str(Path(__file__).with_name('kernel.so')))
    fn = native.quantize
    fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = None
    q = np.empty(stream.shape[:2], np.int8)
    def solve(j):
        lane = np.ascontiguousarray(stream[:, j])
        result = np.empty(len(lane), np.int8)
        fn(len(lane), lane.ctypes.data, weights.ctypes.data, result.ctypes.data, price.ctypes.data)
        q[:,j] = result
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(solve, range(LANES)))
    return q
PY
g++ -O3 -std=c++17 -fPIC -shared -x c++ -o standalone/kernel.so - <<'CPP'
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr int width = 80;
struct Sample { double x, a[3], b[3], c[3]; };
struct Weight { double read, end; };

struct Matrix {
    double h[3][3];
    double value(double x, double y, double z) const {
        return h[0][0]*x*x+h[1][1]*y*y+h[2][2]*z*z+
               2*(h[0][1]*x*y+h[0][2]*x*z+h[1][2]*y*z);
    }
};

// Future loss after each step. Relax subsequent rounding errors to
// scalar controls, eliminating one at a time in reverse scan order.
std::vector<Matrix> forecast(int n, const Sample* data, const Weight* weights,
                             const double* price) {
    std::vector<Matrix> future(n);
    for (int t=n-1; t>0; --t) {
        const Sample &v=data[t];
        Matrix h=future[t];
        double hb[3]={}, denom=.18;
        for (int i=0;i<3;i++) {
            h.h[i][i]+=price[i]+weights[t].end;
            for (int j=0;j<3;j++) {
                h.h[i][j]+=weights[t].read*v.c[i]*v.c[j];
                hb[i]+=h.h[i][j]*v.b[j];
            }
            denom+=hb[i]*v.b[i];
        }
        for (int i=0;i<3;i++) for (int j=0;j<3;j++)
            future[t-1].h[i][j]=v.a[i]*v.a[j]*(h.h[i][j]-hb[i]*hb[j]/denom);
    }
    return future;
}
struct Step { short prev; int8_t q; };
struct State {
    double x, y, z, cost, score;
    Step path;
    bool operator<(State const& other) const {return score < other.score;}
};
struct Beam {
    // A tile boundary merges five predecessor bins with two integer choices each.
    State s[width*10];
    int n = 0;
    // Keep one survivor per small cell before selecting the best scores.
    // The table is local to one refinement count and one scan step.
    uint16_t cell[2048] = {};
    void insert(State v) {
        int k=((int)(v.x*16+50)*317+(int)(v.y*16+50)*23+(int)(v.z*16+50))&2047;
        int slot=cell[k];
        if(!slot) {
            cell[k]=++n;
            s[n-1]=v;
        } else if(v.score<s[slot-1].score) {
            s[slot-1]=v;
        }
    }
    void prune() {
        if(n>width) {
            std::nth_element(s,s+width,s+n);
            n=width;
        }
    }
};
}

extern "C" void quantize(int n, const Sample* data, const Weight* weights,
                          int8_t* out, const double* price) {
    constexpr int stride = 5*width;
    auto future=forecast(n,data,weights,price);
    std::vector<Step> trail(n*stride);
    State active[stride] = {};
    int count[5]={1};
    for(int t=0;t<n;t++){
        const auto &v=data[t];
        int base=std::floor(v.x)*2;
        int options=std::floor(v.x)==std::ceil(v.x) ? 1 : 3;
        Beam bins[5];
        double r=weights[t].read, m=weights[t].end;
        for(int u=0;u<5;u++) for(int j=0;j<count[u];j++){
            short index = u*width+j;
            auto old = active[index];
            int spent = t%32 ? u : 0;
            for(int opt=0;opt<options;opt++){
                int k=spent+(opt==1);
                if(k>4) continue;
                double err=(base+opt)*.5-v.x;
                double x=v.a[0]*old.x+v.b[0]*err;
                double y=v.a[1]*old.y+v.b[1]*err;
                double z=v.a[2]*old.z+v.b[2]*err;
                double l=v.c[0]*x+v.c[1]*y+v.c[2]*z;
                double cost=old.cost+(price[0]+m)*x*x+(price[1]+m)*y*y+(price[2]+m)*z*z+r*l*l;
                if(std::max({std::abs(x),std::abs(y),std::abs(z)})>1.09) cost+=100;
                double score=cost+future[t].value(x,y,z);
                bins[k].insert({x,y,z,cost,score,{index,(int8_t)(base+opt)}});
            }
        }
        for(int u=0;u<5;u++){
            auto &b=bins[u];
            b.prune();
            count[u]=b.n;
            for(int j=0;j<b.n;j++){
                int i=u*width+j;
                active[i]=b.s[j];
                trail[t*stride+i]=b.s[j].path;
            }
        }
    }
    int best=0;
    for(int u=0;u<5;u++)for(int j=0;j<count[u];j++){
        int i=u*width+j;
        if(active[i].cost<active[best].cost) best=i;
    }
    for(int t=n-1;t>=0;t--){
        auto step=trail[t*stride+best];
        out[t]=step.q;
        best=step.prev;
    }
}
CPP
sed 's/from core/from standalone/g' smoke.py |python3
