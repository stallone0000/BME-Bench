#!/bin/bash
set -eu
cd /workspace/core
sed -i '/^def pack(/q' fim.py
cat >>fim.py <<'PY'
    from .utils import tokenizer
    raw = tokenizer(rows).numpy()[0]
    starts = np.flatnonzero(raw == 0).tolist()
    stops = starts[1:] + [len(raw)]
    op = SpanBatch(add_position_ids=True)
    op.windows = {s: [(s+1+i, s+1+j) for i, j in intervals]
                  for s, intervals in zip(starts, spans)}
    t, p = op.apply(raw, zip(starts, stops))
    return np.array(t, np.int64), np.array(p, np.int64)
PY
sed -i '/^def compress(/q' modules.py
cat >>modules.py <<'PY'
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
    weights = np.stack([read * 30., end * 150.], axis=1)
    codes = quantize(stream, weights)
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


def quantize(stream, weights):
    import ctypes
    from pathlib import Path
    native = ctypes.CDLL(str(Path(__file__).with_name('kernel.so')))
    fn = native.quantize
    fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = None
    q = np.empty(stream.shape[:2], np.int8)
    for j in range(LANES):
        lane = np.ascontiguousarray(stream[:, j])
        result = np.empty(len(lane), np.int8)
        fn(len(lane), lane.ctypes.data, weights.ctypes.data, result.ctypes.data)
        q[:,j] = result
    return q
PY
g++ -O3 -std=c++17 -fPIC -shared -x c++ -o kernel.so - <<'CPP'
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdint>
namespace {
struct V {
    double x,y,z;
    V operator+(V q) const {return {x+q.x,y+q.y,z+q.z};}
    V operator*(double k) const {return {x*k,y*k,z*k};}
    V operator*(V q) const {return {x*q.x,y*q.y,z*q.z};}
    double dot(V q) const {return x*q.x+y*q.y+z*q.z;}
};
struct Sample { double x; V a,b,c; };
struct Weight { double read,end; };
struct Matrix {
    double x,y,z,xy,xz,yz;
    V operator*(V v) const {return {x*v.x+xy*v.y+xz*v.z,xy*v.x+y*v.y+yz*v.z,xz*v.x+yz*v.y+z*v.z};}
    Matrix add(V a,Matrix h) const {
        return {x+h.x*a.x*a.x,y+h.y*a.y*a.y,z+h.z*a.z*a.z,xy+h.xy*a.x*a.y,
                xz+h.xz*a.x*a.z,yz+h.yz*a.y*a.z};
    }
};
struct Solver {
    int n;
    Sample *s;
    std::vector<Matrix> M,H;
    std::vector<int> lo, count;
    std::vector<int8_t> q;
    double price;
    Solver(int n,Sample* s,Weight* w):n(n),s(s),M(n),H(n),lo(n),count((n+31)/32),q(n){
        for(int t=n-1;t>=0;--t){
            auto v=s[t]; lo[t]=2*std::floor(v.x);
            double m=w[t].end*.135,r=w[t].read*.52;
            V c=v.c;
            M[t]={.98+m+r*c.x*c.x,.82+m+r*c.y*c.y,.73+m+r*c.z*c.z,
                  r*c.x*c.y,r*c.x*c.z,r*c.y*c.z};
            H[t]=t==n-1?M[t]:M[t].add(s[t+1].a,H[t+1]);
        }
    }
    V step(int t,V state,int code) const {
        return s[t].a*state+s[t].b*(code*.5-s[t].x);
    }
    // Exhaustive five-sample horizon with residual storage value and
    // adaptive shadow price for scarce half-step slots.
    double search(int t,V h,int used,int depth,int &first) const {
        if(t>=n) return 0;
        if(depth==0) return h.dot(h*V{1.05,1.50,1.70});
        if(t%32==0) used=0;
        double best=1e30;
        for(int i=0;i<=2 && lo[t]+i<=2*std::ceil(s[t].x);i++){
            int k=used+(i&1);
            if(k>4) continue;
            V g=step(t,h,lo[t]+i);
            int tmp;
            double cost=g.dot(M[t]*g);
            if(i==1) cost+=price*std::min(1.5,(32-t%32)/(8.*(4-used)));
            if(cost>=best) continue;
            cost+=search(t+1,g,k,depth-1,tmp);
            if(cost<best) best=cost,first=lo[t]+i;
        }
        return best;
    }
    double value() const {
        V h={}; double c=0;
        for(int i=0;i<n;i++){
            h=step(i,h,q[i]);
            c+=h.dot(M[i]*h);
        }
        return c;
    }
    void solve(double p){
        price=p;
        std::fill(count.begin(),count.end(),0);
        V h={};
        for(int t=0;t<n;t++){
            int code;
            search(t,h,count[t/32],5,code);
            q[t]=code;
            count[t/32]+=code&1;
            h=step(t,h,code);
        }
        // Exact cost-to-go quadratics for every tile, including the
        // effect of each pair of edits on all later observations.
        std::vector<V> adj(n+1);
        for(int pass=0;pass<6;pass++){
            adj[n]={};
            for(int i=n-1;i>=0;i--){
                adj[i]=s[i].a*(adj[i+1]+H[i]*(s[i].b*(q[i]*.5-s[i].x)));
            }
            h={};
            int changed=0;
            for(int t=0;t<n;t+=32){
                int len=std::min(n-t,32);
                double K[32][32],grad[32];
                for(int i=0;i<len;i++){
                    int a=t+i;
                    V f=s[a].b*.5;
                    for(int j=i;j<len;j++){
                        if(j>i) f=f*s[t+j].a;
                        K[i][j]=K[j][i]=f.dot(H[t+j]*(s[t+j].b*.5));
                    }
                }
                V tmp=h;
                for(int i=0;i<len;i++){
                    int a=t+i;
                    tmp=step(a,tmp,q[a]);
                    grad[i]=s[a].b.dot(H[a]*tmp+adj[a+1]);
                }
                for(;;){
                    double best=-1e-10;
                    int a=-1,b=-1,d=0,e=0;
                    for(int i=0;i<len;i++)for(int v=lo[t+i];v<=2*std::ceil(s[t+i].x);v++){
                        int dx=v-q[t+i]; if(!dx) continue;
                        double cost=dx*(grad[i]+dx*K[i][i]);
                        int used=count[t/32]+(v&1)-(q[t+i]&1);
                        if(used<=4 && cost<best) best=cost,a=i,d=dx,b=-1,e=0;
                        for(int j=i+1;j<len;j++)for(int w=lo[t+j];w<=2*std::ceil(s[t+j].x);w++){
                            int dy=w-q[t+j]; if(!dy || used+(w&1)-(q[t+j]&1)>4)continue;
                            double c=cost+dy*(grad[j]+dy*K[j][j]+2*dx*K[i][j]);
                            if(c<best) best=c,a=i,b=j,d=dx,e=dy;
                        }
                    }
                    if(a<0) break;
                    ++changed;
                    auto change=[&](int i,int dx){
                        count[t/32]-=q[t+i]&1;
                        q[t+i]+=dx;
                        count[t/32]+=q[t+i]&1;
                        for(int j=0;j<len;j++) grad[j]+=2*dx*K[i][j];
                    };
                    change(a,d);
                    if(b>=0) change(b,e);
                }
                for(int i=t;i<t+len;i++) h=step(i,h,q[i]);
            }
            if(!changed) break;
        }
    }
};
}
extern "C" void quantize(int n,Sample* s,Weight* w,int8_t* out){
    Solver solver(n,s,w);
    double best=1e30;
    for(double p:{.14,.28,.45}){
        solver.solve(p);
        double cost=solver.value();
        if(cost<best){
            best=cost;
            std::copy(solver.q.begin(),solver.q.end(),out);
        }
    }
}
CPP
