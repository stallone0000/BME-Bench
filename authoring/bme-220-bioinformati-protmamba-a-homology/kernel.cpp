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
