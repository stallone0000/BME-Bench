#include "api.h"
#include "core/transfer.h"
#include "core/sdf.h"
#include <algorithm>
#include <stdexcept>

namespace tissue {
void inspect(const Pair&,const std::vector<Site>&,const std::vector<Impulses>&);
void reaction(const V&,const V&,float4&,float4&);
namespace {
struct Particle { float4 xm; V velocity; M F=M::Identity(), affine, memory; };
constexpr int n=16;
const Vec3i dims(n);
const int count=n*n*n;

void gridStep(const Frame& f, const Params& p, float h, std::vector<float4>& grid,
              std::vector<float>& row) {
    std::vector<Site> sites;
    for(int i=0;i<count;i++){
        auto& g=grid[i];
        if(g.w<1.e-7f){g={};continue;}
        Site s{};
        s.mass=g.w;
        s.grid=i;
        s.v=V(g)/g.w;
        g.x=s.v.x(); g.y=s.v.y(); g.z=s.v.z();
        V x=V(i%n,(i/n)%n,i/(n*n))*h;
        for(int j=0;j<2;j++){
            s.arm[j]=x-f.body[j].center;
            float d=j==0 ? f.radius*arc(s.arm[j]/f.radius,{f.start,f.end,0,0},&s.tangent[j])
                         : strand(x,f.line.data(),&s.tangent[j]);
            float q=d/(h*p[6+j]);
            if(q<1) s.resistance[j]=12*(1-q*q)*(1-q*q);
            s.drag[j]=p[8+j];
        }
        if(s.resistance[0]+s.resistance[1]>0) sites.push_back(s);
    }
    std::vector<Impulses> impulse(sites.size());
    resolveRigidCollision(f.body,sites,impulse);
    if(impulse.size()!=sites.size()) throw std::runtime_error("impulse count");
    inspect(f.body,sites,impulse);
    float4 P[2]{}, L[2]{};
    for(size_t i=0;i<sites.size();i++){
        const Site& s=sites[i];
        for(int j=0;j<2;j++){
            V b=impulse[i][j];
            if(!std::isfinite(b.squaredNorm()) || (!s.resistance[j] && b.squaredNorm()>1e-16f))
                throw std::runtime_error("invalid contact impulse");
            grid[s.grid]+=b/s.mass;
            reaction(b,s.arm[j],P[j],L[j]);
        }
    }
    for(int j=0;j<2;j++) for(V v:{V(P[j]),V(L[j])})
        for(int c=0;c<3;c++) row.push_back(v[c]);
}
}

Trace simulate(const Program& a, const Params& p) {
    Trace out;
    std::vector<Particle> particles(a.seeds.size());
    for(size_t k=0;k<particles.size();k++){
        auto& s=a.seeds[k];
        particles[k].xm=s.x.data;
        particles[k].xm.w=s.mass;
    }
    const float retention=expf(-a.dt/a.tau);
    std::vector<float4> grid(count);
    for(auto& frame:a.frames){
        std::fill(grid.begin(),grid.end(),float4{});
        for(size_t k=0;k<particles.size();k++){
            auto& x=particles[k];
            auto& s=a.seeds[k];
            M stress=computeStress(x.F,x.memory,p[s.region],p[4+s.region/2],retention);
            mlsMpmParticleToGrid(a.dt,V(),V(),1/a.h,a.h,dims,x.xm,s.volume,
                                 x.F,x.affine,stress,x.velocity,grid.data());
        }
        auto& row=out.rows.emplace_back();
        gridStep(frame,p,a.h,grid,row);
        for(auto& x:particles){
            mlsMpmGridToParticle(V(),1/a.h,a.h,dims,a.dt,grid.data(),x.xm,x.velocity,x.F,x.affine);
            float J=x.F.determinant();
            if(!(J>0 && J<4)) throw std::runtime_error("invalid volume ratio");
            for(int c=0;c<3;c++)
                if(!(V(x.xm)[c]>=1.5*a.h && V(x.xm)[c]<=13.5*a.h))
                    throw std::runtime_error("left grid interior");
            out.minJ=std::min(out.minJ,J);
            out.maxJ=std::max(out.maxJ,J);
        }
        for(int k:a.markers) for(int c=0;c<3;c++) row.push_back(particles[k].velocity[c]);
    }
    for(auto& x:particles){
        out.finalX.emplace_back(x.xm);
        out.finalF.push_back(x.F);
    }
    return out;
}
}
