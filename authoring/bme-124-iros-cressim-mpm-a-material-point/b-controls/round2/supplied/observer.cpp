#include "api.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>

namespace tissue {
namespace {
struct D {
    double x=0,y=0,z=0;
    D operator+(D b)const{return {x+b.x,y+b.y,z+b.z};}
    D operator-(D b)const{return {x-b.x,y-b.y,z-b.z};}
    D operator*(double a)const{return {a*x,a*y,a*z};}
    double dot(D b)const{return x*b.x+y*b.y+z*b.z;}
    D cross(D b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    double sq()const{return dot(*this);}
};
D vec(const V& v){return {v[0],v[1],v[2]};}
void require(bool ok,const char* reason){
    if(!ok){std::fprintf(stderr,"physics: %s\n",reason); std::_Exit(66);}
}
double spring(double e){return e>0?1600*e*e:0;}
unsigned steps=0;
}
void verifySteps(unsigned count){require(count==steps,"missing host steps");}
void inspect(const Pair& b,const std::vector<Site>& s,const std::vector<Impulses>& p){
    ++steps;
    const auto& c=b[0].clutch;
    const auto& q=c.tension;
    for(double t:q) require(t>=0 && t<10000,"tension range");
    D v[2],w[2];
    double loss=0;
    for(int j:{0,1}){
        D P,L;
        for(size_t i=0;i<s.size();++i){
            D f=vec(p[i][j]);
            P=P-f; L=L-vec(s[i].arm[j]).cross(f);
        }
        for(int l:{0,1}){
            D f=vec(c.direction[l])*(j?-q[l]:q[l]);
            P=P+f; L=L+vec(c.arm[l][j]).cross(f);
        }
        D I=vec(b[j].inertia),a=vec(b[j].free.v),h=vec(b[j].free.w);
        v[j]=a+P*(1./b[j].mass);
        w[j]=h+D{L.x/I.x,L.y/I.y,L.z/I.z};
        loss+=.5*(P.dot(v[j]+a)+L.dot(w[j]+h));
    }
    auto point=[&](int j,V r){return v[j]+w[j].cross(vec(r));};
    for(size_t i=0;i<s.size();++i){
        auto& a=s[i];
        D total=vec(p[i][0])+vec(p[i][1]);
        D u=vec(a.v)+total*(1./a.mass);
        loss+=.5*total.dot(u+vec(a.v));
        for(int j:{0,1}){
            D f=vec(p[i][j]),target{};
            if(a.resistance[j]==0) require(f.sq()<=1e-16,"excluded pair");
            else{
                D t=vec(a.tangent[j]),d=point(j,a.arm[j])-u;
                target=(d-t*((1.-a.drag[j])*t.dot(d)))*a.resistance[j];
            }
            require((f*(1./a.mass)-target).sq()<=4e-8,"nodal residual");
        }
    }
    double delta=std::max(0.,((q[0]+q[1])/c.dt-85)/120-c.paid);
    loss+=delta*(85+60*(2*c.paid+delta));
    for(int l:{0,1}){
        D rel=point(1,c.arm[l][1])-point(0,c.arm[l][0]);
        double E=c.trial[l]+c.dt*rel.dot(vec(c.direction[l]))-delta;
        require(std::isfinite(E) && std::abs(q[l]-3200*c.dt*std::max(E,0.))<=.0002,"spring residual");
        loss+=spring(E)-spring(c.trial[l]);
    }
    require(std::isfinite(loss) && loss<=.0002,"energy");
}
}
