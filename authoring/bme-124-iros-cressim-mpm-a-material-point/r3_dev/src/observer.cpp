#include "api.h"
#include <cstdlib>
#include <algorithm>
namespace tissue {
namespace {
struct D {
    double x,y,z;
    D(double a=0,double b=0,double c=0):x(a),y(b),z(c){}
    D(V v):D(v[0],v[1],v[2]){}
    D operator+(D b)const{return {x+b.x,y+b.y,z+b.z};}
    D operator-(D b)const{return {x-b.x,y-b.y,z-b.z};}
    D operator*(double m)const{return {x*m,y*m,z*m};}
    D operator/(D b)const{return {x/b.x,y/b.y,z/b.z};}
    double dot(D b)const{return x*b.x+y*b.y+z*b.z;}
    D cross(D b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    double sq()const{return dot(*this);}
};
void check(bool ok){if(!ok) std::_Exit(41);}
double positive(double x){return std::max(x,0.);}
}
void inspect(const Pair& tools,const std::vector<Site>& s,const std::vector<Impulses>& p){
    auto& c=tools[0].clutch;
    auto q=c.tension;
    double delta=positive(((q[0]+q[1])/c.dt-85)/120-c.paid);
    double energy=delta*(85+120*c.paid+60*delta);
    D v[2],w[2];
    for(int j=0;j<2;j++){
        auto& b=tools[j];
        D P,L;
        for(size_t i=0;i<s.size();i++){
            D a=p[i][j];
            P=P-a; L=L-D(s[i].arm[j]).cross(a);
            if(!s[i].resistance[j]) check(a.sq()<=1e-16);
        }
        for(int k=0;k<2;k++){
            check(q[k]>=0 && q[k]<10000);
            D a=D(c.direction[k])*(j?-q[k]:q[k]);
            P=P+a; L=L+D(c.arm[k][j]).cross(a);
        }
        v[j]=D(b.free.v)+P*(1./b.mass);
        w[j]=D(b.free.w)+L/D(b.inertia);
        energy+=.5*(P.dot(v[j]+b.free.v)+L.dot(w[j]+b.free.w));
    }
    auto U=[&](int j,V r){return v[j]+w[j].cross(r);};
    for(int k=0;k<2;k++){
        double e=positive(c.trial[k]-delta+c.dt*D(c.direction[k]).dot(U(1,c.arm[k][1])-U(0,c.arm[k][0])));
        check(std::abs(q[k]-3200*c.dt*e)<=.0002);
        double b=positive(c.trial[k]);
        energy+=1600*(e*e-b*b);
    }
    for(size_t i=0;i<s.size();i++){
        auto& a=s[i];
        D impulse=D(p[i][0])+p[i][1], u=D(a.v)+impulse*(1./a.mass);
        energy+=.5*impulse.dot(u+a.v);
        for(int j=0;j<2;j++){
            if(!a.resistance[j]) continue;
            D t=a.tangent[j],r=U(j,a.arm[j])-u;
            double ax=r.dot(t);
            D perp=r-t*ax;
            double cap=double(a.yieldCap[j]);
            double axLaw=std::clamp(double(a.drag[j])*ax,-cap,cap);
            D law=(perp+t*axLaw)*double(a.resistance[j]);
            check((D(p[i][j])*(1./a.mass)-law).sq()<=4e-8);
        }
    }
    check(energy<=.0002);
}
}
