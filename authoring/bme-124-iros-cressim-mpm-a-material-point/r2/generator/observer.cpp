#include <algorithm>
#include "api.h"
#include <cstdlib>
#include <cmath>
namespace tissue {
struct ObsVector {
 double x,y,z;
 ObsVector(double x,double y,double z):x(x),y(y),z(z){}
 ObsVector(V v):ObsVector(v[0],v[1],v[2]){}
 ObsVector operator+(ObsVector a)const{return {x+a.x,y+a.y,z+a.z};}
 ObsVector operator*(double s)const{return {x*s,y*s,z*s};}
 double dot(ObsVector a)const{return x*a.x+y*a.y+z*a.z;}
 ObsVector cross(ObsVector a)const{return {y*a.z-z*a.y,z*a.x-x*a.z,x*a.y-y*a.x};}
};
void inspect(const Pair& b,const std::vector<Site>& s,const std::vector<Impulses>& p){
 ObsVector v[]={b[0].free.v,b[1].free.v},w[]={b[0].free.w,b[1].free.w};
 for(size_t i=0;i<s.size();i++)for(int j:{0,1}){
   ObsVector force=ObsVector(p[i][j])*(-1), l=ObsVector(s[i].arm[j]).cross(force), I=b[j].inertia;
   v[j]=v[j]+force*(1./b[j].mass);
   w[j]=w[j]+ObsVector(l.x/I.x,l.y/I.y,l.z/I.z);
 }
 const auto& c=b[0].clutch;
 const auto& q=c.tension;
 const double dt=c.dt;
 double release=std::max(0.,((q[0]+q[1])/dt-85.)/120.-c.paid);
 for(int l:{0,1})for(int j:{0,1}){
    ObsVector f=ObsVector(c.direction[l])*((j?-1:1)*q[l]);
    ObsVector m=ObsVector(c.arm[l][j]).cross(f), I=b[j].inertia;
    v[j]=v[j]+f*(1./b[j].mass);
    w[j]=w[j]+ObsVector(m.x/I.x,m.y/I.y,m.z/I.z);
 }
 double energy=85*release+60*release*(2*c.paid+release);
 for(int j:{0,1}){
    ObsVector v0=b[j].free.v,w0=b[j].free.w;
    energy+=.5*b[j].mass*(v[j].dot(v[j])-v0.dot(v0));
    auto spin=[&](ObsVector r){return r.x*r.x*b[j].inertia[0]+r.y*r.y*b[j].inertia[1]+r.z*r.z*b[j].inertia[2];};
    energy+=.5*(spin(w[j])-spin(w0));
 }
 auto stored=[](double a){return a<=0?0.:1600*a*a;};
 for(int l:{0,1}){
    double rate=0;
    for(int j:{0,1})rate+=(j?1.:-1.)*ObsVector(c.direction[l]).dot(v[j]+w[j].cross(c.arm[l][j]));
    double final=c.trial[l]+dt*rate-release;
    if(!(q[l]>=0 && std::abs(q[l]-3200*dt*std::max(0.,final))<=.0002))std::_Exit(43);
    energy+=stored(final)-stored(c.trial[l]);
 }
 for(size_t i=0;i<s.size();i++){
   ObsVector node=ObsVector(s[i].v)+(ObsVector(p[i][0])+p[i][1])*(1./s[i].mass);
   ObsVector before=s[i].v;
   energy+=.5*s[i].mass*(node.dot(node)-before.dot(before));
   for(int j:{0,1}){
     ObsVector a=p[i][j];
     if(!s[i].resistance[j]){if(!(a.dot(a)<=1e-16))std::_Exit(41);continue;}
     ObsVector r=v[j]+w[j].cross(s[i].arm[j])+node*(-1), t=s[i].tangent[j];
     ObsVector e=a*(1./s[i].mass)+(r+t*((s[i].drag[j]-1.)*t.dot(r)))*(-s[i].resistance[j]);
     if(!(e.dot(e)<=4e-8))std::_Exit(42);
   }
 }
 if(!(energy<=.0002))std::_Exit(44);
}
}
