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
 for(size_t i=0;i<s.size();i++){
   ObsVector node=ObsVector(s[i].v)+(ObsVector(p[i][0])+p[i][1])*(1./s[i].mass);
   for(int j:{0,1}){
     ObsVector a=p[i][j];
     if(!s[i].resistance[j]){if(!(a.dot(a)<=1e-16))std::_Exit(41);continue;}
     ObsVector r=v[j]+w[j].cross(s[i].arm[j])+node*(-1), t=s[i].tangent[j];
     ObsVector e=a*(1./s[i].mass)+(r+t*((s[i].drag[j]-1.)*t.dot(r)))*(-s[i].resistance[j]);
     if(!(e.dot(e)<=4e-8))std::_Exit(42);
   }
 }
}
}
