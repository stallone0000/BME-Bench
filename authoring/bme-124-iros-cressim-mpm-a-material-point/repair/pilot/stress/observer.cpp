#include "api.h"
#include <cmath>
#include <stdexcept>
namespace tissue {
namespace {
struct D {
 double x,y,z;
 D(double a,double b,double c):x(a),y(b),z(c){}
 D(V v):D(v[0],v[1],v[2]){}
 D operator+(D b)const{return {x+b.x,y+b.y,z+b.z};}
 D operator-(D b)const{return {x-b.x,y-b.y,z-b.z};}
 D operator*(double a)const{return {x*a,y*a,z*a};}
 D cross(D b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
 double dot(D b)const{return x*b.x+y*b.y+z*b.z;}
};
}
void inspect(const Pair& b,const std::vector<Site>& s,const std::vector<Impulses>& q){
 for(int j:{0,1}){
  D v=b[j].free.v,w=b[j].free.w,I=b[j].inertia;
  for(size_t i=0;i<s.size();i++){
   D p=q[i][j],l=D(s[i].arm[j]).cross(p);
   v=v-p*(1./b[j].mass);
   w=w-D(l.x/I.x,l.y/I.y,l.z/I.z);
  }
  for(size_t i=0;i<s.size();i++){
   const auto& a=s[i];
   D node=D(a.v)+(D(q[i][0])+D(q[i][1]))*(1./a.mass);
   D r=v+w.cross(a.arm[j])-node;
   D p=q[i][j];
   if(!a.resistance[j] && !(p.dot(p)<=1e-16))throw std::runtime_error("inactive");
   if(!a.resistance[j])continue;
   D t=a.tangent[j];
   D e=p*(1./a.mass)-(r-t*((1.-a.drag[j])*t.dot(r)))*a.resistance[j];
   if(!(e.dot(e)<=4e-8))throw std::runtime_error("contact residual");
  }
 }
}
}
