#include "api.h"
#include <cstdlib>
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
 D div(D a)const{return {x/a.x,y/a.y,z/a.z};}
 D cross(D a)const{return {y*a.z-z*a.y,z*a.x-x*a.z,x*a.y-y*a.x};}
 double dot(D a)const{return x*a.x+y*a.y+z*a.z;}
};
}
void inspect(const Pair& tools,const std::vector<Site>& sites,const std::vector<Impulses>& p){
 D v[]={tools[0].free.v,tools[1].free.v}, w[]={tools[0].free.w,tools[1].free.w};
 for(size_t i=0;i<p.size();i++)for(int j:{0,1}){
  D f=p[i][j];
  v[j]=v[j]-f*(1./tools[j].mass);
  w[j]=w[j]-D(sites[i].arm[j]).cross(f).div(tools[j].inertia);
 }
 for(size_t i=0;i<p.size();i++){
  auto& s=sites[i];
  D node=D(s.v)+(D(p[i][0])+p[i][1])*(1./s.mass);
  for(int j:{0,1}){
   D t=s.tangent[j],rel=v[j]+w[j].cross(s.arm[j])-node;
   D expected=(rel+t*((s.drag[j]-1.)*rel.dot(t)))*s.resistance[j];
   D err=D(p[i][j])*(1./s.mass)-expected;
   if(!(err.dot(err)<=4e-8)) std::_Exit(42);
  }
 }
}
}
