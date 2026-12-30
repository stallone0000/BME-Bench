#include "api.h"
#include <stdexcept>
namespace tissue {
void inspect(const Pair& b,const std::vector<Site>& s,const std::vector<Impulses>& p){
 double v[2][3]{},w[2][3]{};
 for(int j=0;j<2;j++) for(int k=0;k<3;k++){
  double net=0, torque=0;
  int l=(k+1)%3,m=(k+2)%3;
  for(size_t i=0;i<s.size();i++){
   V r=s[i].arm[j],q=p[i][j];
   net+=q[k]; torque+=double(r[l])*q[m]-double(r[m])*q[l];
  }
  v[j][k]=b[j].free.v[k]-net/b[j].mass;
  w[j][k]=b[j].free.w[k]-torque/b[j].inertia[k];
 }
 for(size_t i=0;i<s.size();i++)for(int j=0;j<2;j++){
  auto& a=s[i];
  if(!a.resistance[j]) continue; // Host enforces zero.
  double rel[3],dot=0,e=0;
  for(int k=0;k<3;k++){
   int l=(k+1)%3,m=(k+2)%3;
   rel[k]=v[j][k]+w[j][l]*a.arm[j][m]-w[j][m]*a.arm[j][l]
          -a.v[k]-(double(p[i][0][k])+p[i][1][k])/a.mass;
   dot+=rel[k]*a.tangent[j][k];
  }
  for(int k=0;k<3;k++){
   double d=double(p[i][j][k])/a.mass-a.resistance[j]*(rel[k]+(a.drag[j]-1.)*dot*a.tangent[j][k]);
   e+=d*d;
  }
  if(!(e<=4e-8)) throw std::runtime_error("contact residual");
 }
}
}
