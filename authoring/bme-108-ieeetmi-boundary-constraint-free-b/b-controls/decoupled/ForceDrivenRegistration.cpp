#include "Model.h"
bool ForceDrivenRegistration::update(int it){
 Matrix3d H=Matrix3d::Identity();
 Vector3d b=Vector3d::Zero();
 for(auto &h:hits){
   double r=h.normal.dot(h.residual);
   double a=1/(1+r*r/9);
   H+=a*h.normal*h.normal.transpose();
   b-=a*h.normal*r;
 }
 Vector3d dx=H.ldlt().solve(b);
 for(int i=0;i<ns;i++)force.block<3,1>(3*i,0)+=tau*dx;
 return dx.norm()>1e-5;
}
