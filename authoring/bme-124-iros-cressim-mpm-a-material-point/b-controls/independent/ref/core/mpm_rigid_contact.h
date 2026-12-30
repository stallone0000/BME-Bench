// BSD-3-Clause. Full notice in the accompanying UPSTREAM-LICENSE.
#pragma once
#include "shape_functions.h"
namespace tissue {
    CR_FORCE_INLINE CR_CUDA_HOST CR_CUDA_DEVICE Vec3f computeVelocityAtRigidBody(
        const Vec3f &linearVelocity,
        const Vec3f &angularVelocity,
        const Vec3f &worldRelativePosition)
    {
        Vec3f angularContribution = angularVelocity.cross(worldRelativePosition);

        return linearVelocity + angularContribution;
    }

    /**
     * Accumulate the momentum on the rigid body. Torques are converted to relative to the origin.
     */
    template <bool IsCuda>
    CR_FORCE_INLINE CR_CUDA_HOST CR_CUDA_DEVICE void addMomentumToRigidBody(
        const Vec3f &momentum,
        const Vec3f &localPosition,
        float4 &shapeForce,
        float4 &shapeTorque)
    {
        if constexpr (IsCuda)
        {
            atomicAdd(&shapeForce.x, momentum.x());
            atomicAdd(&shapeForce.y, momentum.y());
            atomicAdd(&shapeForce.z, momentum.z());

            Vec3f torque = localPosition.cross(momentum);
            atomicAdd(&shapeTorque.x, torque.x());
            atomicAdd(&shapeTorque.y, torque.y());
            atomicAdd(&shapeTorque.z, torque.z());
        }
        else
        {
            shapeForce += momentum;
            shapeTorque += localPosition.cross(momentum);
        }
    }
}

#include <Eigen/Dense>
namespace tissue {
void resolveRigidCollision(const Pair& b,const std::vector<Site>& sites,std::vector<Impulses>& out){
 using namespace Eigen;
 using D=Vector3d;
 using A=Matrix3d;
 using B=Matrix<double,3,6>;
 using H=Matrix<double,12,12>;
 using U=Matrix<double,12,1>;
 auto vec=[](V v){return D(v[0],v[1],v[2]);};
 H system=H::Zero();
 U rhs;
 for(int j:{0,1}){
  system.diagonal().segment<3>(6*j).setConstant(b[j].mass);
  system.diagonal().segment<3>(6*j+3)=vec(b[j].inertia);
  rhs.segment<6>(6*j)<<vec(b[j].free.v),vec(b[j].free.w);
 }
 rhs=system.diagonal().cwiseProduct(rhs).eval();
 struct Local{A R[2],W; B J[2];};
 std::vector<Local> cache(sites.size());
 for(size_t i=0;i<sites.size();++i){
  auto& s=sites[i]; auto& c=cache[i];
  for(int j:{0,1}){
   D a=vec(s.arm[j]),t=vec(s.tangent[j]);
   c.J[j]<<1,0,0,0,a.z(),-a.y(), 0,1,0,-a.z(),0,a.x(), 0,0,1,a.y(),-a.x(),0;
   c.R[j]=s.resistance[j]*(A::Identity()+(s.drag[j]-1.)*t*t.transpose());
  }
  c.W=(A::Identity()+c.R[0]+c.R[1]).inverse();
  for(int j:{0,1}){
   B L=c.R[j]*c.J[j];
   rhs.segment<6>(6*j)+=s.mass*L.transpose()*(c.W*vec(s.v));
   system.block<6,6>(6*j,6*j)+=s.mass*L.transpose()*c.J[j];
   for(int k:{0,1})system.block<6,6>(6*j,6*k)-=s.mass*L.transpose()*c.W*c.R[k]*c.J[k];
  }
 }
 U twist=system.ldlt().solve(rhs);
 for(size_t i=0;i<sites.size();++i){
  auto& s=sites[i]; auto& c=cache[i]; D v=vec(s.v),u[2];
  for(int j:{0,1}){u[j]=c.J[j]*twist.segment<6>(6*j); v+=c.R[j]*u[j];}
  v=c.W*v;
  for(int j:{0,1}){
   D p=s.mass*c.R[j]*(u[j]-v);
   out[i][j]=V(p.x(),p.y(),p.z());
  }
 }
}
}
