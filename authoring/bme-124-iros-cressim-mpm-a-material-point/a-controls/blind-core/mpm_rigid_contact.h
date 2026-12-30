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
using D3=Eigen::Vector3d;
using D33=Eigen::Matrix3d;
using D12=Eigen::Matrix<double,12,1>;
using Map3=Eigen::Matrix<double,3,12>;
D3 cv(V x){return {x[0],x[1],x[2]};}
void resolveRigidCollision(const Pair& tools,const std::vector<Site>& sites,std::vector<Impulses>& out){
 Eigen::Matrix<double,12,12> H;
 D12 diag,free;
 for(int j:{0,1}){
  auto& b=tools[j];
  diag.segment<3>(6*j).setConstant(b.mass);
  diag.segment<3>(6*j+3)=cv(b.inertia);
  free.segment<3>(6*j)=cv(b.free.v);
  free.segment<3>(6*j+3)=cv(b.free.w);
 }
 H=diag.asDiagonal();
 D12 rhs=diag.cwiseProduct(free);
 struct Response {Map3 L[2]; D3 c[2];};
 std::vector<Response> all(sites.size());
 for(size_t i=0;i<sites.size();i++){
  auto& s=sites[i]; auto& a=all[i];
  D33 A[2],B=D33::Identity();
  Map3 U[2],C=Map3::Zero();
  for(int j:{0,1}){
   auto t=cv(s.tangent[j]),r=cv(s.arm[j]);
   A[j]=s.resistance[j]*(D33::Identity()+(s.drag[j]-1.)*t*t.transpose());
   U[j].setZero();
   U[j].block<3,6>(0,6*j)<<1,0,0,0,r[2],-r[1],0,1,0,-r[2],0,r[0],0,0,1,r[1],-r[0],0;
   B+=A[j]; C+=A[j]*U[j];
  }
  D33 Q=B.inverse();
  for(int j:{0,1}){
   a.L[j]=s.mass*A[j]*(U[j]-Q*C);
   a.c[j]=s.mass*A[j]*Q*cv(s.v);
   H.noalias()+=U[j].transpose()*a.L[j];
   rhs.noalias()+=U[j].transpose()*a.c[j];
  }
 }
 D12 x=H.ldlt().solve(rhs);
 for(size_t i=0;i<sites.size();i++)for(int j:{0,1}){
  D3 y=all[i].L[j]*x-all[i].c[j]; out[i][j]=V(y[0],y[1],y[2]);
 }
}
}
