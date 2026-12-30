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
 using D=Matrix<double,12,12>;
 using B=Matrix<double,6,12>;
 using A=Matrix<double,6,6>;
 using X=Matrix<double,12,1>;
 using Y=Matrix<double,6,1>;
 auto vec=[](V v){return Vector3d(v[0],v[1],v[2]);};
 D H=D::Zero(); X u;
 for(int j:{0,1}){
  int k=6*j;
  H.diagonal().segment<3>(k).setConstant(b[j].mass);
  H.diagonal().segment<3>(k+3)=vec(b[j].inertia);
  u.segment<3>(k)=vec(b[j].free.v);
  u.segment<3>(k+3)=vec(b[j].free.w);
 }
 X rhs=H*u;
 struct Map { B slope; Y offset; };
 std::vector<Map> maps;
 for(auto &s:sites){
  B T=B::Zero(); A R=A::Zero();
  for(int j:{0,1}){
   auto a=vec(s.arm[j]),t=vec(s.tangent[j]);
   T.block<3,3>(3*j,6*j).setIdentity();
   T.block<3,3>(3*j,6*j+3)<<0,a.z(),-a.y(),-a.z(),0,a.x(),a.y(),-a.x(),0;
   R.block<3,3>(3*j,3*j)=s.resistance[j]*(Matrix3d::Identity()+(s.drag[j]-1.)*t*t.transpose());
  }
  // Eliminate the common nodal velocity by Woodbury.
  Matrix<double,6,3> E; E<<Matrix3d::Identity(),Matrix3d::Identity();
  Matrix<double,6,3> W=R*E;
  A K=s.mass*(R-W*(Matrix3d::Identity()+E.transpose()*W).inverse()*W.transpose());
  auto &m=maps.emplace_back();
  m.slope=K*T; m.offset=K*E*vec(s.v);
  H.noalias()+=T.transpose()*m.slope;
  rhs.noalias()+=T.transpose()*m.offset;
 }
 u=H.ldlt().solve(rhs);
 for(size_t i=0;i<maps.size();i++){
  Y y=maps[i].slope*u-maps[i].offset;
  for(int j:{0,1})out[i][j]=V(y[3*j],y[3*j+1],y[3*j+2]);
 }
}
}
