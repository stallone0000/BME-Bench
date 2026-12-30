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
void resolveRigidCollision(const Pair& p,const std::vector<Site>& sites,std::vector<Impulses>& out){
 using namespace Eigen;
 using D=Vector3d;
 using R=Matrix3d;
 auto vec=[](V v){return D(v[0],v[1],v[2]);};
 auto mapArm=[&](V arm,int j){
   auto r=vec(arm);
   MatrixXd m=MatrixXd::Zero(3,12);
   m.block<3,3>(0,j*6).setIdentity();
   m.block<3,3>(0,j*6+3)<<0,r.z(),-r.y(),-r.z(),0,r.x(),r.y(),-r.x(),0;
   return m;
 };
 MatrixXd A=MatrixXd::Zero(12,12),G(2,12);
 VectorXd b(12);
 auto& c=p[0].clutch;
 for(int j=0;j<2;j++){
   A.diagonal().segment<6>(6*j)<<D::Constant(p[j].mass),vec(p[j].inertia);
   b.segment<6>(6*j)<<vec(p[j].free.v),vec(p[j].free.w);
   G.row(j)=vec(c.direction[j]).transpose()*(mapArm(c.arm[j][1],1)-mapArm(c.arm[j][0],0));
 }
 b=A*b;
 struct Node{MatrixXd B[2]; R W[2],inv; MatrixXd H;};
 std::vector<Node> ns(sites.size());
 for(size_t i=0;i<sites.size();i++){
   auto& s=sites[i];auto& n=ns[i];
   R h=R::Identity();n.H=MatrixXd::Zero(3,12);
   for(int j=0;j<2;j++){
     auto t=vec(s.tangent[j]); auto& B=n.B[j];auto& W=n.W[j];
     B=mapArm(s.arm[j],j);
     W=s.resistance[j]*(R::Identity()+(double(s.drag[j])-1)*t*t.transpose());
     h+=W;n.H+=W*B;
     A+=s.mass*B.transpose()*W*B;
   }
   n.inv=h.inverse();
   A-=s.mass*n.H.transpose()*n.inv*n.H;
   b+=s.mass*n.H.transpose()*n.inv*vec(s.v);
 }
 auto solve=A.ldlt();
 VectorXd x=solve.solve(b);
 MatrixXd Y=solve.solve(G.transpose());
 Vector2d d=Vector2d(c.trial[0],c.trial[1])+c.dt*G*x;
 Matrix2d L=c.dt*G*Y;
 for(int mask=0;mask<8;mask++){
   Matrix2d M=L+Matrix2d::Identity()/(3200*c.dt);
   Vector2d z=d;
   if(mask&4){M.array()+=1/(120*c.dt);z.array()+=85./120+c.paid;}
   for(int k=0;k<2;k++)if(!(mask>>k&1)){M.row(k).setZero();M(k,k)=1;z[k]=0;}
   Vector2d q=(M.inverse()*z).cwiseMax(0.);
   double delta=std::max(0.,(q.sum()/c.dt-85)/120-c.paid);
   if((q-3200*c.dt*(d-L*q-Vector2d::Constant(delta)).cwiseMax(0.)).norm()>1e-8)continue;
   x-=Y*q;c.tension={q[0],q[1]};
   for(size_t i=0;i<sites.size();i++){
     auto& n=ns[i];auto& s=sites[i];
     D u=n.inv*(vec(s.v)+n.H*x);
     for(int j=0;j<2;j++){
       D w=s.mass*n.W[j]*(n.B[j]*x-u);
       out[i][j]=V(w[0],w[1],w[2]);
     }
   }
   return;
 }
 throw std::runtime_error("active set");
}
}
