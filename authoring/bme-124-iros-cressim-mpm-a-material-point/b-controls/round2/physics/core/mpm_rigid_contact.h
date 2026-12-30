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
#include <stdexcept>
namespace tissue {
using D=Eigen::Vector3d;
using H=Eigen::Matrix3d;
using Map6=Eigen::Matrix<double,3,6>;
using Row=Eigen::Matrix<double,12,1>;
static D cv(V v){return {v[0],v[1],v[2]};}
static Map6 point(V a){
    Map6 m;
    m<<1,0,0,0,a[2],-a[1],0,1,0,-a[2],0,a[0],0,0,1,a[1],-a[0],0;
    return m;
}
void resolveRigidCollision(const Pair& tools,const std::vector<Site>& sites,std::vector<Impulses>& out){
    Row rhs;
    Eigen::Matrix<double,12,12> A=Eigen::Matrix<double,12,12>::Zero();
    auto& c=tools[0].clutch;
    Eigen::Matrix<double,12,2> B;
    for(int j:{0,1}){
        auto diag=A.diagonal().segment<6>(6*j);
        diag<<D::Constant(tools[j].mass),cv(tools[j].inertia);
        rhs.segment<6>(6*j)<<cv(tools[j].free.v),cv(tools[j].free.w);
        rhs.segment<6>(6*j).array()*=diag.array();
        for(int l:{0,1}) B.col(l).segment<6>(6*j)=(j?1.:-1.)*point(c.arm[l][j]).transpose()*cv(c.direction[l]);
    }
    // Eliminate each nodal velocity locally before solving tool momentum.
    struct Node { H R[2],inverse; Map6 P[2]; };
    std::vector<Node> cache(sites.size());
    for(size_t i=0;i<sites.size();i++){
        auto& s=sites[i]; auto& n=cache[i];
        for(int j:{0,1}){
            D t=cv(s.tangent[j]);
            n.R[j]=s.resistance[j]*(H::Identity()+(s.drag[j]-1.)*t*t.transpose());
            n.P[j]=point(s.arm[j]);
        }
        n.inverse=(H::Identity()+n.R[0]+n.R[1]).inverse();
        for(int j:{0,1}){
            Eigen::Matrix<double,6,3> L=s.mass*n.P[j].transpose()*n.R[j];
            rhs.segment<6>(6*j)+=L*(n.inverse*cv(s.v));
            for(int k:{0,1}){
                H tmp=-n.inverse*n.R[k];
                if(k==j) tmp.diagonal().array()+=1;
                A.block<6,6>(6*j,6*k)+=L*tmp*n.P[k];
            }
        }
    }
    auto solve=A.ldlt();
    Row free=solve.solve(rhs);
    Eigen::Matrix<double,12,2> compliance=solve.solve(B);
    double dt=c.dt, stiff=3200*dt;
    Eigen::Vector2d trial(c.trial[0],c.trial[1]);
    Eigen::Vector2d ext=trial+dt*B.transpose()*free;
    Eigen::Matrix2d C=dt*B.transpose()*compliance;
    for(int state=0;state<8;state++){
        Eigen::Matrix2d J=C; Eigen::Vector2d y=ext;
        J.diagonal().array()+=1/stiff;
        if(state&4){J.array()+=1/(120*dt);y.array()+=85./120+c.paid;}
        for(int l:{0,1}) if(!(state&(1<<l))){J.row(l).setZero();J(l,l)=1;y(l)=0;}
        Eigen::Vector2d q=(J.inverse()*y).cwiseMax(0.);
        double release=std::max(0.,(q.sum()/dt-85)/120-c.paid);
        if((q-stiff*(ext-C*q-Eigen::Vector2d::Constant(release)).cwiseMax(0.)).norm()>1e-9) continue;
        c.tension={q[0],q[1]};
        Row velocity=free-compliance*q;
        for(size_t i=0;i<sites.size();i++){
            auto& n=cache[i];auto& s=sites[i];D u=cv(s.v),v[2];
            for(int j:{0,1}){v[j]=n.P[j]*velocity.segment<6>(6*j);u+=n.R[j]*v[j];}
            u=n.inverse*u;
            for(int j:{0,1}){
                D p=s.mass*n.R[j]*(v[j]-u);
                out[i][j]=V(p[0],p[1],p[2]);
            }
        }
        return;
    }
    throw std::runtime_error("active set");
}
}
