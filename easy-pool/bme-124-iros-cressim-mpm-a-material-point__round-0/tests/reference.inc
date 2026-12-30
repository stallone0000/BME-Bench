#include <Eigen/Dense>
namespace tissue {
M computeStress(const M& F,M& mem,float mu,float f,float r){
    M full,branch;
    computeNeoHookeanStress(F,3*mu,mu,full);
    computeNeoHookeanStress(F,0,mu,branch);
    M result=full-f*mem;
    mem=r*mem+(1-r)*branch;
    return result;
}
using D=Eigen::Vector3d;
using A=Eigen::Matrix3d;
using B=Eigen::Matrix<double,3,12>;
D vec(V v){return D(v[0],v[1],v[2]);}
void resolveRigidCollision(const Pair& b,const std::vector<Site>& sites,std::vector<Impulses>& out){
    Eigen::Matrix<double,12,12> H=Eigen::Matrix<double,12,12>::Zero();
    Eigen::Matrix<double,12,1> rhs;
    for(int j:{0,1}){
        H.diagonal().segment<3>(6*j).setConstant(b[j].mass);
        H.diagonal().segment<3>(6*j+3)=vec(b[j].inertia);
        rhs.segment<3>(6*j)=b[j].mass*vec(b[j].free.v);
        rhs.segment<3>(6*j+3)=vec(b[j].inertia).cwiseProduct(vec(b[j].free.w));
    }
    struct Map {B mat[2]; D offset[2];};
    std::vector<Map> maps(sites.size());
    for(size_t i=0;i<sites.size();i++){
        auto& s=sites[i]; B J[2],sum=B::Zero(); A R[2],K=A::Identity();
        for(int j:{0,1}){
            D t=vec(s.tangent[j]),x=vec(s.arm[j]);
            R[j]=s.resistance[j]*(A::Identity()-(1-s.drag[j])*t*t.transpose());
            J[j].setZero();
            J[j].block<3,3>(0,6*j).setIdentity();
            J[j].block<3,3>(0,6*j+3)<<0,x.z(),-x.y(),-x.z(),0,x.x(),x.y(),-x.x(),0;
            K+=R[j]; sum+=R[j]*J[j];
        }
        A inv=K.inverse();
        for(int j:{0,1}){
            auto& m=maps[i];
            m.mat[j]=s.mass*R[j]*(J[j]-inv*sum);
            m.offset[j]=-s.mass*R[j]*inv*vec(s.v);
            H+=J[j].transpose()*m.mat[j];
            rhs-=J[j].transpose()*m.offset[j];
        }
    }
    auto u=H.ldlt().solve(rhs).eval();
    for(size_t i=0;i<sites.size();i++)for(int j:{0,1}){
        D p=maps[i].mat[j]*u+maps[i].offset[j];
        out[i][j]=V(p.x(),p.y(),p.z());
    }
}
}
