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
    // Independent reference in the full rigid coordinates. For each taut
    // set, the total elastic force determines the payout increment.
    const auto& c=b[0].clutch;
    const double dt=c.dt,k=3200,hard=120;
    Eigen::Matrix<double,2,12> G;
    for(int l:{0,1})for(int j:{0,1}){
        D d=(2*j-1)*vec(c.direction[l]);
        G.block<1,3>(l,6*j)=d.transpose();
        G.block<1,3>(l,6*j+3)=vec(c.arm[l][j]).cross(d).transpose();
    }
    Eigen::Matrix<double,12,1> u;
    bool valid=false;
    for(int mode=0;mode<8 && !valid;mode++){
        Eigen::Vector2d active(mode&1,(mode>>1)&1);
        Eigen::Matrix2d K=active.asDiagonal();
        K*=k;
        Eigen::Vector2d f=K*Eigen::Vector2d(c.trial[0],c.trial[1]);
        if(mode&4){
            double r=k/(hard+k*active.sum());
            f-=active*(r*(f.sum()-85-hard*c.paid));
            K-=k*r*active*active.transpose();
        }
        u=(H+dt*dt*G.transpose()*K*G).ldlt().solve(rhs-dt*G.transpose()*f);
        Eigen::Vector2d e=Eigen::Vector2d(c.trial[0],c.trial[1])+dt*G*u;
        double slip=(k*active.dot(e)-85-hard*c.paid)/(hard+k*active.sum());
        if((slip>0)!=bool(mode&4)) continue;
        e.array()-=std::max(0.,slip);
        if((e[0]>0)!=bool(mode&1) || (e[1]>0)!=bool(mode&2))continue;
        valid=true;
        for(int l:{0,1})c.tension[l]=dt*k*std::max(0.,e[l]);
    }
    if(!valid)std::abort();
    for(size_t i=0;i<sites.size();i++)for(int j:{0,1}){
        D p=maps[i].mat[j]*u+maps[i].offset[j];
        out[i][j]=V(p.x(),p.y(),p.z());
    }
}
}
