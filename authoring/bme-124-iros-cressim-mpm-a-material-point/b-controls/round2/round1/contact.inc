#include <Eigen/Dense>
namespace tissue {
namespace {
using E3=Eigen::Vector3d;
using Block=Eigen::Matrix3d;
using Map=Eigen::Matrix<double,3,12>;
using State=Eigen::Matrix<double,12,1>;
E3 toEigen(V a){return {a[0],a[1],a[2]};}
V toVec(E3 a){return V(a[0],a[1],a[2]);}
struct Local {
    Block drag[2];
    Map R[2], response;
    E3 free;
};
}
void resolveRigidCollision(const Pair& tools, const std::vector<Site>& sites,
                           std::vector<Impulses>& impulses) {
    // Eliminate every site velocity independently. Only the rigid twists
    // connect sites, including those shared by both tools.
    Eigen::Matrix<double,12,12> A=Eigen::Matrix<double,12,12>::Zero();
    State rhs;
    for(int b=0;b<2;b++){
        int j=6*b;
        A.diagonal().segment<3>(j).setConstant(tools[b].mass);
        A.diagonal().segment<3>(j+3)=toEigen(tools[b].inertia);
        rhs.segment<3>(j)=tools[b].mass*toEigen(tools[b].free.v);
        rhs.segment<3>(j+3)=toEigen(tools[b].inertia).cwiseProduct(toEigen(tools[b].free.w));
    }
    std::vector<Local> local(sites.size());
    for(size_t i=0;i<sites.size();i++){
        auto& s=sites[i];
        auto& x=local[i];
        Map B=Map::Zero();
        Block H=Block::Identity();
        for(int b=0;b<2;b++){
            if(!s.resistance[b]) continue;
            E3 t=toEigen(s.tangent[b]);
            x.drag[b]=s.resistance[b]*(Block::Identity()-(1-s.drag[b])*t*t.transpose());
            auto r=s.arm[b];
            auto& R=x.R[b];
            R.setZero();
            R.block<3,3>(0,6*b).setIdentity();
            R.block<3,3>(0,6*b+3)<<0,r[2],-r[1], -r[2],0,r[0], r[1],-r[0],0;
            H+=x.drag[b];
            B.noalias()+=x.drag[b]*R;
        }
        Block inverse=H.inverse();
        x.free=inverse*toEigen(s.v);
        x.response.noalias()=inverse*B;
        for(int b=0;b<2;b++){
            if(!s.resistance[b]) continue;
            Eigen::Matrix<double,6,3> W=s.mass*x.R[b].block<3,6>(0,6*b).transpose()*x.drag[b];
            A.middleRows<6>(6*b).noalias()+=W*(x.R[b]-x.response);
            rhs.segment<6>(6*b).noalias()+=W*x.free;
        }
    }
    auto solver=A.ldlt();
    State twists=solver.solve(rhs);
    const auto& c=tools[0].clutch;
    Eigen::Matrix<double,12,2> W;
    for(int i:{0,1})for(int j:{0,1}){
        E3 d=(j?1.:-1.)*toEigen(c.direction[i]);
        W.block<3,1>(6*j,i)=d;
        W.block<3,1>(6*j+3,i)=toEigen(c.arm[i][j]).cross(d);
    }
    // At prescribed tensile impulses q, twists change by -response*q.
    auto response=solver.solve(W).eval();
    Eigen::Matrix2d compliance=c.dt*W.transpose()*response;
    compliance.diagonal().array()+=1/(3200*c.dt);
    Eigen::Vector2d stretch=c.dt*W.transpose()*twists;
    for(int i:{0,1})stretch[i]+=c.trial[i];
    // Each limb may slacken. A yielding clutch adds one common compliance.
    double least=1e100;
    Eigen::Vector2d best=Eigen::Vector2d::Zero();
    for(bool yield:{false,true}){
        auto H=compliance;
        auto b=stretch;
        if(yield){
            H.array()+=1/(120*c.dt);
            b.array()+=85./120+c.paid;
        }
        for(int mask=0;mask<4;mask++){
            Eigen::Vector2d q=Eigen::Vector2d::Zero();
            if(mask==3) q=H.inverse()*b;
            else if(mask) q[mask-1]=b[mask-1]/H(mask-1,mask-1);
            if(q.minCoeff()<0) continue;
            double slip=std::max(0.,(q.sum()/c.dt-85)/120-c.paid);
            auto residual=(compliance*q-stretch).eval();
            residual.array()+=slip;
            double err=q.cwiseMin(residual).squaredNorm();
            if(err<least){least=err;best=q;}
        }
    }
    twists-=response*best;
    c.tension={best[0],best[1]};
    for(size_t i=0;i<sites.size();i++){
        auto& x=local[i];
        E3 u=x.free+x.response*twists;
        for(int b=0;b<2;b++) if(sites[i].resistance[b])
            impulses[i][b]=toVec(sites[i].mass*x.drag[b]*(x.R[b]*twists-u));
    }
}
}
