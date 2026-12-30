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
    State twists=A.ldlt().solve(rhs);
    for(size_t i=0;i<sites.size();i++){
        auto& x=local[i];
        E3 u=x.free+x.response*twists;
        for(int b=0;b<2;b++) if(sites[i].resistance[b])
            impulses[i][b]=toVec(sites[i].mass*x.drag[b]*(x.R[b]*twists-u));
    }
}
}
