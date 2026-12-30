#include "api.h"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
namespace tissue {
using namespace Eigen;
using Rows=std::vector<std::vector<float>>;
using Block=Matrix<double,11,11>;
using Row=Matrix<double,11,1>;
struct Obs {int j,c; double t;};
using Group=std::vector<Obs>;
// Eliminate a scalar intercept and (for tools) slope by IRLS.
double profile(const Record&r,const Rows& y,const Group& g,int lag,bool slope,
               double delta,const Rows* deriv,Block* sum){
    if(g.empty())return 0;
    MatrixXd X(g.size(),slope?2:1),Z(g.size(),sum?11:1);
    for(int i=0;i<int(g.size());i++){
        auto [j,c,t]=g[i];
        if(j-lag<0 || j-lag>=int(y.size()))return 1e30;
        X(i,0)=1;
        if(slope)X(i,1)=t;
        Z(i,0)=(y[j-lag][c]-r.samples[j][c])/double(r.sigma[c]);
        if(sum)for(int a=0;a<10;a++)Z(i,a+1)=deriv[a][j-lag][c]/double(r.sigma[c]);
    }
    VectorXd w=VectorXd::Ones(g.size()),e;
    for(int it=0;it<6;it++){
        MatrixXd xt=X.transpose()*w.asDiagonal();
        VectorXd beta=(xt*X).ldlt().solve(xt*Z.col(0));
        e=Z.col(0)-X*beta;
        w=(1.+(e.array()/delta).square()).rsqrt().matrix();
    }
    if(sum){
        MatrixXd xt=X.transpose()*w.asDiagonal();
        MatrixXd coeff=(xt*X).ldlt().solve(xt*Z);
        Z.noalias()-=X*coeff;
        sum->noalias()+=Z.transpose()*w.asDiagonal()*Z;
    }
    return (delta*delta*((1.+(e.array()/delta).square()).sqrt()-1.)).sum();
}
Params identify(const Record&r){
    int n=r.samples.size(),m=r.sigma.size();
    std::vector<Group> groups(12+3*n);
    for(int j=0;j<n;j++)for(int c=0;c<m;c++)
        if(std::isfinite(r.samples[j][c]))
            groups[c<12?c:12+3*j+c%3].push_back({j,c,j/double(n)-.5});
    Params p;
    for(int a=0;a<10;a++)p[a]=(low[a]+high[a])*.5;
    int lag[2]{};
    for(int it=0;it<10;it++){
        auto y=simulate(r.calibration,p).rows;
        if(!it)for(int b:{0,1}){
            double best=1e100;
            for(int d=-2;d<=2;d++){
                double loss=0;
                for(int c=6*b;c<6*b+6;c++)loss+=profile(r,y,groups[c],d,true,30,nullptr,nullptr);
                if(loss<best){best=loss;lag[b]=d;}
            }
        }
        Rows J[10];
        for(int a=0;a<10;a++){
            auto q=p,minus=p;
            double h=(it<4?.002:.0007)*(high[a]-low[a]);
            q[a]=std::min(high[a],p[a]+h);
            minus[a]=std::max(low[a],p[a]-h);
            J[a]=simulate(r.calibration,q).rows;
            auto left=simulate(r.calibration,minus).rows;
            double scale=(high[a]-low[a])/(q[a]-minus[a]);
            for(int j=0;j<n;j++)for(int c=0;c<m;c++)J[a][j][c]=(J[a][j][c]-left[j][c])*scale;
        }
        Block H=Block::Zero();
        for(int c=0;c<int(groups.size());c++)
            profile(r,y,groups[c],c<12?lag[c/6]:0,c<12,std::max(1.0,45.*std::pow(.30,it)),J,&H);
        Matrix<double,10,10> A=H.bottomRightCorner<10,10>();
        A.diagonal()*=1+(it<3?.005:.0001);
        Matrix<double,10,1> step=A.ldlt().solve(-H.bottomLeftCorner<10,1>());
        for(int a=0;a<10;a++)
            p[a]=std::clamp(p[a]+std::clamp(step[a],-.35,.35)*(high[a]-low[a]),low[a],high[a]);
        if(it>=6 && step.norm()<1e-5)break;
    }
    return p;
}
}
