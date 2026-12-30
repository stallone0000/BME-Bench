#include "api.h"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
namespace tissue {
using Rows=std::vector<std::vector<float>>;
using namespace Eigen;
Params identify(const Record& r){
 int n=r.samples.size(),m=r.sigma.size();
 Params p;
 for(int l=0;l<10;l++) p[l]=.5*(low[l]+high[l]);
 int lag[2]{};
 for(int iter=0;iter<15;iter++){
  Rows y=simulate(r.calibration,p).rows;
  if(!iter) for(int j=0;j<2;j++){
   double best=1e99;
   for(int d=-2;d<=2;d++){
    double cost=0;
    for(int k=0;k<n;k++) if(std::isfinite(r.samples[k][6*j])){
     if(k-d<0||k-d>=n){cost=1e90;break;}
     double e=0;
     for(int c=6*j;c<6*j+6;c++) e+=std::pow((y[k-d][c]-r.samples[k][c])/r.sigma[c],2);
     cost+=std::sqrt(e);
    }
    if(cost<best){best=cost;lag[j]=d;}
   }
  }
  // Estimate a continuous acquisition phase from all visible marker
  // pairs. Pair differences cancel the frame's registration exactly.
  // Robust initialization by median, followed by vector Cauchy IRLS.
  VectorXd phase(n);
  for(int t=0;t<n;t++){
   std::vector<double> estimates;
   std::vector<Vector3d> a,b;
   for(int i=12;i<m;i+=3)for(int j=12;j<i;j+=3){
    if(!std::isfinite(r.samples[t][i])||!std::isfinite(r.samples[t][j]))continue;
    Vector3d slope,res;
    for(int k=0;k<3;k++){
     double diff=y[t][i+k]-y[t][j+k];
     slope[k]=((t?y[t-1][i+k]-y[t-1][j+k]:0.)-diff)/r.sigma[i];
     res[k]=(r.samples[t][i+k]-r.samples[t][j+k]-diff)/r.sigma[i];
    }
    if(slope.squaredNorm()<1.e-8)continue;
    estimates.push_back(slope.dot(res)/slope.squaredNorm());
    a.push_back(slope); b.push_back(res);
   }
   std::sort(estimates.begin(),estimates.end());
   double z=estimates.empty()?.25:estimates[estimates.size()/2];
   for(int pass=0;pass<10;pass++){
    double xx=0,xy=0,scale=std::max(2.3,120*std::pow(.4,iter));
    for(size_t i=0;i<a.size();i++){
     double w=1/(1+(b[i]-z*a[i]).squaredNorm()/(3*scale*scale));
     xx+=w*a[i].squaredNorm(); xy+=w*a[i].dot(b[i]);
    }
    if(xx>0)z=std::clamp(xy/xx,.02,.48);
   }
   phase[t]=z;
  }
  auto expose=[&](Rows& x){
   for(int t=n-1;t>=0;t--)for(int c=0;c<m;c++)
    x[t][c]=(1-phase[t])*x[t][c]+phase[t]*(t?x[t-1][c]:0.);
  };
  r.phase.assign(phase.data(),phase.data()+n);
  expose(y);
  Rows D[10];
  for(int l=0;l<10;l++){
   Params q=p;
   double h=(p[l]>.5*(low[l]+high[l])?-1:1)*(iter<4?.004:.0015);
   q[l]+=h*(high[l]-low[l]);
   D[l]=simulate(r.calibration,q).rows; expose(D[l]);
   for(int k=0;k<n;k++)for(int c=0;c<m;c++)D[l][k][c]=(D[l][k][c]-y[k][c])/h;
  }
  MatrixXd H=MatrixXd::Zero(11,11);
  // Shared robust weight per observed vector. Project the nuisance columns
  // out of both data and sensitivities at the final IRLS weights.
  for(int block=0;block<n+2;block++){
   bool tool=block<2;
   int len=tool?6:3, count=tool?n:(m-12)/3;
   MatrixXd X(count,tool?2:1);
   std::vector<MatrixXd> Z(len,MatrixXd(count,11));
   int used=0;
   for(int a=0;a<count;a++){
    int k=tool?a:block-2,c=tool?6*block:12+3*a;
    if(!std::isfinite(r.samples[k][c]))continue;
    int t=tool?k-lag[block]:k;
    X(used,0)=1;
    if(tool)X(used,1)=2.*k/(n-1)-1;
    for(int u=0;u<len;u++,c++){
     Z[u](used,0)=(y[t][c]-r.samples[k][c])/r.sigma[c];
     for(int l=0;l<10;l++)Z[u](used,l+1)=D[l][t][c]/r.sigma[c];
    }
    used++;
   }
   X.conservativeResize(used,NoChange);
   for(auto& z:Z)z.conservativeResize(used,NoChange);
   VectorXd w=VectorXd::Ones(used);
   double cut=std::max(1.45,260*std::pow(.36,iter));
   for(int pass=0;pass<9;pass++){
    MatrixXd A=X.transpose()*w.asDiagonal();
    MatrixXd P=(A*X).ldlt().solve(A);
    VectorXd e=VectorXd::Zero(used);
    for(auto& z:Z){
     if(pass==8){
      MatrixXd res=z-X*(P*z);
      H+=res.transpose()*w.asDiagonal()*res;
     }else{
      VectorXd diff=z.col(0)-X*(P*z.col(0));
      e.array()+=diff.array().square();
     }
    }
    w=(1.0/(1.0+e.array()/(len*cut*cut))).matrix();
   }
  }
  MatrixXd B=H.bottomRightCorner(10,10);
  B.diagonal()*=1+(iter<3?.01:.0001);
  VectorXd dir=B.ldlt().solve(-H.block(1,0,10,1));
  for(int l=0;l<10;l++)p[l]=std::clamp(p[l]+(high[l]-low[l])*std::clamp(dir[l],-.35,.35),low[l],high[l]);
  if(iter>6&&dir.norm()<1e-5)break;
 }
 return p;
}
}
