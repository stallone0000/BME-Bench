#include "api.h"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
namespace tissue {
Params identify(const Record& r){
 using namespace Eigen;
 int n=r.samples.size(), dim=10+n+24+3*n;
 Params p;
 for(int j=0;j<10;j++)p[j]=(low[j]+high[j])/2;
 int delay=0;
 for(int d=-2;d<=2;d++){
   bool ok=true;
   for(int t=0;t<n;t++)for(int b=0;b<2;b++){
     int k=t-(b?-d:d);
     if((k<0||k>=n)&&std::isfinite(r.samples[t][6*b]))ok=false;
   }
   if(ok)delay=d;
 }
 VectorXd x=VectorXd::Zero(dim);
 x.segment(10,n).setConstant(.25);
 for(int step=0;step<16;step++){
   auto y=simulate(r.calibration,p).rows;
   decltype(y) sens[10];
   for(int j=0;j<10;j++){
     auto q=p;
     double h=(step<5?.003:.0008)*(p[j]>(low[j]+high[j])/2?-1:1);
     q[j]+=h*(high[j]-low[j]);
     sens[j]=simulate(r.calibration,q).rows;
     for(int t=0;t<n;t++)for(int c=0;c<84;c++)
       sens[j][t][c]=(sens[j][t][c]-y[t][c])/h;
   }
   MatrixXd H=MatrixXd::Zero(dim,dim);
   VectorXd rhs=VectorXd::Zero(dim);
   for(int t=0;t<n;t++)for(int c=0;c<84;c+=(c<12?6:3)){
     int k=t+(c<6?delay:c<12?-delay:0),m=c<12?6:3;
     if(k<0||k>=n||!std::isfinite(r.samples[k][c]))continue;
     double f=x[10+t],time=2.*k/(n-1)-1;
     double a[6][14],e[6],s=0;
     int idx[6][14],len=c<12?13:12;
     for(int l=0;l<m;l++){
       int z=c+l;
       double sd=r.sigma[z];
       auto mix=[&](const auto& rows){return ((1-f)*rows[t][z]+(t?f*rows[t-1][z]:0))/sd;};
       for(int j=0;j<10;j++){idx[l][j]=j;a[l][j]=mix(sens[j]);}
       idx[l][10]=10+t;
       a[l][10]=((t?y[t-1][z]:0)-y[t][z])/sd;
       int base=10+n+(c<12?2*z:24+3*t+l);
       idx[l][11]=base;a[l][11]=1;
       idx[l][12]=base+1;a[l][12]=time;
       e[l]=r.samples[k][z]/sd-mix(y)-x[base]-(c<12?time*x[base+1]:0);
       s+=e[l]*e[l];
     }
     double scale=std::max(2.5,850*std::pow(.43,step));
     double w=1/(1+s/(m*scale*scale));
     for(int l=0;l<m;l++)for(int j=0;j<len;j++){
       int u=idx[l][j];
       rhs[u]+=w*a[l][j]*e[l];
       for(int b=0;b<len;b++)H(u,idx[l][b])+=w*a[l][j]*a[l][b];
     }
   }
   H.diagonal().array()+=1.e-6;
   H.diagonal().tail(3*n).array()+=.01;
   rhs.tail(3*n)-=.01*x.tail(3*n);
   VectorXd delta=H.ldlt().solve(rhs);
   x+=delta;
   for(int j=0;j<10;j++)p[j]=std::clamp(p[j]+std::clamp(delta[j],-.18,.18)*(high[j]-low[j]),low[j],high[j]);
   for(int t=0;t<n;t++)r.phase[t]=x[10+t]=std::clamp(x[10+t],.02,.48);
 }
 return p;
}
}
