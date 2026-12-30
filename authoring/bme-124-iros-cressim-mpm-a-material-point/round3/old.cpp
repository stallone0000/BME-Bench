#include "api.h"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

namespace tissue {
namespace {
using Ten=Eigen::Matrix<double,10,1>;
using Design=Eigen::Matrix<double,Eigen::Dynamic,11,Eigen::RowMajor>;
using Row=Eigen::Matrix<double,1,11>;
using Info=Eigen::Matrix<double,11,11>;

Params decode(const Ten& x){
    Params p{};
    for(int j=0;j<10;j++) p[j]=low[j]+(high[j]-low[j])*x[j];
    return p;
}

struct Block {
    int width;
    std::vector<int> indices;
    std::vector<double> time;
    bool slope;
    void accumulate(Design& D, Info& G, double scale) const {
        // Fit the per-component common offsets (or instrument drifts)
        // together with a single reliability for each vector sample.
        int n=indices.size();
        if(!n) return;
        std::vector<double> weight(n,1.);
        std::vector<double> err(n);
        for(int it=0;it<=6;it++){
            double a=1e-10,b=0,c=slope ? 1e-10 : 1;
            for(int i=0;i<n;i++){
                a+=weight[i];
                b+=weight[i]*time[i];
                c+=weight[i]*time[i]*time[i];
            }
            std::fill(err.begin(),err.end(),0.);
            for(int k=0;k<width;k++){
                Row offset=Row::Zero(),trend=Row::Zero();
                for(int i=0;i<n;i++){
                    const auto r=D.row(indices[i]+k);
                    offset+=weight[i]*r;
                    trend+=(weight[i]*time[i])*r;
                }
                Row mean=(c*offset-b*trend)/(a*c-b*b);
                Row drift=(a*trend-b*offset)/(a*c-b*b);
                for(int i=0;i<n;i++){
                    Row r=D.row(indices[i]+k)-mean-time[i]*drift;
                    err[i]+=r[10]*r[10];
                    if(it==6) G.noalias()+=weight[i]*r.transpose()*r;
                }
            }
            for(int i=0;i<n;i++){
                double z=err[i]/(width*scale*scale);
                // Suppress leverage from gross pickup and background lock.
                // Keep the Cauchy core, with quartic decay in the far tail.
                weight[i]=1/(1+z+.002*z*z);
            }
        }
    }
};

int align(const Record& data, const Trace& pred, int offset){
    int best=0, T=pred.rows.size();
    double smallest=1e99;
    for(int d=-2;d<=2;d++){
        std::vector<double> e;
        for(int k=0;k<T;k++){
            if(k-d<0 || k-d>=T || !std::isfinite(data.samples[k][offset])) continue;
            double err=0;
            for(int j=offset;j<offset+6;j++){
                double z=(data.samples[k][j]-pred.rows[k-d][j])/data.sigma[j];
                err+=z*z;
            }
            e.push_back(err);
        }
        if(e.empty()) continue;
        std::sort(e.begin(),e.end());
        double score=0;
        int keep=std::max(1,int(.76*e.size()));
        for(int j=0;j<keep;j++) score+=e[j]/keep;
        if(score<smallest){best=d;smallest=score;}
    }
    return best;
}

Info build(const Record& data,const Ten& x,int iter){
    const int T=data.samples.size(), C=data.sigma.size();
    auto& a=data.calibration;
    auto base=simulate(a,decode(x));
    int shift[]={align(data,base,0),align(data,base,6)};
    Design D=Design::Zero(T*C,11);
    std::vector<Block> groups(T+2);
    for(int b=0;b<T+2;b++){
        bool tool=b<2;
        auto& block=groups[b];
        block.width=tool?6:3;
        block.slope=tool;
        int count=tool?T:(C-12)/3;
        for(int i=0;i<count;i++){
            int k=tool?i:b-2;
            int j=tool?6*b:12+3*i;
            int t=tool?k-shift[b]:k;
            if(t<0 || t>=T || !std::isfinite(data.samples[k][j])) continue;
            block.indices.push_back(t*C+j);
            block.time.push_back(tool?(2.*k/T-1):0.);
            for(int c=j;c<j+block.width;c++)
                D(t*C+c,10)=(data.samples[k][c]-base.rows[t][c])/data.sigma[c];
        }
    }
    // Normalized parameter coordinates also keep the finite differences
    // above the single-precision position noise floor.
    for(int j=0;j<10;j++){
        double eps=iter<3?.006:.0025;
        Ten trial=x;
        if(x[j]+eps>1) eps=-eps;
        trial[j]+=eps;
        auto perturbed=simulate(a,decode(trial));
        for(int t=0;t<T;t++) for(int c=0;c<C;c++)
            D(t*C+c,j)=(perturbed.rows[t][c]-base.rows[t][c])/(data.sigma[c]*eps);
    }
    Info gram=Info::Zero();
    double scales[]={36,16,7,3,2};
    for(auto& b:groups) b.accumulate(D,gram,iter<5 ? scales[iter] : 1.7);
    return gram;
}
}

Params identify(const Record& data){
    Ten x=Ten::Constant(.5);
    Ten anchor=x;
    for(int it=0;it<12;it++){
        Info G=build(data,x,it);
        double damping=it<2?.015:(it<4?.002:.0001);
        for(int j=0;j<10;j++) G(j,j)=G(j,j)*(1+damping)+1;
        Ten dx=G.topLeftCorner<10,10>().ldlt().solve(G.topRightCorner<10,1>());
        dx/=std::max(1.,dx.cwiseAbs().maxCoeff()/.42);
        Ten next=(x+dx).cwiseMax(0.).cwiseMin(1.);
        // After the main fit, allow only local polishing. Large late
        // changes in the robust weights can move the fit to a new basin.
        if(it==8) anchor=next;
        if(it>8 && (next-anchor).norm()>.01) return decode(anchor);
        x=next;
        if(it>=5 && dx.norm()<.0002) break;
    }
    return decode(x);
}
}
