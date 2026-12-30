#include "api.h"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

namespace tissue {
namespace {
using Ten=Eigen::Matrix<double,10,1>;
using Design=Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>;
using Row=Eigen::RowVectorXd;
using Info=Eigen::MatrixXd;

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
                Row offset=Row::Zero(D.cols()),trend=Row::Zero(D.cols());
                for(int i=0;i<n;i++){
                    const auto r=D.row(indices[i]+k);
                    offset+=weight[i]*r;
                    trend+=(weight[i]*time[i])*r;
                }
                Row mean=(c*offset-b*trend)/(a*c-b*b);
                Row drift=(a*trend-b*offset)/(a*c-b*b);
                for(int i=0;i<n;i++){
                    Row r=D.row(indices[i]+k)-mean-time[i]*drift;
                    err[i]+=r[D.cols()-1]*r[D.cols()-1];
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

// The interior dropout cannot reach either edge.
int delay(const Record& data,int c){
    int d=0;
    for(int i=0;i<2;i++){
        d+=!std::isfinite(data.samples[i][c]);
        d-=!std::isfinite(data.samples[data.samples.size()-1-i][c]);
    }
    return d;
}

double exposure(const Trace& y,int t,int c,double lag){
    return (1-lag)*y.rows[t][c]+lag*(t?y.rows[t-1][c]:0.);
}

Info build(const Record& data,const Eigen::VectorXd& x,int iter){
    const int T=data.samples.size(), C=data.sigma.size();
    auto& a=data.calibration;
    auto base=simulate(a,decode(x.head<10>()));
    int shift[]={delay(data,0),delay(data,6)};
    Design D=Design::Zero(T*C,T+11);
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
            block.time.push_back(tool?(2.*k/(T-1)-1):0.);
            for(int c=j;c<j+block.width;c++){
                double y=exposure(base,t,c,x[10+t]);
                D(t*C+c,T+10)=(data.samples[k][c]-y)/data.sigma[c];
                D(t*C+c,10+t)=((t?base.rows[t-1][c]:0.)-base.rows[t][c])/data.sigma[c];
            }
        }
    }
    // Normalized parameter coordinates also keep the finite differences
    // above the single-precision position noise floor.
    for(int j=0;j<10;j++){
        double eps=iter<3?.006:.0025;
        Ten trial=x.head<10>();
        if(x[j]+eps>1) eps=-eps;
        trial[j]+=eps;
        auto perturbed=simulate(a,decode(trial));
        for(int t=0;t<T;t++) for(int c=0;c<C;c++)
            D(t*C+c,j)=(exposure(perturbed,t,c,x[10+t])-exposure(base,t,c,x[10+t]))/(data.sigma[c]*eps);
    }
    Info gram=Info::Zero(T+11,T+11);
    double scales[]={250,110,40,12,4};
    for(auto& b:groups) b.accumulate(D,gram,iter<5 ? scales[iter] : 1.7);
    return gram;
}
}

Params identify(const Record& data){
    const int n=10+data.samples.size();
    Eigen::VectorXd x=Eigen::VectorXd::Constant(n,.25);
    x.head<10>().setConstant(.5);
    for(int it=0;it<11;it++){
        Info G=build(data,x,it);
        double damping=it<2?.015:(it<4?.002:.0001);
        for(int j=0;j<n;j++) G(j,j)=G(j,j)*(1+damping)+1;
        Eigen::VectorXd dx=G.topLeftCorner(n,n).ldlt().solve(G.topRightCorner(n,1));
        for(int j=0;j<n;j++)
            x[j]=std::clamp(x[j]+std::clamp(dx[j],-.4,.4),j<10?0.:.02,j<10?1.:.48);
        if(it>=6 && dx.norm()<.00012) break;
    }
    return decode(x.head<10>());
}
}
