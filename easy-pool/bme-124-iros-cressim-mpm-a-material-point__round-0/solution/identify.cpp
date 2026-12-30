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
    for(int i=0;i<2 && i<int(data.samples.size());i++){
        d+=!std::isfinite(data.samples[i][c]);
        d-=!std::isfinite(data.samples[data.samples.size()-1-i][c]);
    }
    return d;
}

double exposure(const Trace& y,int t,int c,double lag){
    return (1-lag)*y.rows[t][c]+lag*(t?y.rows[t-1][c]:0.);
}

// Profile the timing error of each exposure independently. A saturated
// load cell can be very far from the local basin of the joint update.
void resync(const Record& data,const Trace& y,Eigen::VectorXd& x){
    const int n=y.rows.size();
    int lag[]={delay(data,0),delay(data,6)};
    double off[12]{},trend[12]{};
    for(int it=0;it<10;it++){
        double normal[2][3]{},rhs[12][2]{};
        for(int t=0;t<n;t++){
            double best=1e100;
            for(int b=0;b<2;b++){
                int k=t+lag[b];
                if(k<0 || k>=n || !std::isfinite(data.samples[k][6*b])) continue;
                double u=2.*k/std::max(1,n-1)-1,aa=0,ab=0,bb=0;
                for(int j=b*6;j<b*6+6;j++){
                    double a=((t?y.rows[t-1][j]:0.)-y.rows[t][j])/data.sigma[j];
                    double r=(data.samples[k][j]-y.rows[t][j])/data.sigma[j]-off[j]-trend[j]*u;
                    aa+=a*a; ab+=a*r; bb+=r*r;
                }
                double z=std::clamp(ab/std::max(1e-10,aa),.02,.48);
                double error=bb+z*(aa*z-2*ab);
                if(error<best){ best=error; x[10+t]=z; }
            }
            for(int b=0;b<2;b++){
                int k=t+lag[b];
                if(k<0 || k>=n || !std::isfinite(data.samples[k][6*b])) continue;
                double u=2.*k/std::max(1,n-1)-1,e=0,res[6];
                for(int j=b*6;j<b*6+6;j++){
                    double r=(data.samples[k][j]-exposure(y,t,j,x[10+t]))/data.sigma[j];
                    res[j%6]=r;
                    double a=r-off[j]-trend[j]*u;
                    e+=a*a;
                }
                double w=1/(1+e/(it<3?600.:32.));
                normal[b][0]+=w; normal[b][1]+=w*u; normal[b][2]+=w*u*u;
                for(int j=b*6;j<b*6+6;j++){
                    rhs[j][0]+=w*res[j%6]; rhs[j][1]+=w*res[j%6]*u;
                }
            }
        }
        for(int j=0;j<12;j++){
            auto [a,b,c]=normal[j/6];
            auto [r,s]=rhs[j];
            double det=std::max(1e-12,a*c-b*b);
            off[j]=(c*r-b*s)/det;
            trend[j]=(a*s-b*r)/det;
        }
    }
}

Info build(const Record& data,Eigen::VectorXd& x,int iter){
    const int T=data.samples.size(), C=data.sigma.size();
    auto& a=data.calibration;
    auto base=simulate(a,decode(x.head<10>()));
    if(iter==3 || iter==5) resync(data,base,x);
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
            block.time.push_back(tool?(2.*k/std::max(1,T-1)-1):0.);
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
    auto p=decode(x.head<10>());
    resync(data,simulate(data.calibration,p),x);
    data.phase.assign(x.data()+10,x.data()+n);
    return p;
}
}
