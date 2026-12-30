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

// Profile the common exposure time under each possible multiplexer fault.
// Keep competing histories because a change of filter can look exactly like
// a lag at its first sample. The innovation in the next row resolves it.
void decodeBank(const Record& d,const Trace& raw,int iter){
    const int n=raw.rows.size();
    int shifts[]={delay(d,0),delay(d,6)};
    struct Path {
        double cost=0, prev[12]{};
        std::vector<int> bank;
        int dwell=0;
    };
    std::vector<Path> paths(1);
    double scale=iter==0?1800:(iter==1?600:iter==2?160:iter==3?40:12);
    for(int t=0;t<n;t++){
        std::vector<Path> next;
        for(auto& old:paths)for(int bit:{0,1}){
            int dwell=(t && old.bank.back()==bit)?old.dwell+1:1;
            if(n-t-1<3 && dwell+n-t-1>8) continue;
            if(dwell>8 || (t && dwell==1 && old.dwell<3) || dwell+n-t-1<3) continue;
            auto path=old;
            path.dwell=dwell;
            path.bank.push_back(bit);
            const double rho=bit?.47:.12;
            for(int c=0;c<12;c++)
                path.prev[c]=rho*old.prev[c]+(1-rho)*raw.rows[t][c];
            double best=1e100;
            for(int fault:{-1,0,1}){
                double aa=0,ab=0,bb=0;
                int count=0;
                for(int j:{0,1}){
                    int k=t+shifts[j];
                    if(k<0 || k>=n || !std::isfinite(d.samples[k][6*j]))continue;
                    count++;
                    bool bad=j==fault;
                    for(int c=j*6;c<j*6+6;c++){
                        double gain=bad?.989:1.;
                        double sd=std::hypot(scale*d.sigma[c],bad?.008*std::abs(path.prev[c]):0.);
                        double delta=old.prev[c]-path.prev[c];
                        double a=(bad?-1:1)*gain*delta/sd;
                        double b=(d.samples[k][c]-gain*(path.prev[c]+(bad?.5*delta:0)))/sd;
                        aa+=a*a; ab+=a*b; bb+=b*b;
                    }
                }
                if(fault>=0 && count<2) continue;
                double lag=std::clamp(ab/std::max(1e-15,aa),.02,.48);
                best=std::min(best,bb+lag*(aa*lag-2*ab)+(fault>=0?2.:0.));
            }
            path.cost+=std::log1p(std::max(0.,best)/12);
            next.push_back(std::move(path));
        }
        std::stable_sort(next.begin(),next.end(),[](const Path& a,const Path& b){return a.cost<b.cost;});
        if(next.empty())return;
        if(next.size()>1)next.resize(1);
        paths=std::move(next);
    }
    d.bank=paths.front().bank;
}

void condition(Trace& y,const Record& data){
    for(size_t k=0;k<y.rows.size();k++){
        double a=data.bank[k]?.47:.12;
        for(int c=0;c<12;c++)
            y.rows[k][c]=(1-a)*y.rows[k][c]+(k?a*y.rows[k-1][c]:0.);
    }
}

Info build(const Record& data,Eigen::VectorXd& x,int iter){
    const int T=data.samples.size(), C=data.sigma.size();
    auto& a=data.calibration;
    auto base=simulate(a,decode(x.head<10>()));
    decodeBank(data,base,iter);
    condition(base,data);
    if(iter==0 || iter==2 || iter==4 || iter==6) resync(data,base,x);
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
        condition(perturbed,data);
        for(int t=0;t<T;t++) for(int c=0;c<C;c++)
            D(t*C+c,j)=(exposure(perturbed,t,c,x[10+t])-exposure(base,t,c,x[10+t]))/(data.sigma[c]*eps);
    }
    Info gram=Info::Zero(T+11,T+11);
    double scales[]={1200,400,100,25,6};
    for(auto& b:groups) b.accumulate(D,gram,iter<5 ? scales[iter] : 1.7);
    return gram;
}
}

Params identify(const Record& data){
    if(data.samples.size()<3)return decode(Ten::Constant(.5));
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
    auto y=simulate(data.calibration,p);
    decodeBank(data,y,10);
    condition(y,data);
    resync(data,y,x);
    data.phase.assign(x.data()+10,x.data()+n);
    return p;
}
}
