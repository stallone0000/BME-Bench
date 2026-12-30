#include "api.h"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
namespace tissue {
namespace {
using Channel=Eigen::Matrix<double,12,1>;
using State=Eigen::VectorXd;
using Rows=std::vector<Channel>;
Params params(const State& x){
    Params p;
    for(int j=0;j<10;j++) p[j]=low[j]+x[j]*(high[j]-low[j]);
    return p;
}
using Ten=Eigen::Matrix<double,10,1>;
using Design=Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>;
double exposure(const Trace& y,int t,int c,double lag){
    return (1-lag)*y.rows[t][c]+lag*(t?y.rows[t-1][c]:0.);
}
// Differences within one image cancel the unknown registration velocity.
// Each group of three rows is one marker pair, in nominal noise units.
Design differences(const Record& d,const Ten& center){
    int T=d.samples.size(), C=d.sigma.size();
    auto y=simulate(d.calibration,params(center));
    Design D=Design::Zero(T*C,11);
    for(int j=0;j<=10;j++){
        Ten probe=center;
        double h=j<10 && center[j]>.99 ? -.003 : .003;
        Trace z;
        if(j<10){
            probe[j]+=h;
            z=simulate(d.calibration,params(probe));
        }
        for(int t=0;t<T;t++)for(int c=12;c<C;c++){
            double v=exposure(y,t,c,d.phase[t]);
            D(t*C+c,j)=(j==10 ? d.samples[t][c]-v :
                (exposure(z,t,c,d.phase[t])-v)/h)/d.sigma[c];
        }
    }
    Design pairs(T*C*(C/3),11);
    int n=0;
    for(int t=0;t<T;t++)for(int i=12;i<C;i+=3)if(std::isfinite(d.samples[t][i]))
        for(int j=12;j<i;j+=3)if(std::isfinite(d.samples[t][j])){
            pairs.middleRows(n,3)=D.middleRows(t*C+i,3)-D.middleRows(t*C+j,3);
            n+=3;
        }
    return pairs.topRows(n);
}


Params recover(const Record& d,const Ten& reaction){
    Ten center=reaction;
    for(double scale:{25.,12.,6.,3.,2.,1.5,1.5,1.5}){
        auto pairs=differences(d,center);
        // All marker components have the same noise scale and fringe period.
        double period=.005/d.sigma[12];
        for(int i=0;i<pairs.col(10).size();i++){
            double& v=pairs.col(10)[i];
            v-=period*std::floor(v/period+.5);
        }
        for(int i=0;i<pairs.rows();i+=3){
            double q=pairs.col(10).segment<3>(i).squaredNorm()/(6*scale*scale);
            pairs.middleRows(i,3)/=std::sqrt(1+q+0.05*q*q);
        }
        Eigen::MatrixXd G=pairs.transpose()*pairs;
        G.diagonal().array()+=1.;
        Ten dx=G.topLeftCorner(10,10).ldlt().solve(G.topRightCorner(10,1));
        center=(center+dx).cwiseMax(0.).cwiseMin(1.);
    }
    for(int j=0;j<10;j++){
        double h=j<6?.065:.024;
        center[j]=reaction[j]+(reaction[j]<h || (reaction[j]+h<=1 && center[j]>=reaction[j]) ? h : -h);
    }
    return params(center);
}
struct Path {
    double cost=0;
    int run=0;
    Channel z=Channel::Zero();
    std::vector<int> bits;
    std::vector<double> lag;
};
// Beam search over bandwidth runs. Profile exposure at each transition
// by testing the least squares projection for each available instrument.
Path decode(const Rows& y,const Rows& raw,double scale){
    std::vector<Path> beam(1);
    for(int t=0;t<int(y.size());t++){
        std::vector<Path> next;
        for(auto& p:beam) for(int bit:{0,1}){
            bool same=p.run && p.bits.back()==bit;
            if(same?p.run==8:(p.run && p.run<3)) continue;
            int run=same?p.run+1:1;
            if(run+int(y.size())-1-t<3) continue;
            double r=bit?.47:.12;
            Channel z=r*p.z+(1-r)*raw[t],a=y[t]-z,b=p.z-z;
            double best=1e100,lag=.25;
            for(int j:{0,6}){
                if(!std::isfinite(a[j])) continue;
                auto h=b.segment<6>(j);
                double f=std::clamp(h.dot(a.segment<6>(j))/(1e-12+h.squaredNorm()),.02,.48);
                double cost=0;
                for(int k:{0,6}) if(std::isfinite(a[k]))
                    cost+=std::log1p((a.segment<6>(k)-f*b.segment<6>(k)).squaredNorm()/(6*scale*scale));
                if(cost<best){lag=f;best=cost;}
            }
            next.push_back(p);
            Path& q=next.back();q.z=z;q.cost+=best;q.run=run;
            q.bits.push_back(bit);q.lag.push_back(lag);
        }
        std::sort(next.begin(),next.end(),[](auto& a,auto& b){return a.cost<b.cost;});
        if(next.size()>64) next.resize(64);
        beam.swap(next);
    }
    return beam.front();
}
Rows filter(const Rows& raw,const Path& path){
    Channel prev=Channel::Zero();
    Rows out;
    for(size_t i=0;i<raw.size();i++){
        double r=path.bits[i]?.47:.12,f=path.lag[i];
        Channel z=r*prev+(1-r)*raw[i];
        out.push_back(f*prev+(1-f)*z);prev=z;
    }
    return out;
}
}
Params identify(const Record& d){
    int T=d.samples.size(),delay=0;
    for(int k=0;k<2;k++){
        if(std::isnan(d.samples[k][0])) delay++;
        if(std::isnan(d.samples[k][6])) delay--;
    }
    Rows obs(T);
    auto sample=[&](int t,int j){return t+(j<6?delay:-delay);};
    for(int t=0;t<T;t++) for(int j=0;j<12;j++){
        int k=sample(t,j);
        obs[t][j]=k<0||k>=T?NAN:d.samples[k][j]/double(d.sigma[j]);
    }
    auto forward=[&](const State& x){
        auto trace=simulate(d.calibration,params(x)); Rows raw(T);
        for(int t=0;t<T;t++) for(int j=0;j<12;j++) raw[t][j]=trace.rows[t][j]/double(d.sigma[j]);
        return raw;
    };
    int n=34+T;
    State x=State::Zero(n);x.head(10).setConstant(.5);
    // Annealed block Cauchy Gauss-Newton with joint affine drift and
    // per-frame lag increments. Re-decode the discrete states after each update.
    for(int iter=0;iter<=12;iter++){
        double s=std::max(2.,180*std::pow(.61,iter));
        Rows y=obs,raw=forward(x);
        for(int t=0;t<T;t++) for(int j=0;j<12;j++)
            y[t][j]-=x[10+j]+x[22+j]*(2.*sample(t,j)/(T-1)-1);
        auto path=decode(y,raw,s);
        if(iter==12){d.bank=path.bits;d.phase=path.lag;break;}
        Rows pred=filter(raw,path);
        Eigen::MatrixXd J=Eigen::MatrixXd::Zero(T*12,n);
        State residual=State::Zero(T*12);
        for(int a=0;a<10;a++){
            State probe=x;
            double h=std::max(.0006,.006*std::pow(.65,iter))*(x[a]>.95?-1:1);
            probe[a]+=h;
            Rows tmp=filter(forward(probe),path);
            for(int t=0;t<T;t++) J.block<12,1>(12*t,a)=(tmp[t]-pred[t])/h;
        }
        Channel prev=Channel::Zero();
        for(int t=0;t<T;t++){
            double rho=path.bits[t]?.47:.12;
            Channel z=rho*prev+(1-rho)*raw[t];
            for(int j=0;j<12;j++){
                int i=12*t+j;
                J(i,10+j)=1;J(i,22+j)=2.*sample(t,j)/(T-1)-1;
                J(i,34+t)=prev[j]-z[j];
            }
            prev=z;
            for(int j:{0,6}){
                int i=12*t+j;
                auto block=J.middleRows(i,6);
                if(!std::isfinite(y[t][j])){block.setZero();continue;}
                auto r=residual.segment<6>(i);
                r=y[t].segment<6>(j)-pred[t].segment<6>(j);
                double w=1/std::sqrt(1+r.squaredNorm()/(6*s*s));
                block*=w;r*=w;
            }
        }
        Eigen::MatrixXd H=J.transpose()*J;
        State b=J.transpose()*residual;
        H.diagonal().array()+=1e-6;
        H.diagonal().segment(10,24).array()+=.0625;
        b.segment(10,24)-=.0625*x.segment(10,24);
        State step=H.ldlt().solve(b);
        x.head(34)+=step.head(34)*std::min(1.,.29/(step.head(10).cwiseAbs().maxCoeff()+1e-12));
        x.head(10)=x.head(10).cwiseMax(0.).cwiseMin(1.);
    }
    return recover(d,x.head(10));
}
}
