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
    // Fit the optical clamp by robust nonlinear least squares on marker
    // differences. Registration cancels modulo P, even across the wrap.
    State center=x.head(10),radius(10);
    radius.head(6).setConstant(.065);radius.tail(4).setConstant(.024);
    State lo=(center-radius).cwiseMax(0.),hi=(center+radius).cwiseMin(1.);
    struct PairObs {int t,i,j; Eigen::Vector3d y;};
    std::vector<PairObs> pairs;
    for(int t=0;t<T;t++)
      for(int i=12;i<84;i+=3) if(std::isfinite(d.samples[t][i]))
        for(int j=12;j<i;j+=3) if(std::isfinite(d.samples[t][j])){
          PairObs p{t,i,j,{}};
          for(int a=0;a<3;a++)p.y[a]=double(d.samples[t][i+a])-d.samples[t][j+a];
          pairs.push_back(p);
        }
    auto residuals=[&](const State& v){
      auto rows=simulate(d.calibration,params(v)).rows;
      State r(3*pairs.size());int index=0;
      for(auto& p:pairs)for(int a=0;a<3;a++){
        auto diff=[&](int k){return k<0?0.:double(rows[k][p.i+a])-rows[k][p.j+a];};
        r[index++]=p.y[a]-((1-d.phase[p.t])*diff(p.t)+d.phase[p.t]*diff(p.t-1));
      }
      return r;
    };
    State v=center;
    double sigma=d.sigma[12]*std::sqrt(2.);
    for(int it=0;it<9;it++){
      State raw=residuals(v),res=raw;
      Eigen::MatrixXd J(raw.size(),10);
      for(int j=0;j<10;j++){
        State probe=v;
        double h=v[j]>.99?-.001:.001;
        probe[j]+=h;
        J.col(j)=(raw-residuals(probe))/h;
      }
      double scale=std::max(2.3,6.*std::pow(.78,it))*sigma;
      for(int k=0;k<res.size();k+=3){
        auto block=res.segment<3>(k);
        for(int a=0;a<3;a++)block[a]=std::remainder(block[a],.005);
        double w=1/std::sqrt(1+block.squaredNorm()/(scale*scale));
        J.middleRows(k,3)*=w;block*=w;
      }
      Eigen::MatrixXd H=J.transpose()*J;
      H.diagonal().array()+=1.e-10;
      State step=H.ldlt().solve(J.transpose()*res);
      v=(v+.9*step).cwiseMax(lo).cwiseMin(hi);
    }
    for(int j=0;j<10;j++){
      bool plus=center[j]<radius[j] || (center[j]+radius[j]<=1 && v[j]>=center[j]);
      v[j]=center[j]+(plus?radius[j]:-radius[j]);
    }
    return params(v);
}
}
