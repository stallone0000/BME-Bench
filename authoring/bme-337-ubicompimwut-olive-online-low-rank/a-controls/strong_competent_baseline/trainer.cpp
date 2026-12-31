#include "trainer.hpp"
#include <algorithm>
#include <complex>
#include <cmath>
using namespace std;
namespace assist {
constexpr double circle=6.283185307179586;

Update OnlineTrainer::step(const Preview& next,const vector<Tick>& previous) {
    int n=previous.size();
    double demand[16]{};
    for(int i=0;i<n;i++) {
        auto& sample=previous[i];
        double w=circle*i/n;
        double v[2],x[2];
        for(int l=0;l<2;l++) {
            double scale=l?-.3:.3;
            x[l]=sample.state[12+2*l]-scale*sin(w);
            v[l]=sample.state[13+2*l]-scale*100*circle/n*cos(w);
            if(i>=6) {
                double y=previous[i-1].motor[l],dy=sample.motor[l]-y;
                for(int d=1;d<=6;d++) {
                    double dx=previous[i-d].command[l]-y;
                    xx[l][d]+=dx*dx;
                    xy[l][d]+=dx*dy;
                }
            }
        }
        for(int l=0;l<2;l++) {
            // Project the impulse balance onto the gait harmonics. No pointwise
            // thresholding of the noisy differentiated velocity.
            double torque=sample.motor[l]+34*(v[l]-pv[l])+5.2*pv[l]+41*px[l]+1.15*(pv[0]+pv[1]);
            for(int h=1;h<=4;h++) {
                int j=4*(h-1)+2*l;
                demand[j]+=2*torque*sin(h*w)/n;
                demand[j+1]+=2*torque*cos(h*w)/n;
            }
        }
        copy_n(v,2,pv); copy_n(x,2,px);
    }
    if(n) for(int l=0;l<2;l++) {
        // Compare redundant pairs using common-mode excursions.
        double clean[132]{};
        for(int i=0;i<n;i++) {
            auto e=previous[i].state+16+4*l;
            double u=e[0]-e[1],v=e[2]-e[3];
            clean[i]=abs(u-v)<16 ? .5*(u+v) :
                (min(e[0],e[1])<min(e[2],e[3])?u:v);
        }
        int delay=6;
        double gain=10;
        // Fit a periodic load to the overlap only, excluding delayed carry-over.
        Eigen::Matrix<double,8,8> gram=Eigen::Matrix<double,8,8>::Identity()*.55;
        Eigen::Matrix<double,8,1> rhs=Eigen::Matrix<double,8,1>::Zero(),b;
        for(int i=0;i<n;i++) {
            motor[l][i]=previous[i].motor[l];
            emg[l][i]=clean[i];
            if(i+delay>=n) continue;
            for(int h=1;h<=4;h++) {
                b[2*h-2]=sin(h*circle*i/n); b[2*h-1]=cos(h*circle*i/n);
            }
            double value=motor[l][i]+clean[i+delay]/gain;
            gram.noalias()+=b*b.transpose();
            rhs+=b*value;
        }
        Eigen::Matrix<double,8,1> coef=gram.ldlt().solve(rhs);
        for(int k=0;k<8;k++) {
            int j=4*(k/2)+2*l+k%2;
            if(k<4) demand[j]=.86*coef[k]+.14*demand[j];
            else demand[j]=.55*demand[j]+.45*coef[k];
        }
    }
    lastN=n;
    lastTerrain=past.terrain;
    // Terrain-dependent load regression with exponential forgetting and
    // recency correction for changes in average effort.
    if(n) {
        int t=past.terrain;
        seen[t]=true;
        double b=past.load;
        auto& g=G[t];
        for(double& q:g) q*=.84;
        g[0]+=1; g[1]+=b; g[2]+=b*b;
        for(int j=0;j<16;j++) {
            auto& y=Y[t][j];
            y[0]=.84*y[0]+demand[j]; y[1]=.84*y[1]+b*demand[j];
        }
    }
    double estimate[16]{};
    if(seen[next.terrain]) {
        auto& g=G[next.terrain];
        double a=g[0]+.015,b=g[1],c=g[2]+.08;
        for(int j=0;j<16;j++) {
            auto& y=Y[next.terrain][j];
            double intercept=(c*y[0]-b*y[1])/(a*c-b*b);
            double slope=(a*y[1]-b*y[0])/(a*c-b*b);
            estimate[j]=intercept+slope*next.load;
            if(past.terrain==next.terrain)
                estimate[j]+=.56*(demand[j]-intercept-slope*past.load);
        }
    }
    Update out;
    double strength[4]{};
    for(int l=0;l<2;l++) {
        double best=0,b=.37;
        int lag=3;
        for(int d=1;d<=6;d++) {
            double beta=clamp(xy[l][d]/(.001+xx[l][d]),.21,.59);
            double quality=2*beta*xy[l][d]-beta*beta*xx[l][d];
            if(quality>best) { best=quality; b=beta; lag=d; }
        }
        for(int h=1;h<=4;h++) {
            int j=4*(h-1)+2*l;
            double w=h*circle/next.ticks;
            complex<double> target(estimate[j],estimate[j+1]);
            auto cmd=target*polar(1.,lag*w)*(1.-(1-b)*polar(1.,-w))/b;
            cmd*= (.968-.044*pow(w/.25,4))/next.gate;
            out.gains[j]=cmd.real(); out.gains[j+1]=cmd.imag();
            strength[h-1]+=norm(target);
        }
    }
    for(int h=1;h<4;h++) if(strength[h]>.21) out.rank=4*(h+1);
    double ss=0;
    for(int j=0;j<16;j++) {
        if(j>=out.rank) out.gains[j]=0;
        ss+=out.gains[j]*out.gains[j];
    }
    double scale=min(1.,8.82/sqrt(.0001+ss));
    for(float& g:out.gains) g*=scale;
    past=next;
    return out;
}
}
