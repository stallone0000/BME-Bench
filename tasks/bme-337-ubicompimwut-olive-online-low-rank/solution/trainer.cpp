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
    if(!n) {
        // Four task intercepts and sensitivities, one slow and one fast shared drift.
        for(int j=0;j<16;j++) {
            double power=4./pow(1+j/4,2);
            for(int t=0;t<4;t++) {
                cov[j][2*t][2*t]=power;
                cov[j][2*t+1][2*t+1]=power*.33;
            }
        }
    }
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
        double imbalance=0;
        for(auto& tick:previous) {
            auto e=tick.state+16+4*l;
            imbalance+=e[0]+e[1]-e[2]-e[3];
        }
        for(int i=0;i<n;i++) {
            auto e=previous[i].state+16+4*l;
            double u=e[0]-e[1],v=e[2]-e[3];
            clean[i]=abs(imbalance)>n*5 ? (imbalance>0?v:u) : abs(u-v)<16 ? .5*(u+v) :
                (min(e[0],e[1])<min(e[2],e[3])?u:v);
        }
        if(lastN && lastTerrain==past.terrain) {
            for(int i=0;i<n-12;i++) {
                double t=i*double(lastN)/n;
                int k=int(t);
                if(k+11>=lastN) break;
                double a=t-k;
                double dy=previous[i].motor[l]-(1-a)*motor[l][k]-a*motor[l][k+1];
                for(int d=2;d<=10;d++) {
                    double dz=clean[i+d]-(1-a)*emg[l][k+d]-a*emg[l][k+1+d];
                    dz=clamp(dz,-70.,70.);
                    corr[l][d]-=dy*dz;
                    power[l][d]+=dz*dz;
                }
                change[l]+=dy*dy;
            }
        }
        int delay=6;
        double best=0;
        for(int d=2;d<=10;d++) {
            double q=corr[l][d]/sqrt(1+power[l][d]);
            if(q>best) { best=q; delay=d; }
        }
        double gain=clamp((corr[l][delay]+1500)/(150+change[l]),6.5,14.);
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
            if(k<4) demand[j]=coef[k];
            else demand[j]=.55*demand[j]+.45*coef[k];
        }
    }
    lastN=n;
    lastTerrain=past.terrain;
    if(n) seen[past.terrain]=true;
    double estimate[16]{};
    for(int j=0;j<16;j++) {
        auto& m=mu[j]; auto& p=cov[j];
        double f=1./(1+j/4);
        if(n) {
            int k=2*past.terrain;
            double b=past.load;
            double err=demand[j]-m[k]-b*m[k+1]-m[8]-m[9];
            double ph[10];
            for(int a=0;a<10;a++) ph[a]=p[a][k]+b*p[a][k+1]+p[a][8]+p[a][9];
            double var=ph[k]+b*ph[k+1]+ph[8]+ph[9]+.0025;
            for(int a=0;a<10;a++) {
                m[a]+=ph[a]*err/var;
                for(int c=0;c<10;c++) p[a][c]-=ph[a]*ph[c]/var;
            }
        }
        for(int a=8;a<10;a++) {
            double decay=a==8?.97:.62;
            m[a]*=decay;
            for(int c=0;c<10;c++) {p[a][c]*=decay; p[c][a]*=decay;}
            p[a][a]+=(a==8?.005:.007)*f*f;
        }
        int k=2*next.terrain;
        if(seen[next.terrain]) estimate[j]=m[k]+next.load*m[k+1]+m[8]+m[9];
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
            cmd*= (.95-.044*pow(w/.25,4))/next.gate;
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
