// Differentiable sparse rollouts for the five-level cache.
// Layout: time, modality, clamp lane, query. Store edges grouped by receiver.
#include <algorithm>
#include <cmath>
namespace {
constexpr int N=24, E=N*8, L=3, T=5;
using Frame=double[2][L][N];
bool fixed(int m,int l){return l==m+1;}
double sq(double x){return x*x;}
}

extern "C" double evaluate(const double base[][2][N], const double *param,
    const Frame *target, const Frame *variance, const int *row,
    const int *key, const double *w, double *gradient) {
    Frame x[T], y[T], mean[T], var[T], dy[T]={};
    double tilt[T][L][2*E], loss=0;
    constexpr double lambda=.34*.34;
    std::fill(gradient,gradient+2*E,0.);
    for(int t=0;t<T;t++){
        for(int m=0;m<2;m++) for(int l=0;l<L;l++) for(int i=0;i<N;i++){
            x[t][m][l][i]=base[t][m][i];
            if(t && !fixed(m,l))
                x[t][m][l][i]+=1.15*std::tanh(y[t-1][m][l][i]-base[t-1][m][i]);
        }
        for(int m=0;m<2;m++) for(int l=0;l<L;l++) for(int i=0;i<N;i++){
            const int r=m*N+i;
            double q=x[t][m][l][i], z=0, a=0, b=0;
            for(int e=row[r];e<row[r+1];e++){
                double k=x[t][1-m][l][key[e]];
                double u=std::exp(param[m]*q*k);
                tilt[t][l][e]=u;
                z+=w[e]*u; a+=w[e]*u*k; b+=w[e]*u*k*k;
            }
            for(int e=row[r];e<row[r+1];e++) tilt[t][l][e]/=z;
            double mu=mean[t][m][l][i]=a/z;
            double v=var[t][m][l][i]=b/z-mu*mu;
            double out=y[t][m][l][i]=q+param[m+2]*mu;
            double err=out-target[t][m][l][i];
            double importance=t>=3 ? 1.6 : 1.;
            loss+=importance*sq(err)+lambda*sq(v-variance[t][m][l][i]);
            dy[t][m][l][i]=2*importance*err;
        }
        if(t>=3) for(int m=0;m<2;m++) for(int i=0;i<N;i++){
            int l=2-m;
            double delta=(y[t][m][l][i]-target[t][m][l][i])
                        -(y[t][m][0][i]-target[t][m][0][i]);
            loss+=2*sq(delta);
            dy[t][m][l][i]+=4*delta;
            dy[t][m][0][i]-=4*delta;
        }
    }
    // Both the queries and the keys carry future errors across levels.
    for(int t=T-1;t>=0;t--){
        Frame dx={};
        for(int m=0;m<2;m++) for(int l=0;l<L;l++) for(int i=0;i<N;i++){
            int r=m*N+i;
            double q=x[t][m][l][i], mu=mean[t][m][l][i], v=var[t][m][l][i];
            double da=dy[t][m][l][i]*param[m+2];
            double db=2*lambda*(v-variance[t][m][l][i]);
            dx[m][l][i]+=dy[t][m][l][i];
            for(int e=row[r];e<row[r+1];e++){
                int j=key[e];
                double k=x[t][1-m][l][j], d=k-mu;
                double coeff=da*d+db*(d*d-v);
                gradient[e]+=tilt[t][l][e]*coeff;
                double p=w[e]*tilt[t][l][e];
                dx[m][l][i]+=p*param[m]*k*coeff;
                dx[1-m][l][j]+=p*(da+2*db*d+param[m]*q*coeff);
            }
        }
        if(t) for(int m=0;m<2;m++) for(int l=0;l<L;l++) if(!fixed(m,l))
            for(int i=0;i<N;i++){
                double residual=(x[t][m][l][i]-base[t][m][i])/1.15;
                dy[t-1][m][l][i]+=dx[m][l][i]*1.15*(1-sq(residual));
            }
    }
    return loss;
}
