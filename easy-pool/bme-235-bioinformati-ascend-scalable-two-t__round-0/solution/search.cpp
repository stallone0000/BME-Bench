#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;

namespace {
constexpr int K=5;
struct Fit {
    int p[K]{}, m=0, nx=0;
    double b[K]{}, cost=1e100;
    void add(int i){p[m++]=i;}
};
struct Trial {
    int d,h,groups;
    double *gram,*df;
    double n=0;
    // Small positive-definite block. Last column is the response cross product.
    void regress(Fit &f, int j, const double *weights) {
        double a[K][K+1]{};
        for(int g=0;g<groups;g++){
            auto G=gram+g*h*h;
            for(int r=0;r<f.m;r++){
                auto row=G+f.p[r]*h;
                for(int c=0;c<f.m;c++) a[r][c]+=weights[g]*row[f.p[c]];
                a[r][f.m]+=weights[g]*row[j];
            }
        }
        for(int r=0;r<f.m;r++){
            for(int i=r+1;i<f.m;i++){
                double q=a[i][r]/a[r][r];
                for(int c=r+1;c<=f.m;c++) a[i][c]-=q*a[r][c];
            }
        }
        for(int r=f.m-1;r>=0;r--){
            double t=a[r][f.m];
            for(int c=r+1;c<f.m;c++) t-=a[r][c]*f.b[c];
            f.b[r]=t/a[r][r];
        }
    }
    void score(Fit &f,int j,int steps,double px,double pz) {
        double w[8]; fill(w,w+groups,1.);
        for(int it=0;it<=steps;it++){
            regress(f,j,w);
            double rss=0, ll=0;
            for(int g=0;g<groups;g++){
                auto G=gram+g*h*h;
                double s=G[j*h+j];
                for(int a=0;a<f.m;a++){
                    auto row=G+f.p[a]*h;
                    double t=-2.*row[j];
                    for(int c=0;c<f.m;c++) t+=f.b[c]*row[f.p[c]];
                    s+=t*f.b[a];
                }
                rss+=s;
                if(steps){
                    ll+=df[g]*log(s/df[g]);
                    w[g]=df[g]/s;
                }
            }
            f.cost=(steps ? ll : n*log(rss/n))+px*f.nx+pz*(f.m-f.nx);
        }
    }
};
}
extern "C" void network(int *dims,double *gram,double *df,int *seed,
                        int *permit,int *order,double *out) {
    int d=dims[0], h=dims[1], groups=dims[2], final=dims[3], pool=dims[4];
    Trial run{d,h,groups,gram,df};
    for(int g=0;g<groups;g++) run.n+=df[g];
    int N=1<<d;
    vector<double> table(d*N,1e100);
    double px=log(run.n),pz=log(run.n)+1.5;
    for(int j=0;j<d;j++){
        vector<int> z;
        for(int q=d;q<h;q++) if(seed[j*h+q]) z.push_back(q);
        auto value=&table[j*N];
        Fit chosen;
        int possible=0;
        for(int i=0;i<d;i++) if(i!=j && (!final || permit[i+d*j])) possible|=1<<i;
        for(int mask=possible;;mask=(mask-1)&possible){
            if(__builtin_popcount(mask)<=3){
                Fit x,best;
                for(int bits=mask;bits;bits&=bits-1) x.add(__builtin_ctz(bits));
                x.nx=x.m;
                auto check=[&](Fit f){
                    run.score(f,j,0,px,pz);
                    if(f.cost<best.cost) best=f;
                };
                check(x);
                for(int a=0;a<(int)z.size();a++){
                    Fit y=x; y.add(z[a]); check(y);
                    for(int b=0;b<a;b++){
                        Fit both=y; both.add(z[b]); check(both);
                    }
                }
                if(!pool) run.score(best,j,4,px,pz);
                value[mask]=best.cost;
                if(best.cost<chosen.cost) chosen=best;
            }
            if(!mask) break;
        }
        if(final){
            run.score(chosen,j,8,px,pz);
            for(int a=0;a<chosen.nx;a++) out[chosen.p[a]+d*j]=clamp(chosen.b[a],-3.,3.);
        } else {
            // Minimum score for each available predecessor set.
            for(int b=1;b<N;b*=2)
              for(int m=0;m<N;m+=2*b)
                for(int r=m;r<m+b;r++) value[r+b]=min(value[r+b],value[r]);
        }
    }
    if(final) return;
    vector<double> dp(N,1e100);
    vector<int> sink(N);
    dp[0]=0;
    for(int m=1;m<N;m++) for(int b=m;b;b&=b-1){
        int j=__builtin_ctz(b), rest=m^(1<<j);
        double cost=dp[rest]+table[j*N+rest];
        if(cost<dp[m]) {dp[m]=cost; sink[m]=j;}
    }
    int m=N-1;
    for(int r=d-1;r>=0;r--){
        int j=sink[m]; order[r]=j+1; m^=1<<j;
    }
}
