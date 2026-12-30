#include <algorithm>
#include <cmath>
#include <random>
using namespace std;

constexpr int N=16, D=40, S=8;
extern "C" void optimize(int n,int poses,int dim,double bw,
        double* f,double* target,double* cost,double* bond,
        int* k,int* g,int* outH,int* outL) {
    mt19937 gen(92461);
    auto pick=[&](int m){return int((uint64_t(gen())*m)>>32);};
    auto feat=[&](int h,int a){return f+(h*n+a)*dim;};
    auto C=[&](int i,int a,int count){return cost[(i*13+a)*9+count];};
    double best=1e50;
    int initH[S],initL[S*N];
    copy_n(outH,S,initH);
    copy_n(outL,S*n,initL);
    for(int rep=0;rep<3;rep++) {
        int h[S],l[S*N],cnt[N][13]={};
        copy_n(initH,S,h);
        copy_n(initL,S*n,l);
        double r[N][D],e[N][N],obj=0;
        for(int i=0;i<n;i++){
            for(int d=0;d<dim;d++) r[i][d]=-target[i*dim+d];
            for(int j=0;j<n;j++) e[i][j]=-S*bond[i*n+j];
            for(int s=0;s<S;s++){
                int a=l[s*n+i];
                cnt[i][k[a]]++;
                for(int d=0;d<dim;d++) r[i][d]+=feat(h[s],a)[d];
                for(int j=0;j<n;j++) e[i][j]+=g[a*n+l[s*n+j]];
            }
            for(int d=0;d<dim;d++) obj+=r[i][d]*r[i][d];
            for(int a=0;a<13;a++) obj+=C(i,a,cnt[i][a]);
            for(int j=0;j<n;j++) obj+=bw*e[i][j]*e[i][j];
        }
        auto record=[&](){
            if(obj<best){
                best=obj;
                copy_n(h,S,outH);
                copy_n(l,S*n,outL);
            }
        };
        record();
        const int steps=55000;
        for(int step=0;step<steps;step++){
            int s=pick(S),i=pick(n),j=pick(n-1);
            j+=j>=i;
            auto row=l+s*n;
            int a=row[i],b=row[j],u=k[a],v=k[b];
            int nh=pick(24)==0 ? pick(poses) : h[s];
            double delta=0;
            if(nh!=h[s]){
                for(int z=0;z<n;z++) {
                    auto before=feat(h[s],row[z]),after=feat(nh,row[z]);
                    for(int d=0;d<dim;d++){
                        double x=after[d]-before[d];
                        delta+=x*(x+2*r[z][d]);
                    }
                }
            } else {
                if(u!=v){
                    auto change=[&](int z,int type,int inc){
                        int m=cnt[z][type];
                        return C(z,type,m+inc)-C(z,type,m);
                    };
                    delta=change(i,u,-1)+change(i,v,1)+change(j,u,1)+change(j,v,-1);
                }
                auto A=feat(h[s],a),B=feat(h[s],b);
                for(int d=0;d<dim;d++){
                    double x=B[d]-A[d];
                    delta+=2*x*(x+r[i][d]-r[j][d]);
                }
                double val=0;
                for(int z=0;z<n;z++) if(z!=i && z!=j){
                    int x=g[b*n+row[z]]-g[a*n+row[z]];
                    val+=x*(x+e[i][z]-e[j][z]);
                }
                delta+=4*bw*val;
            }
            double T=12.0*exp(-6.5*step/steps);
            if(delta>0 && (delta>30*T || (gen()+.5)/4294967296.>=exp(-delta/T))) continue;
            obj+=delta;
            if(nh!=h[s]){
                for(int z=0;z<n;z++)
                    for(int d=0;d<dim;d++) r[z][d]+=feat(nh,row[z])[d]-feat(h[s],row[z])[d];
                h[s]=nh;
            } else {
                cnt[i][u]--;cnt[i][v]++;cnt[j][u]++;cnt[j][v]--;
                for(int d=0;d<dim;d++){
                    double x=feat(h[s],b)[d]-feat(h[s],a)[d];
                    r[i][d]+=x;r[j][d]-=x;
                }
                for(int z=0;z<n;z++) if(z!=i && z!=j){
                    int x=g[b*n+row[z]]-g[a*n+row[z]];
                    e[i][z]+=x;e[z][i]+=x;
                    e[j][z]-=x;e[z][j]-=x;
                }
                swap(row[i],row[j]);
            }
            record();
        }
    }
}
