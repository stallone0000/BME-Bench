#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <numeric>
#include <random>
using namespace std;
constexpr int D=48;
struct Engine {
    uint64_t state=0x4a22682717653ca9ULL;
    unsigned draw() {
        state ^= state<<13; state ^= state>>7; state ^= state<<17;
        return state>>32;
    }
    int pick(unsigned m){ return (uint64_t(draw())*m)>>32; }
    double unit(){return (draw()+0.5)/4294967296.;}
};
struct Design {
    int n;
    const int *u,*v;
    const double (*x)[D];
    int64_t *best;
    Engine rng;
    vector<int> row[8][8];
    vector<int> loc,bit;
    double record=1e30;
    double sum[D];
    Design(int n,int *a,int *b,double *d,int64_t *ans):
        n(n),u(a),v(b),x(reinterpret_cast<double (*)[D]>(d)),best(ans),loc(n),bit(n){}
    int from(int k){return bit[k]?v[k]:u[k];}
    int to(int k){return bit[k]?u[k]:v[k];}
    void add(int k) {
        auto &bin=row[from(k)][to(k)];
        loc[k]=bin.size();
        bin.push_back(k);
    }
    void reverseEdge(int k){
        auto &bin=row[from(k)][to(k)];
        loc[bin.back()]=loc[k];
        bin[loc[k]]=bin.back();
        bin.pop_back();
        bit[k]^=1;
        add(k);
    }
    void start(){
        vector<int> adj[8];
        for(auto &r:row) for(auto &b:r) b.clear();
        for(int k=0;k<n;k++){
            adj[u[k]].push_back(k);
            adj[v[k]].push_back(k);
            bit[k]=-1;
        }
        for(auto &b:adj) for(int i=b.size();i>1;--i) swap(b[i-1],b[rng.pick(i)]);
        for(int i=0;i<8;i++){
            int a=i;
            while(!adj[a].empty()){
                int k=adj[a].back();
                adj[a].pop_back();
                if(bit[k]>=0) continue;
                bit[k]=(u[k]!=a);
                add(k);
                a=to(k);
            }
        }
        fill(sum,sum+D,0.);
        for(int k=0;k<n;k++) for(int j=0;j<D;j++) sum[j]+=(1-2*bit[k])*x[k][j];
    }
    double loss(const double *s,double w){
        double t=0,ss=0,peak=0;
        for(int a=0;a<4;a++){
            double q=0;
            for(int j=12*a;j<12*a+12;j++) q+=s[j]*s[j];
            t+=q; ss+=q*q; peak=max(peak,q);
        }
        return (1-w)*t+w*4*peak;
    }
    void search(){
        // Exact quadratic block deltas for all one- and two-case-pair
        // exchanges, plus directed triangles. Vary scalarization across starts.
        using V=array<double,4>;
        vector<V> gram(n*n),linear(n);
        for(int i=0;i<n;i++)for(int k=0;k<=i;k++){
            V g={};
            for(int j=0;j<D;j++) g[j/12]+=x[i][j]*x[k][j];
            gram[i*n+k]=gram[k*n+i]=g;
        }
        for(int run=0;run<24;run++){
            start();
            double w[]={0,.08,.18,.32};
            for(;;){
                V base={};
                for(int j=0;j<D;j++) base[j/12]+=sum[j]*sum[j];
                double bestCost=loss(sum,w[run%4]);
                int keep[3]={-1,-1,-1};
                for(int i=0;i<n;i++){
                    V a={};
                    for(int j=0;j<D;j++) a[j/12]+=sum[j]*x[i][j];
                    for(int j=0;j<4;j++) linear[i][j]=4*(gram[i*n+i][j]+(2*bit[i]-1)*a[j]);
                }
                auto check=[&](int i,int k=-1,int l=-1){
                    double t=0,peak=0;
                    for(int j=0;j<4;j++){
                        double z=base[j]+linear[i][j];
                        if(k>=0) z+=linear[k][j]+(bit[i]==bit[k]?8:-8)*gram[i*n+k][j];
                        if(l>=0) z+=linear[l][j]+(bit[i]==bit[l]?8:-8)*gram[i*n+l][j]+(bit[k]==bit[l]?8:-8)*gram[k*n+l][j];
                        t+=z;
                        peak=max(peak,z);
                    }
                    double val=(1-w[run%4])*t+w[run%4]*4*peak;
                    if(val<bestCost-1e-11){
                        keep[0]=i;keep[1]=k;keep[2]=l;bestCost=val;
                    }
                };
                for(int a=0;a<8;a++){
                    for(int i:row[a][a]){
                        check(i);
                        for(int b=0;b<=a;b++) for(int k:row[b][b]) if(b<a||k<i) check(i,k);
                    }
                    for(int b=a+1;b<8;b++) for(int i:row[a][b]){
                        for(int k:row[b][a]) check(i,k);
                        for(int c=a+1;c<8;c++) if(c!=b)
                            for(int k:row[b][c]) for(int l:row[c][a]) check(i,k,l);
                    }
                }
                if(keep[0]==-1) break;
                for(int k:keep)if(k>=0){
                    for(int j=0;j<D;j++)sum[j]+=(4*bit[k]-2)*x[k][j];
                    reverseEdge(k);
                }
                double target=loss(sum,.8);
                if(target<record){
                    record=target;
                    copy(bit.begin(),bit.end(),best);
                }
            }
        }
    }
};
extern "C" void plan(int n,int *u,int *v,double *d,int64_t *out){
    Design(n,u,v,d,out).search();
}
