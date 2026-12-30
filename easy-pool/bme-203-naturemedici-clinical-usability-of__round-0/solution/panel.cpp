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
    int get(int a,int b){
        auto &bin=row[a][b];
        return bin.empty()?-1:bin[rng.pick(bin.size())];
    }
    // Mix short circuits and longer moves to connect sparse modality strata.
    int circuit(int *e){
        e[0]=rng.pick(n);
        int a=from(e[0]), b=to(e[0]);
        if(a==b) return 1;
        int c=rng.pick(8);
        if(rng.pick(10)<6 && (e[1]=get(b,a))>=0) return 2;
        for(int k=0;k<6;k++,c=rng.pick(8)){
            if(c==a || c==b || (e[1]=get(b,c))<0) continue;
            if((e[2]=get(c,a))>=0) return 3;
            int f=rng.pick(8);
            if(f!=a && f!=b && f!=c && (e[2]=get(c,f))>=0 && (e[3]=get(f,a))>=0) return 4;
        }
        return (e[1]=get(b,a))<0?0:2;
    }
    double loss(const double *s,double w){
        double t=0,peak=0;
        for(int a=0;a<4;a++){
            double q=0;
            for(int j=12*a;j<12*a+12;j++) q+=s[j]*s[j];
            t+=q; peak=max(peak,q);
        }
        return (1-w)*t+w*4*peak;
    }

    // Hash opposite changes in assay counts. Radix five distinguishes
    // all possible four-pair exchanges. Recheck codes after hashing.
    struct Step { int a,b; };
    void polish(int limit){
        vector<double> gram(n*n),linear(n);
        for(int i=0;i<n;i++) for(int k=0;k<=i;k++){
            double z=0;
            for(int j=0;j<D;j++) z+=x[i][j]*x[k][j];
            gram[i*n+k]=gram[k*n+i]=z*8;
        }
        copy(best,best+n,bit.begin());
        vector<vector<Step>> moves(8191);
        vector<int> code(n);
        int power[]={1,5,25,125,625,3125,15625,78125};
        for(int iter=0;iter<30;iter++){
            fill(sum,sum+D,0.);
            for(int k=0;k<n;k++){
                code[k]=power[from(k)]-power[to(k)];
                for(int j=0;j<D;j++) sum[j]+=(1-2*bit[k])*x[k][j];
            }
            for(auto &vec:moves) vec.clear();
            double delta=-1.e-10;
            int keep[4]={-1};
            for(int i=0;i<n;i++){
                double z=0;
                for(int j=0;j<D;j++)z+=sum[j]*x[i][j];
                linear[i]=.5*gram[i*n+i]+4*(2*bit[i]-1)*z;
            }
            auto cross=[&](int i,int j){return (bit[i]==bit[j]?1:-1)*gram[i*n+j];};
            auto test=[&](double d,int i,int j=-1,int k=-1,int l=-1){
                if(d<delta){delta=d;keep[0]=i;keep[1]=j;keep[2]=k;keep[3]=l;}
            };
            vector<int> order(n);
            iota(order.begin(),order.end(),0);
            sort(order.begin(),order.end(),[&](int i,int j){return linear[i]<linear[j];});
            for(int ii=0;ii<limit;ii++){
                int i=order[ii];
                if(!code[i])test(linear[i],i);
                for(auto [a,b]:moves[(819100-code[i])%8191])
                    if(code[a]+code[b]+code[i]==0)test(linear[i]+linear[a]+linear[b]+cross(a,b)+cross(a,i)+cross(b,i),a,b,i);
                for(int jj=ii+1;jj<limit;jj++){ int j=order[jj];
                    double d=linear[i]+linear[j]+cross(i,j);
                    int c=code[i]+code[j];
                    if(!c)test(d,i,j);
                    for(auto [a,b]:moves[(819100-c)%8191]){
                        if(code[a]+code[b]+c==0)test(d+linear[a]+linear[b]+cross(a,b)+cross(a,i)+cross(b,i)+cross(a,j)+cross(b,j),a,b,i,j);
                    }
                }
                for(int jj=0;jj<ii;jj++){int j=order[jj];moves[(819100+code[i]+code[j])%8191].push_back({j,i});}
            }
            double target=loss(sum,.55);
            if(target<record){
                record=target;
                copy(bit.begin(),bit.end(),best);
            }
            if(keep[0]<0) break;
            for(int k:keep) if(k>=0)bit[k]^=1;
        }
    }

    void search(){
        vector<int64_t> winner(n);
        double optimum=1e30;
        double scale=256./n;
        for(int run=0;run<12;run++){
            start();
            record=loss(sum,.55);
            copy(bit.begin(),bit.end(),best);
            // Allow temporary departures from marginal balance during cooling.
            int imbalance[8]={};
            double temp=.65*scale;
            for(int step=0;step<240;step++,temp*=.979){
                double lambda=.01*pow(200.,step/150.);
                double w=.015;
                double val=loss(sum,w);
                for(int i=0;i<250;i++){
                    int e[4],m=1;
                    e[0]=rng.pick(n);
                    if(rng.pick(240)<step) m=circuit(e);
                    if(!m)continue;
                    int a=from(e[0]),b=to(e[0]);
                    bool open=m==1&&a!=b;
                    double penalty=open?2*lambda*(1+imbalance[b]-imbalance[a]):0;
                    double s[D];
                    copy(sum,sum+D,s);
                    for(int b=0;b<m;b++){
                        int k=e[b];
                        double f=4*bit[k]-2;
                        for(int j=0;j<D;j++) s[j]+=f*x[k][j];
                    }
                    double cost=loss(s,w);
                    double diff=cost-val+penalty;
                    if(diff<0 || (diff<16*temp && rng.unit()<exp(-diff/temp))){
                        for(int b=0;b<m;b++) reverseEdge(e[b]);
                        if(open){imbalance[a]--;imbalance[b]++;}
                        copy(s,s+D,sum);
                        val=cost;
                        if(val<record && all_of(imbalance,imbalance+8,[](int v){return v==0;})){
                            double target=loss(s,.55);
                            if(target<record){
                                record=target;
                                copy(bit.begin(),bit.end(),best);
                            }
                        }
                    }
                }
            }
            polish(min(n,110));
            if(record<optimum){
                optimum=record;
                copy(best,best+n,winner.begin());
            }
        }
        record=optimum;
        copy(winner.begin(),winner.end(),best);
        polish(n);
    }
};
extern "C" void plan(int n,int *u,int *v,double *d,int64_t *out){
    Design(n,u,v,d,out).search();
}
