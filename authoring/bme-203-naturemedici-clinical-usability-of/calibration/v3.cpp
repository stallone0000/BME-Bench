#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
using namespace std;

namespace {
constexpr int V=27, D=96;
struct Random {
    uint64_t state=0xbcacd76033551493ULL;
    unsigned draw(){
        state ^= state<<13; state ^= state>>7; state ^= state<<17;
        return state>>32;
    }
    int pick(unsigned m){return (uint64_t(draw())*m)>>32;}
    double unit(){return (draw()+.5)/4294967296.;}
};

struct Planner {
    int n;
    const int *u,*v;
    const double (*x)[D];
    const double *carry;
    Random rng;
    vector<int> s,champion;
    vector<double> gram,bias,field;
    int debt[V];
    double record=1.e100;
    Planner(int n,int *a,int *b,double *rows,double *history):
      n(n),u(a),v(b),x(reinterpret_cast<double (*)[D]>(rows)),carry(history),
      s(n),champion(n),gram(n*n),bias(n),field(n) {
        // Quadratic part of the sum objective. A flip updates an entire
        // vector of marginal costs using one contiguous row of this matrix.
        for(int i=0;i<n;i++){
            for(int c=0;c<D;c++) bias[i]+=4*.85*carry[c]*x[i][c];
            for(int j=0;j<=i;j++){
                double h=0;
                for(int c=0;c<D;c++) h+=x[i][c]*x[j][c];
                gram[n*i+j]=gram[n*j+i]=4*h;
            }
        }
    }
    int from(int i) const {return s[i]>0?u[i]:v[i];}
    int to(int i) const {return s[i]>0?v[i]:u[i];}
    void reset(){
        fill(debt,debt+V,0);
        field=bias;
        for(int i=0;i<n;i++){
            debt[from(i)]++; debt[to(i)]--;
            for(int j=0;j<n;j++) field[j]+=s[i]*gram[n*i+j];
        }
        for(int &d:debt)d/=2;
    }
    void flip(int i){
        debt[from(i)]--; debt[to(i)]++;
        s[i]=-s[i];
        const double *row=&gram[i*n];
        double d=2*s[i];
        for(int j=0;j<n;j++) field[j]+=d*row[j];
    }
    double delta(int i) const {return gram[i*n+i]-s[i]*field[i];}
    double pairCost(int i,int j) const {return 2*s[i]*s[j]*gram[i*n+j];}

    void euler(){
        vector<int> adj[V];
        fill(s.begin(),s.end(),0);
        for(int k=0;k<n;k++){
            adj[u[k]].push_back(k);
            adj[v[k]].push_back(k);
        }
        for(auto &b:adj) for(int i=b.size();i>1;--i) swap(b[i-1],b[rng.pick(i)]);
        for(int a=0;a<V;a++){
            int i=a;
            while(!adj[i].empty()){
                int k=adj[i].back();
                adj[i].pop_back();
                if(s[k])continue;
                s[k]=u[k]==i?1:-1;
                i=to(k);
            }
        }
        reset();
    }
    double value(){
        double y[D]={};
        for(int i=0;i<n;i++) for(int j=0;j<D;j++) y[j]+=s[i]*x[i][j];
        double loss=0,peak=0;
        for(int b=0;b<4;b++){
            double f[2]={};
            for(int view=0;view<2;view++)for(int i=0;i<12;i++){
                int j=view*48+b*12+i;
                double q=y[j]+carry[j];
                f[view]+=.85*q*q+.15*y[j]*y[j];
            }
            double worst=max(f[0],f[1]);
            loss+=.77*worst+.23*min(f[0],f[1]);
            peak=max(peak,worst);
        }
        return loss+.8*peak;
    }
    void save(){
        double q=value();
        if(q<record){champion=s;record=q;}
    }
    // A surplus vertex can always reach a deficit along the oriented edges.
    // Prefer short repairs, breaking ties by their first-order cost.
    void repair(){
        while(true){
            int prev[V],q[V],l=0,r=0;
            fill(prev,prev+V,-1);
            double cost[V]={};
            for(int a=0;a<V;a++)if(debt[a]>0){prev[a]=-2;q[r++]=a;}
            if(!r)return;
            int end=-1;
            while(l<r&&end<0){
                bool next[V]={};
                int stop=r;
                while(l<stop){
                    int a=q[l++];
                    for(int i=0;i<n;i++)if(from(i)==a){
                        int b=to(i);
                        double d=cost[a]+delta(i);
                        if(prev[b]!=-1&&(!next[b]||d>=cost[b]))continue;
                        if(!next[b]){q[r++]=b;next[b]=true;}
                        prev[b]=i;cost[b]=d;
                        if(debt[b]<0&&(end<0||d<cost[end]))end=b;
                    }
                }
            }
            while(prev[end]>=0){
                int i=prev[end];
                end=from(i);
                flip(i);
            }
        }
    }
    void cycles(){
        vector<int> bin[V][V];
        vector<int> pos(n);
        auto add=[&](int i){auto &b=bin[from(i)][to(i)];pos[i]=b.size();b.push_back(i);};
        for(int i=0;i<n;i++)add(i);
        double t=.145*256./n;
        for(int step=0;step<75;step++,t*=.967)for(int rep=0;rep<4*n;rep++){
            int i=rng.pick(n),a=from(i),b=to(i),j=-1;
            double d=delta(i);
            if(a!=b){
                auto &z=bin[b][a];
                if(z.empty())continue;
                j=z[rng.pick(z.size())];
                d+=delta(j)+pairCost(i,j);
            }
            if(d>0&&(d>18*t||rng.unit()>exp(-d/t)))continue;
            if(j<0){flip(i);continue;}
            for(int k:{i,j}){
                auto &z=bin[from(k)][to(k)];pos[z.back()]=pos[k];z[pos[k]]=z.back();z.pop_back();
                flip(k);add(k);
            }
            if(step>30)save();
        }
    }
    void cool(bool warm){
        double scale=256./n;
        double temp=(warm?.135:.34)*scale;
        for(int k=0;k<120;k++,temp*=warm?.982:.974){
            double penalty=scale*.014*exp(.032*k);
            for(int iter=0;iter<4*n;iter++){
                int i=rng.pick(n);
                int a=from(i),b=to(i);
                double d=delta(i);
                if(a!=b)d+=2*penalty*(1+debt[b]-debt[a]);
                if(d<=0 || (d<18*temp && rng.unit()<exp(-d/temp)))flip(i);
            }
        }
        repair();
    }

    // Enumerate short, exactly conserving exchanges. The key for a pair of
    // edges is the sorted multiset of uncancelled tails followed by heads.
    struct Pair {int a,b,next; double d;};
    vector<Pair> pending;
    vector<int> head=vector<int>(1<<16,-1);
    vector<int> used;
    void polish(int limit){
        int id[V][V],m=1;
        for(int i=0;i<V;i++)for(int j=i;j<V;j++)id[i][j]=id[j][i]=m++;
        vector<int> order(n);
        iota(order.begin(),order.end(),0);
        for(int pass=0;pass<50;pass++){
            save();
            for(int pos:used)head[pos]=-1;
            used.clear();pending.clear();
            double best=-1e-11;
            array<int,4> move={-1,-1,-1,-1};
            auto consider=[&](double d,int i,int j,int k,int l){
                if(d<best){best=d;move={i,j,k,l};}
            };
            auto key=[&](int a,int b,int c,int d){
                if(a==b) {a=c;b=d;c=d=-1;}
                else if(a==d){a=c;c=d=-1;}
                else if(c==b){b=d;c=d=-1;}
                else if(c==d)c=d=-1;
                if(c<0)return a==b?0:((a+1)<<9)+(b+1);
                return ((id[a][c]+V)<<9)+(id[b][d]+V);
            };
            auto reverse=[](int k){return ((k&511)<<9)+(k>>9);};
            auto hash=[](unsigned k){return (k*2654435761U)>>16;};
            if(limit<n)nth_element(order.begin(),order.begin()+limit,order.end(),
                                  [&](int i,int j){return delta(i)<delta(j);});
            for(int ii=0;ii<limit;ii++){
                int i=order[ii];
                for(int jj=ii;jj<limit;jj++){
                    int j=jj==ii?-1:order[jj];
                    int h=key(from(i),to(i),j<0?0:from(j),j<0?0:to(j));
                    double d=delta(i)+(j<0?0:delta(j)+pairCost(i,j));
                    if(!h)consider(d,i,j,-1,-1);
                    int want=reverse(h);
                    for(int k=head[hash(want)];k>=0;k=pending[k].next){
                        auto [a,b,_,f]=pending[k];
                        if(key(from(a),to(a),from(b),to(b))!=want)continue;
                        double z=d+f+pairCost(a,i)+pairCost(b,i);
                        if(j>=0)z+=pairCost(a,j)+pairCost(b,j);
                        consider(z,i,j,a,b);
                    }
                }
                for(int jj=0;jj<ii;jj++){
                    int j=order[jj];
                    int bucket=hash(key(from(i),to(i),from(j),to(j)));
                    if(head[bucket]<0)used.push_back(bucket);
                    pending.push_back({i,j,head[bucket],delta(i)+delta(j)+pairCost(i,j)});
                    head[bucket]=int(pending.size())-1;
                }
            }
            if(move[0]<0)return;
            for(int k:move)if(k>=0)flip(k);
        }
        save();
    }
    void search(){
        for(int run=0;run<12;run++){
            bool warm=run%4!=0;
            if(warm){s=champion;reset();}
            else euler();
            cool(warm);cycles();
            polish(min(110,n));
        }
        s=champion;reset();polish(n);
    }
};
}
extern "C" void plan(int n,int *u,int *v,double *d,double *history,int64_t *out){
    Planner p(n,u,v,d,history);
    p.search();
    for(int i=0;i<n;i++)out[i]=p.champion[i]<0;
}
