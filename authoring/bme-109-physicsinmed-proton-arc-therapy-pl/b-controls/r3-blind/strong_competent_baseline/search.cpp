#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>
using namespace std;

namespace {
struct Mask {
    vector<pair<int,double>> hits;
    double burden=0;
};
struct Window {int start; vector<int> depth;};
struct Path {
    vector<int> choice,a,r,speed,phase,trim;
    double overhead;
};
struct Fit {
    double cold=0, hot=0, burden=0, floorCost=0;
};
double sq(double x){return x*x;}
struct Engine {
    const double *p,*irr,*matrix,*wet,*q;
    const int *index;
    int N,V,A,L,H;
    vector<vector<Window>> slots;
    mt19937 rng{70183};
    vector<Mask> table;
    vector<int> built;
    vector<double> coverage;
    vector<array<const Mask*,9>> masks;
    Fit fit;
    Engine(double* params,int* data,double* exposure,int* ix,double* costs,double* depth,double* risk)
        :p(params),irr(exposure),matrix(costs),wet(depth),q(risk),index(ix),
         N(p[0]),V(p[1]),A(p[2]),L(p[3]),H(L*int(p[4])),slots(N),coverage(H) {
        int maxDepth=0;
        for(auto &slot: slots) {
            slot.resize(*data++);
            for(auto &w:slot){
                w.start=*data++;
                int count=*data++;
                w.depth.assign(data,data+count);
                data+=count;
                maxDepth=max(maxDepth,w.depth.front());
            }
        }
        stride=maxDepth+5;
        table.resize(stride*A*8);
        built.resize(table.size());
    }
    int stride;
    int pick(int n){return rng()%n;}
    double uniform(){return rng()*(1./4294967296.);}
    const Mask* ray(int a,int phase,int range){
        int j = phase*A+a, key=j*stride+range;
        Mask &m=table[key];
        if(!built[key]){
            built[key]=1;
            for(int k=0;k<H;k++){
                double w=wet[j*H+k];
                if(w<range && w>range-p[5]){
                    double loss=q[j*L+k%L];
                    m.burden+=loss*loss;
                    if(loss<1)m.hits.emplace_back(k,1-loss);
                }
            }
        }
        return &m;
    }
    Path trace(vector<int> choice){
        Path x;
        x.choice=choice;
        for(int s=0;s<N;s++){
            auto &w=slots[s][choice[s]];
            for(int j=0;j<int(w.depth.size());j++){
                x.a.push_back(w.start+j);
                x.r.push_back(w.depth[j]);
            }
        }
        int n=x.a.size();
        x.trim.assign(n,0);
        x.speed.resize(n);
        x.phase.resize(n);
        vector<double>d(n*V,INFINITY);
        vector<int>prev(n*V);
        d[0]=0;
        for(int j=1;j<n;j++){
            auto edge=matrix+index[x.a[j-1]*A+x.a[j]]*V*V;
            for(int u=0;u<V;u++){
                double from=d[(j-1)*V+u];
                if(!isfinite(from))continue;
                for(int v=0;v<V;v++){
                    double t=from+edge[u*V+v];
                    if(t<d[j*V+v]){
                        d[j*V+v]=t;
                        prev[j*V+v]=u;
                    }
                }
            }
        }
        int v=0;
        for(int j=n-1;j>=0;j--){
            x.speed[j]=v;
            double mid=d[j*V+v]+.5*irr[x.a[j]];
            x.phase[j]=int(floor(8*(mid/p[6]+p[7])))%8;
            v=prev[j*V+v];
        }
        x.overhead=d[(n-1)*V]+irr[x.a.back()]-p[10];
        return x;
    }
    // Incremental losses include exact uncertainty scenarios, no subsampling.
    Fit loss(double z)const{
        return {sq(min(0.,z-p[8]+1)),sq(max(0.,z-p[8]-1)),0,sq(min(0.,z-p[9]))};
    }
    void apply(int j,int shift,int sign){
        auto &m=*masks[j][4+shift];
        fit.burden+=sign*m.burden;
        for(auto [k,delta]:m.hits){
            double before=coverage[k],after=before+sign*delta;
            auto a=loss(before),b=loss(after);
            fit.cold+=b.cold-a.cold;
            fit.hot+=b.hot-a.hot;
            fit.floorCost+=b.floorCost-a.floorCost;
            coverage[k]=after;
        }
    }
    void reset(const Path& x){
        fill(coverage.begin(),coverage.end(),0.);
        fit=loss(0.);
        fit.cold*=H;fit.floorCost*=H;
        masks.resize(x.r.size());
        for(int j=0;j<int(x.r.size());j++){
            for(int u=-4;u<=4;u++)masks[j][u+4]=ray(x.a[j],x.phase[j],x.r[j]+u);
            apply(j,x.trim[j],1);
        }
    }
    double score(const Path& x){
        double a=fit.cold/(H*p[11]),b=fit.hot/(H*p[12]),
               c=fit.burden/(H*p[13]),d=x.overhead/p[14];
        return max({a,b,c,d})+.15*(a+b+c+d)+fit.floorCost;
    }
    bool legal(const Path& x,int j,int t){
        int r=x.r[j]+t;
        return (j==0 || x.r[j]>x.r[j-1] || (abs(x.trim[j-1]-t)<=1 && x.r[j-1]+x.trim[j-1]>r))
            && (j+1==int(x.r.size()) || x.r[j]<x.r[j+1] || (abs(x.trim[j+1]-t)<=1 && r>x.r[j+1]+x.trim[j+1]));
    }
    double polish(Path& x,int sweeps){
        vector<int> order(x.r.size());
        iota(order.begin(),order.end(),0);
        for(int rep=0;rep<sweeps;rep++){
            shuffle(order.begin(),order.end(),rng);
            bool changed=false;
            for(int j:order){
                int old=x.trim[j],best=old;
                double val=score(x);
                apply(j,old,-1);
                for(int t=-4;t<=4;t++)if(t!=old && legal(x,j,t)){
                    apply(j,t,1);
                    double alt=score(x);
                    if(alt<val-1e-9){val=alt;best=t;}
                    apply(j,t,-1);
                }
                apply(j,best,1);
                changed|=best!=old;
                x.trim[j]=best;
            }
            if(!changed)break;
        }
        return score(x);
    }
    vector<int> sample(){
        vector<int> choice(N);
        for(int s=0;s<N;s++)choice[s]=pick(slots[s].size());
        return choice;
    }
    Path solve(){
        // Steepest coordinate repair for every shortlisted geometry,
        // then iterated sector neighbourhood search with warm starts.
        double best=INFINITY;
        Path winner;
        for(int run=0;run<8;run++){
            Path x;
            double cur=INFINITY;
            for(int i=0;i<48;i++){
                Path y=trace(sample());
                reset(y);
                double v=score(y);
                if(v<cur){cur=v;x=move(y);}
            }
            reset(x);
            cur=polish(x,12);
            for(int it=0;it<18;it++){
                vector<pair<double,Path>> candidates;
                int s=it%N;
                for(int j=0;j<int(slots[s].size());j++){
                    if(j==x.choice[s])continue;
                    auto next=x.choice;
                    next[s]=j;
                    Path y=trace(next);
                    int k=0;
                    for(int h=0;h<int(y.a.size());h++){
                        while(k<int(x.a.size()) && x.a[k]<y.a[h])++k;
                        if(k<int(x.a.size()) && x.a[k]==y.a[h] && x.r[k]==y.r[h] &&
                            x.phase[k]==y.phase[h] && legal(y,h,x.trim[k])) y.trim[h]=x.trim[k];
                    }
                    reset(y);
                    candidates.emplace_back(score(y),move(y));
                }
                sort(candidates.begin(),candidates.end(),[](auto& a,auto& b){return a.first<b.first;});
                for(int i=0;i<min(4,int(candidates.size()));i++){
                    Path &y=candidates[i].second;
                    reset(y);
                    double alt=polish(y,6);
                    if(alt<cur){x=y;cur=alt;}
                }
            }
            if(cur<best){best=cur;winner=x;}
        }
        return winner;
    }
};
}
extern "C" void solve(double*p,int*d,double*ex,int*ix,double*mat,double*w,double*q,int*out){
    Engine opt(p,d,ex,ix,mat,w,q);
    auto x=opt.solve();
    *out++=x.a.size();
    for(auto v:x.choice)*out++=v;
    for(auto v:x.trim)*out++=v;
    for(auto v:x.speed)*out++=v;
}
