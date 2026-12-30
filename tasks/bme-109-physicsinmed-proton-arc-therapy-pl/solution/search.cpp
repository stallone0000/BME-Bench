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
    bool refine=false;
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
        double c=fit.cold/H, h=fit.hot/H, b=fit.burden/H, t=x.overhead;
        // Explore using smooth losses before enforcing the individual budgets.
        if(!refine)return c+h+.35*b+.006*t+10*fit.floorCost;
        c/=p[11]; h/=p[12]; b/=p[13]; t/=p[14];
        return max({c,h,b,t})+.04*(c+h+b+t)+10*fit.floorCost;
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
    double anneal(Path& x,int steps){
        int n=x.r.size();
        double best=score(x);
        auto saved=x.trim;
        for(int i=0;i<steps;i++){
            int j=pick(n),end=j+1,delta=pick(2)?1:-1;
            // Extend a proposed step through any active slew constraints.
            int width=pick(3)?1:2+pick(5);
            while(end<n && end<j+width && x.r[end]<x.r[end-1])++end;
            while(j>0 && x.r[j]<x.r[j-1] &&
                 (abs(x.trim[j]+delta-x.trim[j-1])>1 ||
                  x.r[j]+x.trim[j]+delta>=x.r[j-1]+x.trim[j-1]))--j;
            while(end<n && x.r[end]<x.r[end-1] &&
                 (abs(x.trim[end-1]+delta-x.trim[end])>1 ||
                  x.r[end-1]+x.trim[end-1]+delta<=x.r[end]+x.trim[end]))++end;
            bool valid=true;
            for(int k=j;k<end;k++)if(abs(x.trim[k]+delta)>4)valid=false;
            if(!valid)continue;
            auto before=fit;
            double old=score(x);
            for(int k=j;k<end;k++){
                apply(k,x.trim[k],-1);
                x.trim[k]+=delta;
                apply(k,x.trim[k],1);
            }
            double next=score(x);
            double temp=(refine?.25:.04)*exp(-5.*i/steps);
            if(next<best){
                best=next;saved=x.trim;
            }else if(next>old && uniform()>exp((old-next)/temp)){
                for(int k=j;k<end;k++){
                    apply(k,x.trim[k],-1);
                    x.trim[k]-=delta;
                    apply(k,x.trim[k],1);
                }
                fit=before;
            }
        }
        x.trim=saved;
        reset(x);
        return polish(x,4);
    }
    vector<int> sample(){
        vector<int> choice(N);
        for(int s=0;s<N;s++)choice[s]=pick(slots[s].size());
        return choice;
    }
    Path solve(){
        using Entry=pair<double,Path>;
        vector<Entry> pool;
        auto rank=[](auto &a,auto &b){return a.first<b.first;};
        for(int gen=0;gen<30;gen++){
            vector<Entry> trials;
            for(int rep=0;rep<80;rep++){
                auto choices=sample();
                if(!pool.empty() && rep<74){
                    choices=pool[pick(pool.size())].second.choice;
                    if(pick(3)==0){
                        auto &other=pool[pick(pool.size())].second.choice;
                        int cut=pick(N);
                        copy(other.begin()+cut,other.end(),choices.begin()+cut);
                    }
                    for(int j=1+pick(3);j;j--){
                        int s=pick(N);
                        choices[s]=pick(slots[s].size());
                    }
                }
                Path x=trace(choices);
                reset(x);
                double val=score(x);
                trials.emplace_back(val,move(x));
            }
            sort(trials.begin(),trials.end(),rank);
            for(int k=0;k<18;k++){
                auto x=move(trials[k<14?k:14+pick(66)].second);
                if(x.a.empty())continue;
                if(any_of(pool.begin(),pool.end(),[&](auto &y){return y.second.choice==x.choice;}))continue;
                reset(x);
                double val=polish(x,3);
                if(pool.empty() || val<pool.back().first+1.2){
                    val=anneal(x,1800);
                    pool.emplace_back(val,move(x));
                }
            }
            sort(pool.begin(),pool.end(),rank);
            if(pool.size()>10)pool.resize(10);
        }
        for(auto &[val,x]:pool){
            reset(x);
            val=anneal(x,18000);
        }
        // Re-optimize each finalist against the supplied case ceilings.
        // Keep the incumbent as a candidate throughout the constrained pass.
        refine=true;
        for(auto &[val,x]:pool){
            reset(x);
            val=anneal(x,3500);
            if(*min_element(coverage.begin(),coverage.end())<p[9]) val=INFINITY;
        }
        return min_element(pool.begin(),pool.end(),rank)->second;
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
