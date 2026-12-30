// Conditional minimization on complete review paths, with pair exchanges.
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>
using namespace std;

constexpr int K=16, N=5, F=24*21, D=F+6*81, W=401;
struct State {int q,h,u,s;};
using Row=array<int,N>;
struct Path {
    Row x, flow, div;
    int score, alert;
};
struct Site {
    int size, cap, mass, *value;
    double *gram, *mean;
    vector<double> sum;
    double residual[D], target[D];
    vector<int> candidates;

    void change(int k,int sign) {
        auto g=gram+k*size;
        for(int l=0;l<size;l++) sum[l]+=sign*g[l];
    }
    double cost(int k, int count=K) const {
        return gram[k*size+k]+2*(sum[k]-count*mean[k]);
    }
    // For the same matched mass only the cheapest graph can be optimal.
    void envelope(){
        int index[21];
        fill(index,index+21,-1);
        for(int j=0;j<size;j++){
            int &k=index[value[j]];
            if(k<0 || cost(j)<cost(k)) k=j;
        }
        candidates.clear();
        for(int k:index) if(k>=0) candidates.push_back(k);
    }
    void extend(State &z, Path &p, int i, int j){
        p.x[i]=j;
        int v=value[j], miss=mass-v;
        p.flow[i]=(z.q*4+z.h)*21+v;
        z.s+=v;
        z.q=max(0,z.q-cap)+2*(miss/10)+miss%10;
        z.h=z.q>5?3:max(z.h-1,0);
        z.u+=max(0,z.q-5);
        z.q=min(5,z.q);
        p.div[i]=F+81*z.q+z.u;
        p.score=z.s; p.alert=(z.h>0);
    }
};
struct Engine {
    int n,w;
    Site a[N];
    State start[K];
    Path rows[K]{}, best{};
    double low;
    struct Cdf {
        double gap[W+1], price[W+1], second[W+1];
        double wt;
        int len;
        void init(double *p, int size){
            len=size;
            for(int k=0;k<len;k++) gap[k]=-K*p[k];
        }
        void change(int s, int sign){
            for(int k=s;k<len;k++) gap[k]+=sign;
        }
        void prices(){
            price[len]=second[len]=0;
            for(int k=len-1;k>=0;k--){
                price[k]=price[k+1]+wt*(abs(gap[k]+1)-abs(gap[k]));
                second[k]=second[k+1]+wt*(abs(gap[k]+2)-abs(gap[k]+1));
            }
        }
        double pair_cost(int s,int t) const {
            return price[min(s,t)]+second[max(s,t)];
        }
        double cost() const {
            double v=0;
            for(int k=0;k<len;k++) v+=abs(gap[k]);
            return wt*v;
        }
    } full, group[2];
    double wf=.125, wd=.12;
    mt19937 gen{58103};
    int order[K];

    void change(const Path &p,int sign,bool local=true){
        for(int i=0;i<n;i++){
            if(local) a[i].change(p.x[i],sign);
            a[i].residual[p.flow[i]]+=sign;
            a[i].residual[p.div[i]]+=sign;
        }
        full.change(p.score,sign);
        group[p.alert].change(p.score,sign);
    }
    void prices(){
        full.prices();
        for(auto &g:group) g.prices();
    }
    void search(int i,State z,Path &p,double val){
        if(i==n){
            val+=full.price[z.s]+group[p.alert].price[z.s];
            if(val<low-1e-10) {best=p;low=val;}
            return;
        }
        auto &b=a[i];
        for(int j:b.candidates){
            State y=z;
            b.extend(y,p,i,j);
            search(i+1,y,p,val+b.cost(j)+2*(wf*b.residual[p.flow[i]]+wd*b.residual[p.div[i]]));
        }
    }
    void replace(int r){
        change(rows[r],-1);
        prices();
        for(int i=0;i<n;i++) a[i].envelope();
        low=1e100;
        Path p{};
        search(0,start[r],p,0);
        rows[r]=best;
        change(best,1);
    }
    void exchange(int r,int t){
        auto &x=rows[r], &y=rows[t];
        int active=0;
        for(int i=0;i<n;i++) if(a[i].value[x.x[i]]!=a[i].value[y.x[i]]) active|=1<<i;
        if(!active) return;
        change(x,-1,false); change(y,-1,false);
        prices();
        double bestval=1e100;
        Path left{},right{};
        int mask=0;
        do{
            Path u{},v{};
            State p=start[r],q=start[t];
            double f=0,d=0;
            for(int i=0;i<n;i++){
                auto &b=a[i];
                bool swap=(mask>>i)&1;
                b.extend(p,u,i,swap?y.x[i]:x.x[i]);
                b.extend(q,v,i,swap?x.x[i]:y.x[i]);
                auto delta=[&](int j,int k){return b.residual[j]+b.residual[k]+(j==k);};
                f+=delta(u.flow[i],v.flow[i]);
                d+=delta(u.div[i],v.div[i]);
            }
            double val=2*(wf*f+wd*d)+full.pair_cost(p.s,q.s);
            val+=u.alert==v.alert ? group[u.alert].pair_cost(p.s,q.s)
                 : group[u.alert].price[p.s]+group[v.alert].price[q.s];
            if(val<bestval-1e-10){bestval=val; left=u;right=v;}
            mask=(mask-active)&active;
        }while(mask);
        x=left; y=right;
        change(x,1,false); change(y,1,false);
    }
    double objective(){
        double v=0;
        for(int i=0;i<n;i++){
            auto &b=a[i];
            for(auto &p:rows){
                int k=p.x[i];
                v+=b.sum[k]-2*K*b.mean[k];
            }
            for(int j=0;j<D;j++) v+=(j<F?wf:wd)*pow(b.residual[j],2);
        }
        v+=full.cost()+group[0].cost()+group[1].cost();
        return v;
    }
    void initialize(double *cdf,int trial){
        full.init(cdf,w);
        for(int j=0;j<2;j++) group[j].init(cdf+w+j*(w+1),w+1);
        for(int i=0;i<n;i++){
            auto &b=a[i];
            copy(b.target,b.target+D,b.residual);
            b.sum.assign(b.size,0.);
            if(trial) shuffle(order,order+K,gen);
            for(int j=0;j<K;j++){
                int k=0;
                for(int l=1;l<b.size;l++) if(b.cost(l,j+1)<b.cost(k,j+1)) k=l;
                rows[order[j]].x[i]=k;
                b.change(k,1);
            }
            for(int pass=0;pass<10;pass++){
                bool moved=false;
                shuffle(order,order+K,gen);
                for(int r:order){
                    int &k=rows[r].x[i],old=k;
                    b.change(old,-1);
                    for(int l=0;l<b.size;l++) if(b.cost(l)<b.cost(k)-1e-10) k=l;
                    b.change(k,1);
                    moved|=k!=old;
                }
                if(!moved) break;
            }
        }
        for(int r=0;r<K;r++){
            State z=start[r];
            for(int i=0;i<n;i++) a[i].extend(z,rows[r],i,rows[r].x[i]);
            change(rows[r],1,false);
        }
    }
};

extern "C" void balance(int n,int w,int variant,int *initial,int *caps,int *mass,
        int *sizes,int *value,double *gram,double *mean,double *targets,double *cdf,int *out){
    Engine e;
    e.n=n; e.w=w;
    iota(e.order,e.order+K,0);
    for(int j=0;j<K;j++,initial+=4)
        e.start[j]={initial[0],initial[1],initial[2],initial[3]};
    for(int i=0;i<n;i++){
        auto &b=e.a[i];
        int l=sizes[i];
        b.size=l; b.cap=caps[i]; b.mass=mass[i];
        b.gram=gram; b.value=value; b.mean=mean;
        gram+=l*l; value+=l; mean+=l;
        for(int j=0;j<D;j++) b.target[j]=-K*(*targets++);
    }
    double denom=.0005*K*w;
    for(int k=0;k<w;k++) denom+=abs(K*cdf[k]-round(K*cdf[k]));
    double by_status=.0005*K*2*(w+1);
    for(int k=w;k<3*w+2;k++) by_status+=abs(K*cdf[k]-round(K*cdf[k]));
    double optimum=1e100;
    for(int trial=0;trial<(variant==2?1:4);trial++){
        e.initialize(cdf,trial);
        for(int sweep=0;sweep<9;sweep++){
            double scale=n*min(1.,.18+.22*sweep);
            e.full.wt=1.25*scale/denom;
            for(auto &g:e.group) g.wt=.88*scale/by_status;
            if(variant!=2){
                shuffle(e.order,e.order+K,e.gen);
                for(int j=0;j<K;j++) for(int k=0;k<j;k++)
                    e.exchange(e.order[j],e.order[k]);
            }
            if(!variant){
                shuffle(e.order,e.order+K,e.gen);
                for(int j:e.order) e.replace(j);
            }
        }
        double obj=e.objective();
        if(obj<optimum){
            optimum=obj;
            for(auto &p:e.rows) {copy_n(p.x.begin(),n,out); out+=n;}
            out-=K*n;
        }
    }
}
