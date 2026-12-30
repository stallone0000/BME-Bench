#include "path.hpp"
namespace {
using Vec = vector<double>;
using Signal = array<double,6>; // cycle-major, deviations from the original homolog
struct State {
    double logp;
    vector<Signal> waves;
};
double bin(int n,int k) {
    double p=ldexp(1.,-n);
    for(int i=1;i<=k;++i) p*=double(n-i+1)/i;
    return p;
}
struct Run {
    int chr,hap,a,b;
    int len() const {return abs(a-b)+1;}
    int dir() const {return a<=b ? 1:-1;}
};
using Arm=vector<Run>;
long long lengthOf(const Arm& arm) {
    long long n=0;
    for(auto r:arm) n+=r.len();
    return n;
}
// The gain product traverses the suffix a second time in reverse.
Arm split(const Arm& arm,long long prefix,bool gain) {
    Arm out;
    if(gain) {
        out=arm;
        prefix=lengthOf(arm)-prefix;
    }
    for(int j=0;prefix>0;++j) {
        Run r=gain ? arm.at(arm.size()-1-j):arm.at(j);
        if(gain) swap(r.a,r.b);
        int n=min<long long>(prefix,r.len());
        r.b=r.a+(n-1)*r.dir();
        out.push_back(r);
        prefix-=n;
    }
    return out;
}
vector<State> profile(const Genome& g,const path& p) {
    int W=g.windows.size();
    vector<State> out;
    Arm arm;
    map<int,long long> offset;
    bool started=!p.n_centromere;
    for(int i=0;i<(int)p.nodes.size();i+=2) {
        int id=p.nodes[i]/2;
        auto [c,h,l,r]=g.intervals[id];
        bool rev=p.nodes[i]&1;
        if(!started && l<=CENT_STARTS[c] && r>=CENT_ENDS[c]) {
            started=true;
            if(rev) r=CENT_STARTS[c]-1;
            else l=CENT_ENDS[c]+1;
        }
        if(!started || l>r) continue;
        if(rev) swap(l,r);
        for(int k=0;k<(int)g.sites.size();k++) if(g.sites[k].interval==id) {
            int x=g.sites[k].after;
            offset[k]=lengthOf(arm)+(rev? l-x:x-l+1);
        }
        arm.push_back({c,h,l,r});
    }
    auto add=[&](State& s,int t,const Arm& a,int mult) {
        for(auto r:a) for(int i=0;i<W;i++) {
            auto &w=g.windows[i];
            if(w.chr!=r.chr) continue;
            int n=min(w.hi,max(r.a,r.b))-max(w.lo,min(r.a,r.b))+1;
            if(n>0) s.waves[i][2*t+r.hap]+=double(n)*mult/(w.hi-w.lo+1);
        }
    };
    if(p.n_centromere) {
        for(auto [k,b]:offset) for(int bits=0;bits<8;bits++) {
            State s{log(g.sites[k].weight),vector<Signal>(W)};
            Arm a=arm;
            for(int t=0;t<3;t++) {
                auto cut=t==0 ? b : lengthOf(a)*(t==1?g.q2:g.q3)/100;
                a=split(a,cut,bits&(4>>t));
                add(s,t,a,1);
                add(s,t,arm,-1);
            }
            out.push_back(move(s));
        }
    } else {
        int unit=p.is_circle?1:2;
        for(int i=0;i<=2;i+=unit) for(int j=0;j<=2*i;j+=unit)
            for(int k=0;k<=2*j;k+=unit) {
                State s{log(bin(2/unit,i/unit)*bin(2*i/unit,j/unit)*bin(2*j/unit,k/unit)),vector<Signal>(W)};
                add(s,0,arm,i-1);
                add(s,1,arm,j-1);
                add(s,2,arm,k-1);
                out.push_back(move(s));
            }
    }
    return out;
}

struct Factor {
    vector<int> scope;
    Vec logw;
};
struct Problem {
    vector<int> dims;
    vector<Factor> factors;
    vector<vector<State>> states;
    int n;
    Problem(const Genome& g) {
        int P=g.paths.size(), C=g.chromosomes.size();
        n=P+C+1;
        dims.resize(n);
        for(auto& p:g.paths) {
            states.push_back(profile(g,p));
            dims[p.id]=states.back().size();
            Factor f{{p.id},{}};
            for(auto& s:states.back()) f.logw.push_back(s.logp);
            factors.push_back(move(f));
        }
        int phase[23]={};
        for(int i=0;i<C;i++) {
            auto c=g.chromosomes[i];
            int v=phase[c.id]=P+i;
            double a=c.flip,b=g.phase_switch;
            dims[v]=4;
            factors.push_back({{v},{log((1-a)*(1-b)),log((1-a)*b),log(a*b),log(a*(1-b))}});
        }
        dims.back()=2;
        factors.push_back({{n-1},{log1p(-g.swap_prior),log(g.swap_prior)}});
        map<vector<int>,int> cache;
        for(int i=0;i<(int)g.windows.size();i++) {
            auto w=g.windows[i];
            vector<int> scope;
            int count=1;
            for(int j=0;j<P;j++) {
                bool hit=false;
                for(auto& s:states[j]) if(s.waves[i]!=Signal{}) { hit=true; break; }
                if(hit) {scope.push_back(j); count*=dims[j];}
            }
            if(!scope.size()) continue;
            int paths=scope.size();
            scope.push_back(phase[w.chr]);
            scope.push_back(n-1);
            if(!cache.count(scope)) {
                cache[scope]=factors.size();
                factors.push_back({scope,Vec(count*8)});
            }
            auto& a=factors[cache[scope]].logw;
            for(int x=0;x<count;x++) {
                Signal d{};
                int idx=x;
                for(int j=0;j<paths;j++) {
                    int v=scope[j];
                    auto& h=states[v][idx%dims[v]].waves[i];
                    for(int k=0;k<6;k++) d[k]+=h[k];
                    idx/=dims[v];
                }
                double cost[2][2]={}, ph[2][2]={};
                for(int t=0;t<3;t++) {
                    double u=d[2*t],v=d[2*t+1];
                    if(t==1) u=2*d[0]-u,v=2*d[1]-v;
                    double y=t?log1p((u+v)/3.):u+v;
                    double z=t?(u-v)/(3+u+v):u-v;
                    for(int h=0;h<2;h++) {
                        auto &r=t?g.late[i][(t-1)^h]:w;
                        auto sq=[](double x){return x*x;};
                        cost[h][t>0]-=.5*(sq((y-r.total)/r.st)+sq((z-r.contrast)/r.sc));
                        ph[h][t>0]-=2*z*r.contrast/sq(r.sc);
                    }
                }
                for(int b=0;b<8;b++) {
                    int h=b/4;
                    a[x+b*count]+=cost[h][0]+cost[h][1]+((b&2)?ph[h][0]:0)+((b&1)?ph[h][1]:0);
                }
            }
        }
    }
};
