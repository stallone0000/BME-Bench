#include "path.hpp"
namespace {
using Vec = vector<double>;
using Signal = array<double,6>; // cycle-major, deviations from the original homolog
struct State {
    double logp;
    vector<Signal> waves;
    map<pair<int,int>,array<int,3>> copies;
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
            vector<long long> scars;
            bool stable=false;
            for(int t=0;t<3;t++) {
                auto cut=t==0 ? b : lengthOf(a)*(t==1?g.q2:g.q3)/100;
                if(!stable) {
                    auto L=lengthOf(a);
                    auto near=cut,dist=L/4+1;
                    for(auto j:scars) if(abs(j-cut)<dist || (abs(j-cut)==dist && j<near)) {
                        near=j;
                        dist=abs(j-cut);
                    }
                    if(dist<=L/4) stable=true,cut=near;
                    bool gain=bits&(4>>t);
                    vector<long long> next;
                    for(auto j:scars) {
                        if(gain || j<cut) next.push_back(j);
                        if(gain && j>cut) next.push_back(2*L-j);
                    }
                    if(gain && L>cut) next.push_back(L);
                    scars.swap(next);
                    a=split(a,cut,gain);
                }
                for(auto& pool:g.pools) for(auto [i,x]:pool.probe) {
                    auto iv=g.intervals[i];
                    if(g.bp[i*2].path_ID!=p.id) continue;
                    auto& at=s.copies[{i,x}];
                    for(auto r:a) if(r.chr==iv.chr && r.hap==iv.hap &&
                        min(r.a,r.b)<=x && x<=max(r.a,r.b)) at[t]++;
                }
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
                for(auto& pool:g.pools) for(auto q:pool.probe)
                    if(g.bp[2*q.interval].path_ID==p.id) s.copies[{q.interval,q.pos}]={i,j,k};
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
struct Inventory {
    array<int,3> pathID;
    vector<array<int,4>> allowed;
    Inventory(const Genome& g,const Pool& pool,const vector<vector<State>>& states) {
        for(int j=0;j<3;j++) pathID[j]=g.bp[2*pool.probe[j].interval].path_ID;
        vector<array<int,3>> mks[3];
        for(int j=0;j<3;j++) {
            auto q=pool.probe[j];
            for(auto& st:states[pathID[j]]) mks[j].push_back(st.copies.at({q.interval,q.pos}));
        }
        auto [x,y,z]=pathID;
        for(int a=0;a<(int)states[x].size();a++)
        for(int b=0;b<(int)states[y].size();b++) {
            auto m=mks[0][a];
            for(int t=0;t<3;t++) m[t]+=mks[1][b][t];
            for(int c=0;c<(int)states[z].size();c++) {
                auto r=mks[2][c];
                if(m[0]+r[0]!=pool.early) continue;
                for(int h=0;h<2;h++)
                    if(m[1]+r[1]==2*pool.early-pool.slot[h] && m[2]+r[2]==pool.slot[1-h])
                        allowed.push_back({a,b,c,h});
            }
        }
    }
};
// Profiles and exact count matches are shared by all conditional solves.
struct Assay {
    const Genome& g;
    vector<vector<State>> states;
    vector<Inventory> pools;
    explicit Assay(const Genome& genome):g(genome) {
        for(auto& p:g.paths) states.push_back(profile(g,p));
        for(auto& pool:g.pools) pools.emplace_back(g,pool,states);
    }
};

// Use a memory budget to select between dense elimination and exact
// conditioning. A split enumerates disjoint histories of one path.
constexpr size_t tableBudget=128ULL<<20;
struct Problem {
    int n;
    vector<vector<int>> original;
    vector<int> dims;
    vector<Factor> factors;
    int splitPath=-1;

    void splitLargest(const vector<int>& vars) {
        for(int v:vars) if(v<(int)original.size() && dims[v]>1 &&
            (splitPath<0 || dims[v]>dims[splitPath])) splitPath=v;
    }

    bool build(const Assay& data,int order,const vector<int>& fixed) {
        auto& g=data.g;
        int P=g.paths.size(), C=g.chromosomes.size();
        n=P+C;
        dims.resize(n);
        vector<vector<int>> index(P);
        for(int v=0;v<P;v++) {
            index[v].resize(data.states[v].size(),fixed[v]<0?0:-1);
            if(fixed[v]>=0) index[v][fixed[v]]=0;
        }
        // Intersect supports to a fixed point for this library order only.
        bool changed=true;
        while(changed) {
            changed=false;
            for(auto& pool:data.pools) {
                array<vector<int>,3> keep;
                for(int j=0;j<3;j++) keep[j].assign(index[pool.pathID[j]].size(),-1);
                auto [x,y,z]=pool.pathID;
                bool feasible=false;
                for(auto [a,b,c,h]:pool.allowed) {
                    if(h!=order || index[x][a]<0 || index[y][b]<0 || index[z][c]<0) continue;
                    keep[0][a]=keep[1][b]=keep[2][c]=0;
                    feasible=true;
                }
                if(!feasible) return false;
                for(int j=0;j<3;j++) {
                    auto& support=index[pool.pathID[j]];
                    if(support!=keep[j]) support.swap(keep[j]),changed=true;
                }
            }
        }
        original.resize(P);
        for(int v=0;v<P;v++) {
            Factor prior{{v},{}};
            for(int j=0;j<(int)index[v].size();j++) if(index[v][j]>=0) {
                index[v][j]=original[v].size();
                original[v].push_back(j);
                prior.logw.push_back(data.states[v][j].logp);
            }
            dims[v]=original[v].size();
            factors.push_back(move(prior));
        }
        int phase[23]={};
        for(int i=0;i<C;i++) {
            auto c=g.chromosomes[i];
            int v=phase[c.id]=P+i;
            double a=c.flip,b=g.phase_switch;
            dims[v]=4;
            factors.push_back({{v},{log((1-a)*(1-b)),log((1-a)*b),log(a*b),log(a*(1-b))}});
        }
        for(auto& pool:data.pools) {
            auto [x,y,z]=pool.pathID;
            Vec weights(dims[x]*dims[y]*dims[z],-INFINITY);
            for(auto [a,b,c,h]:pool.allowed) {
                if(h!=order || index[x][a]<0 || index[y][b]<0 || index[z][c]<0) continue;
                weights[index[x][a]+dims[x]*(index[y][b]+dims[y]*index[z][c])]=0;
            }
            factors.push_back({{x,y,z},move(weights)});
        }
        map<vector<int>,int> cache;
        size_t remaining=tableBudget/sizeof(double);
        for(int i=0;i<(int)g.windows.size();i++) {
            auto& w=g.windows[i];
            vector<int> scope;
            for(int v=0;v<P;v++) for(int j:original[v]) {
                if(data.states[v][j].waves[i]!=Signal{}) {
                    scope.push_back(v);
                    break;
                }
            }
            if(scope.empty()) continue;
            scope.push_back(phase[w.chr]);
            if(!cache.count(scope)) {
                size_t size=1;
                for(int v:scope) {
                    if(size>remaining/dims[v]) {
                        splitLargest(scope);
                        for(auto& [other,id]:cache) splitLargest(other);
                        return false;
                    }
                    size*=dims[v];
                }
                remaining-=size;
                cache[scope]=factors.size();
                factors.push_back({scope,Vec(size)});
            }
            auto& a=factors[cache[scope]].logw;
            int count=a.size()/4;
            for(int x=0;x<count;x++) {
                Signal d{};
                int idx=x;
                for(int j=0;j+1<(int)scope.size();j++) {
                    int v=scope[j];
                    auto& wave=data.states[v][original[v][idx%dims[v]]].waves[i];
                    for(int k=0;k<6;k++) d[k]+=wave[k];
                    idx/=dims[v];
                }
                // Relative to zero signal in every observed slot. This
                // keeps evidence comparable even when a window vanishes
                // after support pruning in only one branch.
                double cost=0, ph[2]={};
                for(int t=0;t<3;t++) {
                    double u=d[2*t],v=d[2*t+1];
                    if(t==1) u=2*d[0]-u,v=2*d[1]-v;
                    double y=t?log1p((u+v)/3.):u+v;
                    double z=t?(u-v)/(3+u+v):u-v;
                    auto& r=t?g.late[i][(t-1)^order]:w;
                    cost+=y*(r.total-.5*y)/(r.st*r.st)-.5*z*z/(r.sc*r.sc);
                    ph[t>0]+=z*r.contrast/(r.sc*r.sc);
                }
                for(int b=0;b<4;b++)
                    a[x+b*count]+=cost+((b&2)?-ph[0]:ph[0])+((b&1)?-ph[1]:ph[1]);
            }
        }
        return true;
    }
};
// Scatter indices from a clique to a factor in its own storage order.
vector<int> project(const vector<int>& scope,const vector<int>& stride,
                    const vector<int>& dim,int count) {
    vector<int> index(count);
    int step=1;
    for(int v:scope) {
        for(int base=0;base<count;base+=stride[v]*dim[v])
            for(int x=1;x<dim[v];x++) {
                int* ptr=index.data()+base+stride[v]*x;
                for(int j=0;j<stride[v];j++) ptr[j]+=x*step;
            }
        step*=dim[v];
    }
    return index;
}
struct Bucket {
    vector<int> vars;
    vector<pair<int,vector<int>>> children;
    Vec cond, mass;
};
struct Posterior {
    double logZ=-INFINITY;
    Probabilities rows;

    void include(Posterior branch) {
        if(!isfinite(branch.logZ)) return;
        if(!isfinite(logZ)) {
            *this=move(branch);
            return;
        }
        double peak=max(logZ,branch.logZ);
        double a=exp(logZ-peak), b=exp(branch.logZ-peak);
        for(size_t v=0;v<rows.size();v++)
            for(size_t j=0;j<rows[v].size();j++)
                rows[v][j]=(a*rows[v][j]+b*branch.rows[v][j])/(a+b);
        logZ=peak+log(a+b);
    }
};

Posterior calibrate(Problem& model,const Assay& data) {
    int n=model.n;
    auto& d=model.dims;
    vector<set<int>> adj(n);
    for(auto& f:model.factors) for(int i:f.scope) for(int j:f.scope)
        if(i!=j) adj[i].insert(j);
    vector<int> order,rank(n,-1);
    // Plan before allocating conditional tables or computing integer strides.
    // Each child also retains a projection into its parent's table.
    for(int t=0;t<n;t++) {
        double best=INFINITY;
        int x=-1;
        for(int i=0;i<n;i++) if(rank[i]<0) {
            double z=d[i];
            for(int j:adj[i]) z*=d[j];
            if(x<0 || z<best) best=z,x=i;
        }
        rank[x]=t;
        order.push_back(x);
        for(int j:adj[x]) {
            adj[j].erase(x);
            for(int k:adj[x]) if(k!=j) adj[j].insert(k);
        }
    }
    auto earlier=[&](int a,int b){return rank[a]<rank[b];};
    vector<int> children(n);
    for(int x:order) if(!adj[x].empty())
        children[*min_element(adj[x].begin(),adj[x].end(),earlier)]++;
    double remaining=4*tableBudget;
    for(int x:order) {
        double count=d[x];
        for(int j:adj[x]) count*=d[j];
        remaining-=count*(3*sizeof(double)+(1+children[x])*sizeof(int));
        if(remaining<0) {
            vector<int> clique(adj[x].begin(),adj[x].end());
            clique.push_back(x);
            model.splitLargest(clique);
            if(model.splitPath<0) model.splitLargest(order);
            return {};
        }
    }
    double logZ=0;
    vector<Bucket> buckets(n);
    vector<vector<int>> queue(n);
    auto enqueue=[&](int i){
        auto& v=model.factors[i].scope;
        int root=*min_element(v.begin(),v.end(),earlier);
        queue[root].push_back(i);
    };
    int original=model.factors.size();
    vector<int> sender;
    for(int i=0;i<original;i++) enqueue(i);
    for(int x:order) {
        Bucket& b=buckets[x];
        vector<int> stride(n);
        stride[x]=1;
        int count=d[x];
        for(int j:adj[x]) {
            b.vars.push_back(j);
            stride[j]=count;
            count*=d[j];
        }
        b.cond.resize(count);
        for(int i:queue[x]) {
            auto& f=model.factors[i];
            auto idx=project(f.scope,stride,d,count);
            for(int k=0;k<count;k++) b.cond[k]+=f.logw[idx[k]];
            if(i>=original) b.children.emplace_back(sender[i-original],move(idx));
            Vec().swap(f.logw);
        }
        Vec message;
        for(int k=0;k<count;k+=d[x]) {
            double* a=&b.cond[k];
            double peak=*max_element(a,a+d[x]),sum=0;
            if(!isfinite(peak)) {
                fill(a,a+d[x],0.);
                message.push_back(-INFINITY);
                continue;
            }
            for(int j=0;j<d[x];j++) sum+=(a[j]=exp(a[j]-peak));
            for(int j=0;j<d[x];j++) a[j]/=sum;
            message.push_back(peak+log(sum));
        }
        b.mass.resize(message.size(),b.vars.empty()?1.:0.);
        if(b.vars.empty()) {
            // Each disconnected component contributes its own normalizer.
            if(!isfinite(message[0])) return {};
            logZ+=message[0];
        } else {
            sender.push_back(x);
            model.factors.push_back({b.vars,move(message)});
            enqueue(model.factors.size()-1);
        }
    }
    reverse(order.begin(),order.end());
    Probabilities out(n);
    for(int x:order) {
        Bucket& b=buckets[x];
        Vec row(d[x]);
        for(int k=0;k<(int)b.cond.size();k++) {
            double joint=b.mass[k/d[x]]*b.cond[k];
            row[k%d[x]]+=joint;
            for(auto& [y,index]:b.children) buckets[y].mass[index[k]]+=joint;
        }
        double z=accumulate(row.begin(),row.end(),0.);
        for(double& p:row) p/=z;
        if(x<(int)model.original.size()) {
            out[x].resize(data.states[x].size());
            for(int j=0;j<d[x];j++) out[x][model.original[x][j]]=row[j];
        } else out[x]=move(row);
    }
    return {logZ,move(out)};
}

Posterior solveBranch(const Assay& data,int order,vector<int>& fixed) {
    int v;
    vector<int> support;
    {
        Problem model;
        Posterior result;
        if(model.build(data,order,fixed)) result=calibrate(model,data);
        v=model.splitPath;
        if(v<0) return result;
        support=move(model.original[v]);
    } // Release all dense factors before recursing.
    Posterior total;
    for(int state:support) {
        fixed[v]=state;
        total.include(solveBranch(data,order,fixed));
    }
    fixed[v]=-1;
    return total;
}
}
