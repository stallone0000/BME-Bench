using Doses=array<double,6>;
struct Term { int pid; vector<Doses> copies; };
struct GeneratedCall {
    Genome g;
    vector<pair<int,int>> joins;
    vector<int> path_class,path_dim,path_true_state,chr_true_phase;
    vector<vector<Term>> terms;
    vector<Doses> truth;
};

// A retained derivative arm is a prefix of the doubled, reflected parent.
// Count the bases belonging to one assay interval in a requested prefix.
// All lengths include multiplicity and can exceed signed 32-bit coordinates.
struct History {
    array<long long,4> len{};
    array<int,3> count{};
    long long covered(int t,long long x,long long a,long long b) const {
        if(!t) return max(0LL,min(x,b)-a);
        long long L=len[t-1];
        if(x<=L) return covered(t-1,x,a,b);
        return 2*covered(t-1,L,a,b)-covered(t-1,2*L-x,a,b);
    }
};
struct Span {int iv,start,dir; long long offset;};
static bool bounded(const GeneratedCall& call,const map<int,int>& chr_index) {
    auto d=call.path_dim;
    int P=d.size();
    d.resize(P+call.g.chromosomes.size(),4);
    d.push_back(2);
    int n=d.size();
    vector<set<int>> adj(n);
    for(int w=0;w<(int)call.terms.size();w++){
        vector<int> vars={P+chr_index.at(call.g.windows[w].chr),n-1};
        for(auto& z:call.terms[w]) vars.push_back(z.pid);
        for(int x:vars) for(int y:vars) if(x!=y) adj[x].insert(y);
    }
    int budget=450000;
    vector<bool> live(n,true);
    for(int k=0;k<n;k++){
        int x=-1;
        double best=1e300;
        for(int j=0;j<n;j++) if(live[j]){
            double val=d[j];
            for(int v:adj[j]) val*=d[v];
            if(val<best) best=val,x=j;
        }
        if(best>budget) return false;
        budget-=int(best);
        live[x]=false;
        for(int y:adj[x]){
            adj[y].erase(x);
            for(int z:adj[x]) if(z!=y) adj[y].insert(z);
        }
    }
    return true;
}
