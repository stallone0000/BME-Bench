class StreamPlanner {
    struct Node {
        int edge[5]{}, parent=0, depth=0, support=0, exemplar=-1;
        int saved=0, users=0;
        bool right=false;
    };
    struct Cut { int l,r; };
    int cap;
    std::map<FragmentKey,double> resident;
public:
    explicit StreamPlanner(int k):cap(k){}
    EpochPlan plan_epoch(const std::vector<std::string>& panel){
        using namespace std;
        vector<Node> tree(2);
        vector<vector<Cut>> options;
        map<string,int> unique;
        vector<int> rows,mult,order;
        vector<int> len;
        auto letter=[](char c){return c=='N'?4:((c>>1)&3);};
        auto walk=[&](int p,char c,int i,bool r){
            int a=letter(c),u=tree[p].edge[a];
            if(!u){
                tree[p].edge[a]=u=int(tree.size());
                tree.emplace_back();
                tree[u].parent=p;
                tree[u].depth=tree[p].depth+1;
                tree[u].right=r;
                tree[u].exemplar=i;
            }
            tree[u].support++;
            return u;
        };
        for(int j=0;j<int(panel.size());++j){
            const auto& s=panel[j];
            int i=int(rows.size()),n=int(s.size());
            auto [it,added]=unique.emplace(s,i);
            order.push_back(it->second);
            if(!added){++mult[it->second]; continue;}
            rows.push_back(j); len.push_back(n); mult.push_back(1);
            options.emplace_back(n);
            int l=0,r=1;
            for(int c=1;c<n;++c){
                l=walk(l,s[c-1],i,false);
                r=walk(r,s[n-c],i,true);
                options[i][c].l=l;
                options[i][n-c].r=r;
            }
        }
        int H=int(rows.size());
        auto key=[&](int u){
            const auto& t=tree[u];
            const auto& s=panel[rows[t.exemplar]];
            return FragmentKey{t.right,t.right?s.substr(s.size()-t.depth):s.substr(0,t.depth)};
        };
        for(const auto& [k,v]:resident){
            int p=k.right;
            for(int j=0;j<int(k.seq.size());++j){
                p=tree[p].edge[letter(k.seq[k.right?k.seq.size()-1-j:j])];
                if(!p) break;
            }
            if(p) tree[p].saved=tree[p].depth;
        }
        for(int u=2;u<int(tree.size());++u){
            auto& t=tree[u];
            t.saved=max(t.saved,tree[t.parent].saved);
        }
        // Estimate the amortized cost of a seam, then charge actual marginal work.
        auto work=[&](int u){return tree[u].depth-tree[u].saved;};
        auto cost=[&](int u){return work(u)?double(work(u)+85):0.;};
        auto price=[&](int u){return tree[u].users?0.:cost(u);};
        vector<int> cut(H);
        auto update=[&](int i,int c,int sign){
            auto [l,r]=options[i][c];
            tree[l].users+=sign; tree[r].users+=sign;
            cut[i]=c;
        };
        // A conserved interval can move as a unit. Form a component for each
        // bipartite collection of shared seams, then compare entire components.
        vector<int> root(tree.size(),-1);
        auto find=[&](int u){
            while(root[u]>=0)u=root[u];
            return u;
        };
        auto joint=[&](int i,int c){
            auto [l,r]=options[i][c];
            return abs(2*c-len[i])*3<len[i] && tree[l].support>=2 && tree[r].support>=2;
        };
        for(int i=0;i<H;++i)for(int c=1;c<len[i];++c)if(joint(i,c)){
            auto [l,r]=options[i][c];
            l=find(l);r=find(r);
            if(l==r)continue;
            if(root[l]>root[r])swap(l,r);
            root[l]+=root[r];root[r]=l;
        }
        map<int,vector<pair<int,int>>> groups;
        for(int i=0;i<H;++i)for(int c=1;c<len[i];++c)if(joint(i,c)){
            groups[find(options[i][c].l)].emplace_back(i,c);
        }
        vector<pair<double,int>> ranked;
        for(const auto& [u,g]:groups){
            double sum=0;
            for(auto [i,c]:g){
                auto [l,r]=options[i][c];
                sum+=price(l)+price(r)+0.4*mult[i]*abs(2*c-len[i]);
                update(i,c,1);
            }
            for(auto [i,c]:g)update(i,c,-1);
            ranked.emplace_back(sum/g.size(),u);
        }
        sort(ranked.begin(),ranked.end());
        fill(cut.begin(),cut.end(),0);
        for(auto [s,u]:ranked)for(auto [i,c]:groups[u]) if(!cut[i]) update(i,c,1);
        for(int pass=0;pass<4;++pass){
            vector<int> next(H);
            for(int i=0;i<H;++i){
                if(!pass && cut[i])continue;
                if(pass) update(i,cut[i],-1);
                double best=1e30;
                for(int c=1;c<len[i];++c){
                    auto [l,r]=options[i][c];
                    double s=pass ? price(l)+price(r) :
                        cost(l)/tree[l].support + cost(r)/tree[r].support;
                    s+=(pass?0.32:0.14)*mult[i]*abs(2*c-len[i]);
                    if(s<best){best=s; next[i]=c;}
                }
                update(i,next[i],1);
            }

        }

        // Independently maximize saved cells over current jobs using the finished cuts.
        vector<pair<double,FragmentKey>> candidates;
        for(int u=2;u<int(tree.size());++u){
            auto& t=tree[u];
            if(!t.users)continue;
            auto k=key(u);
            double val=t.depth*sqrt(double(t.users))+0.5*resident[k];
            candidates.emplace_back(val,k);
        }
        sort(candidates.rbegin(),candidates.rend());
        EpochPlan result;
        for(int i:order)result.cuts.push_back(cut[i]);
        resident.clear();
        for(auto& [v,k]:candidates){
            if(int(resident.size())==cap)break;
            result.retain.push_back(k);
            resident[k]=v;
        }
        result.resume=true;
        return result;
    }
};
