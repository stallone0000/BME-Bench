class StreamPlanner {
    struct Node {
        int edge[5]{}, parent=0, depth=0, support=0, exemplar=-1;
        int saved=0, users=0;
        bool right=false;
    };
    struct Cut { int l,r; };
    std::set<FragmentKey> observed;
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

        // Evaluate distinct downstream jobs at each shared branch, not pair multiplicity.
        vector<int> demand(tree.size());
        vector<double> score(tree.size());
        for(int u=int(tree.size())-1;u>=2;--u){
            auto& t=tree[u];
            demand[u]+=int(t.users>0);
            demand[t.parent]+=demand[u];
            int branches=0;
            for(int v:t.edge) if(v && demand[v]) ++branches;
            if(branches<2 || demand[u]<3 || t.depth*5<len[t.exemplar]) continue;
            score[u]=double(t.depth)*(demand[u]-1)*sqrt(double(t.support));
        }
        // Select nonoverlapping checkpoint subtrees with hysteresis across dormancy.
        vector<int> priority;
        for(int u=2;u<int(tree.size());++u) if(score[u]>0) priority.push_back(u);
        sort(priority.begin(),priority.end(),[&](int a,int b){
            return score[a]!=score[b]?score[a]>score[b]:a<b;
        });
        vector<bool> occupied(tree.size()),chosen(tree.size()),fixed(H);
        vector<FragmentKey> keep;
        map<FragmentKey,double> value;
        for(int u:priority){
            if(int(keep.size())==cap) break;
            const auto& t=tree[u];
            // Confirm structural reuse before incurring an extra pair of writes.
            if(observed.insert(key(u)).second)continue;
            if(occupied[u])continue;
            bool overlap=false;
            for(int v=t.parent;v>1;v=tree[v].parent) if(chosen[v])overlap=true;
            if(overlap)continue;
            if(t.depth!=t.saved && !t.users){
                // Buy a restart boundary by moving one current join. Its other
                // side may itself be cheap to produce from a resident ancestor.
                int pick=-1,pos=0;
                double best=1e30;
                for(int i=0;i<H;++i){
                    if(fixed[i])continue;
                    int c=t.right?len[i]-t.depth:t.depth;
                    if(c<1||c>=len[i])continue;
                    auto e=options[i][c];
                    if((t.right?e.r:e.l)!=u)continue;
                    int old=cut[i]; update(i,old,-1);
                    auto a=options[i][old];
                    double loss=price(e.r)+price(e.l)-price(a.r)-price(a.l)
                        +mult[i]*(abs(2*c-len[i])-abs(2*old-len[i]));
                    update(i,old,1);
                    if(loss<best){best=loss;pick=i;pos=c;}
                }
                if(pick<0)continue;
                update(pick,cut[pick],-1);update(pick,pos,1);
                fixed[pick]=true;
            } else if(t.depth!=t.saved){
                for(int i=0;i<H;++i){
                    auto e=options[i][cut[i]];
                    if(e.r==u||e.l==u){fixed[i]=true;break;}
                }
            }
            chosen[u]=true;
            for(int v=u;v>1;v=tree[v].parent)occupied[v]=true;
            keep.push_back(key(u));
            value[keep.back()]=score[u];
        }
        vector<pair<double,FragmentKey>> old;
        for(const auto& [k,v]:resident) if(!value.count(k))old.emplace_back(v*0.6,k);
        sort(old.rbegin(),old.rend());
        for(const auto& [v,k]:old) if(int(keep.size())<cap){
            keep.push_back(k);value[k]=v;
        }
        resident.swap(value);
        EpochPlan result;
        for(int i:order)result.cuts.push_back(cut[i]);
        result.retain=move(keep);
        result.resume=true;
        return result;
    }
};
