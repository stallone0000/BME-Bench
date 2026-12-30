namespace packing {
using namespace std;
struct Choice { int l,r,skew; };
struct Node{
    int child[5]{}, uses=0, demand=0, cost=0;
};
struct Model{
    vector<Node> pool;
    vector<vector<Choice>> menu;
    vector<int> x,best;
    int value=0, bestValue=INT_MAX;
    int arc(int id, char c, int depth){
        int j=c=='N'?4:((c>>1)&3);
        int to=pool[id].child[j];
        if(!to){
            to=pool[id].child[j]=pool.size();
            pool.emplace_back();
            pool.back().cost=600+5*depth;
        }
        pool[to].demand++;
        return to;
    }
    Model(const vector<string>& h):pool(2),menu(h.size()),x(h.size()){
        for(int i=0;i<int(h.size());++i){
            auto& s=h[i];
            int u=0,v=1,n=s.size();
            menu[i].resize(n);
            for(int j=1;j<n;j++){
                u=arc(u,s[j-1],j);
                v=arc(v,s[n-j],j);
                menu[i][j].l=u;
                menu[i][n-j].r=v;
                menu[i][j].skew=abs(n-2*j);
            }
        }
    }
    int price(int id)const{return pool[id].uses?0:pool[id].cost;}
    int cost(Choice a)const{return price(a.l)+price(a.r)+a.skew;}
    void remove(int i){
        auto a=menu[i][x[i]];
        --pool[a.l].uses; --pool[a.r].uses;
        value-=cost(a);
    }
    void add(int i,int k){
        auto a=menu[i][k]; x[i]=k;
        value+=cost(a);
        ++pool[a.l].uses; ++pool[a.r].uses;
    }
    void start(const vector<int>& cuts){
        for(auto& node:pool) node.uses=0;
        value=0;
        for(int i=0;i<int(x.size());i++) add(i,cuts[i]);
    }
    void save(){
        if(value<bestValue){bestValue=value;best=x;}
    }
    void descend(mt19937& rng){
        vector<int> ids(x.size());
        iota(ids.begin(),ids.end(),0);
        int prev;
        do{
            prev=value;
            shuffle(ids.begin(),ids.end(),rng);
            for(int i:ids){
                remove(i);
                int k=x[i],low=cost(menu[i][k]);
                for(int j=1;j<int(menu[i].size());j++){
                    int v=cost(menu[i][j]);
                    if(v<low){low=v;k=j;}
                }
                add(i,k);
            }
        }while(value<prev);
        save();
    }
    // Each feasible seam is an edge between directional jobs. Build components
    // before allocating anything so mutually dependent savings can be realized.
    vector<int> solve(){
        vector<int> root(pool.size(),-1);
        auto findroot=[&](int u){
            int v=u;
            while(root[v]>=0) v=root[v];
            while(u!=v){
                int t=root[u];root[u]=v;u=t;
            }
            return v;
        };
        for(auto& row:menu) for(int j=1;j<int(row.size());j++){
            int a=findroot(row[j].l),b=findroot(row[j].r);
            if(a==b) continue;
            if(root[a]>root[b]) swap(a,b);
            root[a]+=root[b]; root[b]=a;
        }
        struct Block{
            vector<pair<int,int>> members;
            int fixed=0,var=0;
        };
        vector<Block> blocks(pool.size());
        for(int u=2;u<int(pool.size());u++)
            blocks[findroot(u)].fixed+=pool[u].cost;
        for(int i=0;i<int(x.size());i++) for(int j=1;j<int(menu[i].size());j++){
            auto edge=menu[i][j];
            auto& b=blocks[findroot(edge.l)];
            b.members.emplace_back(i,j);
            b.var+=edge.skew;
        }
        vector<int> ids;
        for(int u=2;u<int(pool.size());u++) if(!blocks[u].members.empty()) ids.push_back(u);
        mt19937 rng(1729);
        for(double w:{1.,0.4,2.}){
            auto rate=[&](int i){
                auto& b=blocks[i];
                return (b.fixed+w*b.var)/b.members.size();
            };
            sort(ids.begin(),ids.end(),[&](int a,int b){
                return make_pair(rate(a),a)<make_pair(rate(b),b);
            });
            vector<int> init(x.size());
            for(int u:ids) for(auto [i,j]:blocks[u].members)
                if(!init[i]) init[i]=j;
            start(init);
            descend(rng);
            // Reprice bundles under the current set of live boundaries.
            for(int sweep=0;sweep<3;sweep++){
                int old=value;
                vector<pair<int,int>> undo;
                for(int u:ids){
                    auto& b=blocks[u];
                    if(b.members.size()<2) continue;
                    undo.clear();
                    int before=value;
                    for(auto [i,j]:b.members){
                        undo.emplace_back(i,x[i]);
                        remove(i);add(i,j);
                    }
                    if(value>=before) for(auto it=undo.rbegin();it!=undo.rend();++it){
                        remove(it->first); add(it->first,it->second);
                    }
                }
                descend(rng);
                if(value==old) break;
            }
        }
        return best;
    }
};
}
std::vector<int> partition(const std::vector<std::string>& panel){
    if(panel.size()<=16){std::vector<int> c; for(auto& s:panel)c.push_back(s.size()/2); return c;}
    return packing::Model(panel).solve();
}
