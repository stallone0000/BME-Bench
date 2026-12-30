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
    // Whole-plan re-ranking including block tail costs. Search common translations
    // preserving existing reuse whenever neighboring letters permit it.
    double score=1e100;
    vector<int> winner;
    void rerank(){
        vector<int> y(x.size());
        for(int move=-50;move<=50;move++){
            int skew=0;
            vector<int> l,r;
            for(int i=0;i<int(x.size());i++){
                int j=y[i]=clamp(x[i]+move,1,int(menu[i].size())-1);
                Choice c=menu[i][j];
                l.push_back(c.l);r.push_back(c.r);skew+=c.skew;
            }
            int idle=0;
            auto work=[&](vector<int>& v){
                sort(v.begin(),v.end());
                v.erase(unique(v.begin(),v.end()),v.end());
                for(auto& id:v)id=(pool[id].cost-600)/5;
                sort(v.rbegin(),v.rend());
                for(int i=0;i<int(v.size());i++)idle+=v[i/4*4]-v[i];
                return accumulate(v.begin(),v.end(),0.);
            };
            double a=work(l),b=work(r);
            double loss=5*(a+b)+600*(l.size()+r.size())+skew+60*idle+abs(a-b);
            if(loss<score){score=loss;winner=y;}
        }
    }
    vector<int> solve(){
        mt19937 rng(1729);
        vector<vector<pair<int,int>>> star(pool.size());
        vector<int> active;
        for(int i=0;i<int(x.size());i++) for(int k=1;k<int(menu[i].size());k++){
            auto c=menu[i][k];
            star[c.l].push_back({i,k});star[c.r].push_back({i,k});
        }
        for(int u=2;u<int(pool.size());u++) if(star[u].size()>=2) active.push_back(u);
        // Explore common left/right coordinates and fractional cut grids.
        vector<pair<int,vector<int>>> seeds;
        vector<int> init(x.size());
        for(int mode=0;mode<3;mode++){
            int low=INT_MAX;
            vector<int> seed;
            for(int k=1;k<(mode==2?100:512);k++){
                int test=0;
                for(int i=0;i<int(x.size());i++){
                    int n=menu[i].size();
                    int j=clamp(mode==0?k:mode==1?n-k:(n*k+50)/100,1,n-1);
                    init[i]=j;
                    auto c=menu[i][j];
                    test+=cost(c);
                    pool[c.l].uses++;pool[c.r].uses++;
                }
                for(int i=0;i<int(x.size());i++){
                    auto c=menu[i][init[i]];
                    pool[c.l].uses--;pool[c.r].uses--;
                }
                if(test<low){low=test;seed=init;}
            }
            seeds.emplace_back(low,seed);
        }
        // Frequency-discounted endpoint costs with several temperature settings.
        for(double power:{1.,.8,1.25}){
            vector<double> weights(pool.size());
            for(int i=2;i<int(pool.size());++i)
                weights[i]=pool[i].cost/pow(double(pool[i].demand),power);
            for(int i=0;i<int(x.size());i++){
                double low=1e30;
                for(int k=1;k<int(menu[i].size());k++){
                    Choice c=menu[i][k];
                    double v=weights[c.l]+weights[c.r]+c.skew;
                    if(v<low){low=v;init[i]=k;}
                }
            }
            seeds.emplace_back(0,init);
        }
        for(int rep=0;rep<3;rep++){
            for(int i=0;i<int(x.size());i++) init[i]=1+rng()%(menu[i].size()-1);
            seeds.emplace_back(0,init);
        }
        for(auto& seed:seeds){
            start(seed.second);
            descend(rng);
            // Greedy group moves: all assignments sharing one prospective job.
            vector<pair<int,int>> undo;
            for(int round=0;round<5;round++){
                int last=value;
                shuffle(active.begin(),active.end(),rng);
                for(int u:active){
                    int before=value;
                    undo.clear();
                    for(auto [i,j]:star[u]){
                        if(x[i]==j)continue;
                        undo.emplace_back(i,x[i]);
                        remove(i);add(i,j);
                    }
                    if(value>=before) for(auto [i,j]:undo){remove(i);add(i,j);}
                }
                descend(rng);
                if(value==last) break;
            }
            rerank();
        }
        start(best);
        // Pair moves introducing a common endpoint, even when the star is costly.
        for(int sweep=0;sweep<3;sweep++){
            int last=value;
            for(int u:active) for(auto [i,k]:star[u]) for(auto [j,l]:star[u]) if(i<j){
                int before=value, a=x[i], b=x[j];
                remove(i); remove(j); add(i,k); add(j,l);
                if(value>=before){remove(i);remove(j);add(i,a);add(j,b);}
            }
            descend(rng);
            if(value==last)break;
        }
        rerank();return winner;
    }
};
}
std::vector<int> partition(const std::vector<std::string>& panel){
    return packing::Model(panel).solve();
}
