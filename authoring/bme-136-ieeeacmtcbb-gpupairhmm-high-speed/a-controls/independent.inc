std::vector<int> partition(const std::vector<std::string>& h){
    using namespace std;
    struct Option { int a,b,cut,skew; };
    unordered_map<string,int> index;
    vector<int> demand,cost;
    auto intern=[&](string x){
        auto [it,fresh]=index.emplace(x,index.size());
        if(fresh){demand.push_back(0);cost.push_back(128+int(x.size())-1);}
        ++demand[it->second];
        return it->second;
    };
    vector<vector<Option>> menu;
    for(auto& s:h){
        int n=s.size();
        menu.emplace_back();
        for(int k=1;k<n;k++)menu.back().push_back(
            {intern("L"+s.substr(0,k)),intern("R"+s.substr(k)),k,abs(n-2*k)});
    }
    vector<int> best;
    double optimum=1e30;
    for(double penalty:{0.05,0.25,1.0}){
        vector<int> live(index.size()),cuts;
        for(auto& row:menu){
            auto score=[&](Option v){
                return double(cost[v.a])/demand[v.a]+double(cost[v.b])/demand[v.b]+penalty*v.skew;
            };
            Option v=*min_element(row.begin(),row.end(),[&](Option x,Option y){return score(x)<score(y);});
            ++live[v.a];++live[v.b];cuts.push_back(v.cut);
        }
        bool improved;
        do {
            improved=false;
            for(int i=0;i<int(h.size());i++){
                auto v=menu[i][cuts[i]-1];
                --live[v.a];--live[v.b];
                auto price=[&](Option x){
                    return (live[x.a]?0:cost[x.a])+(live[x.b]?0:cost[x.b])+0.2*x.skew;
                };
                for(auto x:menu[i])if(price(x)<price(v))v=x;
                improved|=v.cut!=cuts[i];cuts[i]=v.cut;
                ++live[v.a];++live[v.b];
            }
        }while(improved);
        double value=0;
        for(int i=0;i<int(live.size());i++)if(live[i])value+=cost[i];
        for(int i=0;i<int(h.size());i++)value+=0.2*menu[i][cuts[i]-1].skew;
        if(value<optimum){optimum=value;best=cuts;}
    }
    return best;
}
