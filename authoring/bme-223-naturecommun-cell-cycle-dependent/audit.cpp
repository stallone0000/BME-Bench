#include "genome.cpp"
int main(){
    Genome g;
    g.chromosomes={{1,31,13,15,.32}};
    g.intervals={{1,0,1,19},{1,0,20,26},{1,0,27,31},{1,1,1,6},{1,1,7,31}};
    g.sites={{4,10,1},{0,17,1}};
    g.q2=65;g.q3=65;g.phase_switch=.35;g.swap_prior=.62;
    g.get_derivative_genome({{2,3}});
    g.windows={{1,5,22,.5,-.21,.7,1.1},{1,16,31,-.22,.41,.92,.81}};
    g.late={{{{1,5,22,-.17,.14,.41,.6},{1,5,22,.32,.56,.3,.47}}},
            {{{1,16,31,.22,-.13,.27,.31},{1,16,31,.16,-.24,.41,.3}}}};
    g.pools.resize(2);
    g.pools[0].probe={Probe{0,19},Probe{1,21},Probe{2,30}};
    g.pools[1].probe={Probe{0,16},Probe{4,8},Probe{3,2}};
    vector<int> pick;
    for(auto& p:g.paths) pick.push_back(p.n_centromere?7:p.is_circle?6:2);
    for(auto& pool:g.pools) for(auto q:pool.probe){
        int v=g.bp[2*q.interval].path_ID;
        auto a=profile(g,g.paths[v])[pick[v]].copies.at({q.interval,q.pos});
        pool.early+=a[0];
        pool.slot[1]+=2*a[0]-a[1];
        pool.slot[0]+=a[2];
    }
    auto out=infer(g);
    auto sums=out;
    for(auto& row:sums) fill(row.begin(),row.end(),0.);
    vector<vector<State>> waves;
    for(auto& p:g.paths) waves.push_back(profile(g,p));
    vector<int> indices(waves.size());
    long double norm=0;
    long long count=0;
    function<void(int,double)> brute=[&](int i,double prior){
        if(i<waves.size()){
            int k=0;
            for(auto& s:waves[i]){
                indices[i]=k++;
                brute(i+1,prior*exp(s.logp));
            }
            return;
        }
        Signal d[2]={};
        for(int j=0;j<i;j++) for(int w=0;w<2;w++) for(int k=0;k<6;k++)
            d[w][k]+=waves[j][indices[j]].waves[w][k];
        for(int H:{0,1}) for(int e:{0,1}) for(int l:{0,1}){
            bool ok=true;
            for(auto pool:g.pools) {
                int a=0,b=0,d=0;
                for(auto q:pool.probe) {
                    int v=g.bp[2*q.interval].path_ID;
                    auto n=waves[v][indices[v]].copies.at({q.interval,q.pos});
                    a+=n[0]; b+=n[1]; d+=n[2];
                }
                if(a!=pool.early || 2*a-b!=pool.slot[H] || d!=pool.slot[1-H]) ok=false;
            }
            if(!ok) continue;
            auto residual=[](Window w,double a,double b){
                double u=(a-w.total)/w.st,v=(b-w.contrast)/w.sc;
                return u*u+v*v;
            };
            double cost=0;
            for(int w=0;w<2;w++){
                auto& x=d[w];
                cost+=residual(g.windows[w],x[0]+x[1],(e?-1:1)*(x[0]-x[1]));
                for(int t:{0,1}){
                    double a=1+(t?x[4]:2*x[0]-x[2]),b=1+(t?x[5]:2*x[1]-x[3]);
                    cost+=residual(g.late[w][H^t],log((a+b+1)/3.),(l?-1:1)*(a-b)/(1+a+b));
                }
            }
            double mass=prior*(H?.62:.38)*(e?.32:.68)*(l==e?.65:.35)*exp(-.5*cost);
            norm+=mass;
            for(int j=0;j<i;j++) sums[j][indices[j]]+=mass;
            sums.back()[2*e+l]+=mass;
            count++;
        }
    };
    brute(0,1.);
    assert(norm>0);
    double diff=0;
    for(int i=0;i<out.size();i++) for(int k=0;k<out[i].size();k++)
        diff=max(diff,abs(out[i][k]-double(sums[i][k]/norm)));
    cout<<count<<" feasible joint assignments, max marginal error "<<diff<<endl;
    assert(diff<1e-9);
}
