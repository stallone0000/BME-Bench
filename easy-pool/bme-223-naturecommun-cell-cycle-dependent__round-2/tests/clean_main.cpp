#include "path.hpp"
int main(){
  ios::sync_with_stdio(false);
  cin.tie(nullptr);
  int count;
  cin>>count;
  cout<<setprecision(15);
  while(count--){
    Genome g;
    int c,n,m,k,w;
    cin>>c>>n>>m>>k>>w;
    g.chromosomes.resize(c);
    g.intervals.resize(n);
    vector<pair<int,int>> joins(m);
    g.sites.resize(k);
    g.windows.resize(w);
    for(auto& x:g.chromosomes) cin>>x.id>>x.length>>x.first>>x.last>>x.flip;
    for(auto& x:g.intervals) cin>>x.chr>>x.hap>>x.lo>>x.hi;
    for(auto& [u,v]:joins) cin>>u>>v;
    for(auto& x:g.sites) cin>>x.interval>>x.after>>x.weight;
    for(auto& x:g.windows) cin>>x.chr>>x.lo>>x.hi>>x.total>>x.contrast>>x.st>>x.sc;
    cin>>g.q2>>g.q3>>g.phase_switch>>g.swap_prior;
    g.late.resize(w);
    for(int i=0;i<w;i++) for(auto& x:g.late[i]) {
      x=g.windows[i];
      cin>>x.total>>x.contrast>>x.st>>x.sc;
    }
    int pools; cin>>pools;
    g.pools.resize(pools);
    for(auto& pool:g.pools){
      for(auto& probe:pool.probe) cin>>probe.interval>>probe.pos;
      cin>>pool.early>>pool.slot[0]>>pool.slot[1];
    }
    if(!cin) return 2;
    g.get_derivative_genome(joins);
    auto out=infer(g);
    for(const auto& row:out){
      for(double p:row) cout<<p<<' ';
      cout<<'\n';
    }
  }
}
