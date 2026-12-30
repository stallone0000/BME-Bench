// Minimize an empirical combination of unordered genotype errors and
// chromosome Hamming distance, respecting a single transmission per child.
Calls Graph::Resolve(const vector<double>& freq,const vector<Fragment>& reads) {
  int n=freq.size();
  auto c=blank(n);
  auto L=factors(n,reads);
  Chain chains[4];
  Table mass{};
  for(int t=0;t<4;t++) {
    chains[t].fit(t,freq,L);
    mass[t]=chains[t].logmass;
  }
  double peak=*max_element(mass.begin(),mass.begin()+4);
  for(int t=0;t<4;t++) mass[t]=exp(mass[t]-peak);
  mt19937 rng(92813);
  discrete_distribution<int> choose(mass.begin(),mass.begin()+4);
  vector<Draw> draws;
  for(int d=0;d<1024;d++) {
    int t=choose(rng);
    draws.push_back({t,chains[t].draw(rng)});
  }
  probabilities(c,draws,true);
  double best=1e100;
  for(int t=0;t<4;t++) {
    if(mass[t]<.001) continue;
    vector<int> path=chains[t].draw(rng);
    for(int it=0;it<5;it++) {
      vector<array<Pair,4>> votes(n);
      for(int d=0;d<256;d++) for(int s=0;s<4;s++) {
        int a=hap(t,s,0),b=hap(t,s,1);
        int u=hap(draws[d].t,s,0),v=hap(draws[d].t,s,1);
        int corr=0;
        for(int i=0;i<n;i++) {
          int x=path[i],y=draws[d].path[i];
          corr+=(bit(x,a)-bit(x,b))*(bit(y,u)-bit(y,v));
        }
        if(corr<0) swap(u,v);
        for(int i=0;i<n;i++) {
          int y=draws[d].path[i];
          double l=bit(y,u),r=bit(y,v);
          if(!corr) l=r=.5*(l+r);
          votes[i][s][0]+=l/256;
          votes[i][s][1]+=r/256;
        }
      }
      double risk=0;
      bool changed=false;
      for(int i=0;i<n;i++) {
        double mn=1e30;
        int arg=0;
        for(int x=0;x<16;x++) {
          double cost=0;
          for(int s=0;s<4;s++) {
            cost+=1-c.genotype[s*n+i][gt(t,s,x)];
            for(int j=0;j<2;j++) cost+=.48*abs(bit(x,hap(t,s,j))-votes[i][s][j]);
          }
          if(cost<mn) mn=cost,arg=x;
        }
        risk+=mn;
        changed|=path[i]!=arg;
        path[i]=arg;
      }
      if(risk<best) {
        best=risk;
        for(int i=0;i<n;i++) report(c,t,i,path[i]);
      }
      if(!changed) break;
    }
  }
  return c;
}
}
