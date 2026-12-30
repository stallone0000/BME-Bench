  // With genotypes fixed, perform read-backed pedigree phasing jointly
  // for the entire block, allowing for interrupted molecules and site skips.
  Chain chain;
  chain.fit(t,freq,factors(n,reads),&keep);
  mt19937 rng(127);
  vector<Draw> draws;
  for(int k=0;k<1024;k++) draws.push_back({t,chain.draw(rng)});
  probabilities(c,draws,false);
  // Temper conditional phase confidence for uncertain frozen genotypes.
  for(double& p:c.cis) p=.5+.68*(p-.5);
  // Choose a medoid by whole-block switch-invariant distance.
  double best=1e30;
  for(int k=0;k<64;k++) {
    int loss=0;
    for(int j=0;j<128;j++) for(int s=0;s<4;s++) {
      int a=hap(t,s,0),b=hap(t,s,1);
      int swapped=0,straight=0;
      for(int i=0;i<n;i++) {
        int x=draws[k].path[i],y=draws[j].path[i];
        straight+=bit(x,a)!=bit(y,a);
        swapped+=bit(x,a)!=bit(y,b);
      }
      loss+=min(straight,swapped);
    }
    if(loss<best) {
      best=loss;
      for(int i=0;i<n;i++) report(c,t,i,draws[k].path[i]);
    }
  }
