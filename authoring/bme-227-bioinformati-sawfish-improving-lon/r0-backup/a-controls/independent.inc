Calls Graph::Resolve(const vector<double>& freq,const vector<Fragment>& reads) {
  int n=freq.size();
  auto c=blank(n);
  vector<array<array<double,3>,4>> likelihood(n);
  for(auto& l:likelihood) for(auto& row:l) row.fill(1);
  for(auto& f:reads) for(size_t j=0;j<f.sites.size();j++) {
    auto& l=likelihood[f.sites[j]][f.sample];
    auto w=f.evidence[j];
    l[0]*=w[0]; l[1]*=.5; l[2]*=w[1];
  }
  // Integrate the four possible sibling sharing configurations across the block.
  array<vector<Table>,4> post;
  array<double,4> mass{};
  for(int t=0;t<4;t++) {
    post[t].resize(n);
    for(int i=0;i<n;i++) {
      auto& row=post[t][i];
      for(int x=0;x<16;x++) {
        row[x]=prior(freq[i],x);
        for(int s=0;s<4;s++) row[x]*=likelihood[i][s][gt(t,s,x)];
      }
      double sum=accumulate(row.begin(),row.end(),0.);
      for(double& p:row) p/=sum;
      mass[t]+=log(sum);
    }
  }
  int t=max_element(mass.begin(),mass.end())-mass.begin();
  double mx=mass[t];
  for(auto& p:mass) p=exp(p-mx);
  double norm=accumulate(mass.begin(),mass.end(),0.);
  for(int u=0;u<4;u++) for(int i=0;i<n;i++)
    for(int x=0;x<16;x++) for(int s=0;s<4;s++)
      c.genotype[s*n+i][gt(u,s,x)]+=mass[u]/norm*post[u][i][x];

  // Minimum expected Mendelian dosage disagreement at each site.
  vector<Table> keep(n);
  for(int i=0;i<n;i++) {
    double best=-1;
    int arg=0;
    for(int x=0;x<16;x++) {
      double score=0;
      for(int s=0;s<4;s++) score+=c.genotype[s*n+i][gt(t,s,x)];
      if(score>best) best=score,arg=x;
    }
    report(c,t,i,arg);
    for(int x=0;x<16;x++) {
      keep[i][x]=1;
      for(int s=0;s<4;s++) if(gt(t,s,x)!=gt(t,s,arg)) keep[i][x]=0;
    }
  }
