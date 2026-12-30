// Two-stage posterior. First solve the complete sequencing model. Treat
// these marginals as independent inputs to the pooled-count update.
Probabilities infer(const Genome& g) {
    Problem m(g,false);
    auto rows=calibrate(m);
    auto logmass=rows.back();
    for(auto& x:logmass) x=log(max(x,1e-300));
    rows.pop_back();
    auto post=array<Probabilities,2>{rows,rows};
    for(auto pool:g.pools) {
        Inventory inv(g,pool,m.states);
        auto [x,y,z]=inv.pathID;
        auto mass=[&](int v,int s){return log(max(rows[v][s],1e-300));};
        for(int h:{0,1}) {
            double best=-INFINITY;
            for(auto [a,b,c,t]:inv.allowed) if(h==t)
                best=max(best,mass(x,a)+mass(y,b)+mass(z,c));
            if(!isfinite(best)){ logmass[h]=-INFINITY; continue; }
            double sum=0;
            for(int v:inv.pathID) fill(post[h][v].begin(),post[h][v].end(),0.);
            for(auto [a,b,c,t]:inv.allowed) if(h==t) {
                double w=exp(mass(x,a)+mass(y,b)+mass(z,c)-best);
                sum+=w;
                post[h][x][a]+=w;
                post[h][y][b]+=w;
                post[h][z][c]+=w;
            }
            logmass[h]+=best+log(sum);
            for(int v:inv.pathID) for(auto& w:post[h][v]) w/=sum;
        }
    }
    double p=1/(1+exp(logmass[0]-logmass[1]));
    for(int v=0;v<(int)rows.size();v++) for(int s=0;s<(int)rows[v].size();s++)
        rows[v][s]=p*post[1][v][s]+(1-p)*post[0][v][s];
    return rows;
}
