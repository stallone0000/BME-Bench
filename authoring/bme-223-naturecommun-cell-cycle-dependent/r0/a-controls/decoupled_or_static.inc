// Exact single-path likelihood with all other paths at their prior mean.
Probabilities infer(const Genome& g){
    Model m(g);
    for(int i=0;i<g.paths.size();i++) for(auto &[j,w]:m.pairwise[i]){
        if(j<g.paths.size()) continue;
        for(int x=0;x<w.size();x++){
            double a=w[x][0]+m.local[j][0], b=w[x][1]+m.local[j][1];
            m.local[i][x]+=max(a,b)+log1p(exp(-abs(a-b)));
        }
    }
    for(auto &v:m.local){
        double a=*max_element(v.begin(),v.end()),z=0;
        for(double &x:v) z+=(x=exp(x-a));
        for(double &x:v) x/=z;
    }
    return m.local;
}
