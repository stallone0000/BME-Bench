}
// Keep full within-derivative physics, marginalize over phase and sample
// order for each isolated derivative with other paths at baseline dosage.
Probabilities infer(const Genome& g){
    Probabilities out;
    int P=g.paths.size();
    for(int p=0;p<P;p++){
        Genome local=g;
        local.pools.clear();
        local.paths={g.paths[p]};
        local.paths.front().id=0;
        Problem m(local);
        auto score=m.factors[0].logw;
        auto logadd=[](double x,double y){return max(x,y)+log1p(exp(-abs(x-y)));};
        for(int i=0;i<(int)score.size();i++){
            double weight[2]={log1p(-g.swap_prior),log(g.swap_prior)};
            for(auto& f:m.factors) if(f.scope.size()==3) {
                for(int b=0;b<2;b++){
                    double total=-1e200;
                    for(int y=0;y<4;y++) total=logadd(total,m.factors[f.scope[1]].logw[y]+
                        f.logw[i+score.size()*(4*b+y)]);
                    weight[b]+=total;
                }
            }
            score[i]+=logadd(weight[0],weight[1]);
        }
        double z=-1e200;
        for(double x:score) z=logadd(x,z);
        for(double& x:score) x=exp(x-z);
        out.push_back(score);
    }
    for(auto c:g.chromosomes){
        double x=c.flip,b=g.phase_switch;
        out.push_back({(1-x)*(1-b),(1-x)*b,x*b,x*(1-b)});
    }
    return out;
}
