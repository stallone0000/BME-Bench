// Damped log-domain sum-product on all pairwise factors of the exact likelihood.
struct Arc {
    int u,v;
    Table logw;
    Vec msg,proposal;
};
double logsum(const Vec &v){
    double peak=*max_element(v.begin(),v.end()), z=0;
    for(double a:v) z+=exp(a-peak);
    return peak+log(z);
}
void normalize(Vec &v){
    double l=logsum(v);
    for(auto &a:v) a-=l;
}
Probabilities infer(const Genome &g){
    Model m(g);
    vector<Arc> arcs;
    for(int i=0;i<m.n;i++) for(auto &[j,w]:m.pairwise[i]){
        int a=w.size(),b=w[0].size();
        Table rev(b,Vec(a));
        for(int x=0;x<a;x++) for(int y=0;y<b;y++) rev[y][x]=w[x][y];
        arcs.push_back({i,j,rev,Vec(b,-log(b)),Vec(b)});
        arcs.push_back({j,i,w,Vec(a,-log(a)),Vec(a)});
    }
    Table score,mean=m.local;
    for(auto &row:mean) fill(row.begin(),row.end(),0.);
    int samples=0;
    for(int it=0;it<120;it++){
        score=m.local;
        for(auto &e:arcs)
            for(int y=0;y<e.msg.size();y++) score[e.v][y]+=e.msg[y];
        double residual=0;
        for(int j=0;j<arcs.size();j++){
            auto &e=arcs[j];
            auto &back=arcs[j^1].msg;
            Vec t(back.size());
            for(int y=0;y<e.msg.size();y++){
                for(int x=0;x<t.size();x++) t[x]=score[e.u][x]-back[x]+e.logw[y][x];
                e.proposal[y]=logsum(t);
            }
            normalize(e.proposal);
            for(int y=0;y<e.msg.size();y++){
                double diff=e.proposal[y]-e.msg[y];
                residual=max(residual,abs(diff));
                e.proposal[y]=e.msg[y]+.45*diff;
            }
            normalize(e.proposal);
        }
        for(auto &e:arcs) e.msg.swap(e.proposal);
        if(residual<1e-7 || it>=100){
            for(int j=0;j<m.n;j++){
                normalize(score[j]);
                for(int y=0;y<score[j].size();y++) mean[j][y]+=exp(score[j][y]);
            }
            samples++;
        }
        if(residual<1e-7) break;
    }
    for(auto &row:mean) for(double &a:row) a/=samples;
    return mean;
}
