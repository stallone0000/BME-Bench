// Condition on each possible assignment of the late libraries. Variational
// coordinate ascent with full path histories and phase pairs as blocks.
struct Slice {
    int target, d, step;
    const double* weights;
    vector<int> other,shape;
    int count;
    void contract(const Probabilities& q,Vec& field) const {
        int index=0;
        for(int i=0;i<count;i++){
            int a=i;
            double w=1;
            for(int j=0;j<(int)other.size();j++){
                w*=q[other[j]][a%shape[j]];
                a/=shape[j];
            }
            for(int x=0;x<d;x++) field[x]+=w*weights[index+x*step];
            index++;
            if(index%step==0) index+=step*(d-1);
        }
    }
};
Vec soft(Vec x) {
    double z=0,m=*max_element(x.begin(),x.end());
    for(auto& a:x) z+=(a=exp(a-m));
    for(auto& a:x) a/=z;
    return x;
}
pair<double,Probabilities> fit(const Problem& m,int h){
    int n=m.n-1;
    vector<vector<Slice>> incident(n);
    for(int k=m.n;k<(int)m.factors.size();k++){
        auto& f=m.factors[k];
        int size=f.logw.size()/2;
        int step=1;
        for(int v:f.scope) if(v!=n){
            Slice s{v,m.dims[v],step,f.logw.data()+h*size,{},{},size/m.dims[v]};
            for(int j:f.scope) if(j!=v && j!=n) {
                s.other.push_back(j);
                s.shape.push_back(m.dims[j]);
            }
            incident[v].push_back(s);
            step*=s.d;
        }
    }
    Probabilities q;
    for(int v=0;v<n;v++) q.push_back(soft(m.factors[v].logw));
    for(int it=0;it<20;it++){
        double change=0;
        for(int k=0;k<n;k++){
            int v=it%2?n-1-k:k;
            Vec score=m.factors[v].logw;
            for(auto& s:incident[v]) s.contract(q,score);
            auto update=soft(score);
            for(int j=0;j<m.dims[v];j++){
                double delta=update[j]-q[v][j];
                change=max(change,abs(delta));
                q[v][j]+=.88*delta;
            }
        }
        if(change<1e-6) break;
    }
    double bound=m.factors[n].logw[h];
    for(int v=0;v<n;v++){
        Vec score=m.factors[v].logw;
        for(auto& s:incident[v]) if(s.step==1) s.contract(q,score);
        for(int j=0;j<m.dims[v];j++)
            if(q[v][j]>0) bound+=q[v][j]*(score[j]-log(q[v][j]));
    }
    return {bound,q};
}
}
Probabilities infer(const Genome& g){
    Problem m(g);
    auto [a,x]=fit(m,0);
    auto [b,y]=fit(m,1);
    auto weights=soft({a,b});
    for(int i=0;i<m.n-1;i++){
        double sum=0;
        for(int j=0;j<m.dims[i];j++)
            sum+=(x[i][j]=x[i][j]*weights[0]+y[i][j]*weights[1]);
        for(double& u:x[i]) u/=sum;
    }
    return x;
}
