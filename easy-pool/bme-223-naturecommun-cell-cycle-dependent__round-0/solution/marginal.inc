// Buckets store conditional distributions for a reverse calibration pass.
// Argument 0 varies fastest in every flat table.
struct Bucket {
    vector<int> vars, child;
    vector<vector<int>> indices;
    Vec conditional, message;
};
Probabilities infer(const Genome& g){
    Model m(g);
    int n=m.n;
    vector<int> size(n);
    vector<set<int>> nbr(n);
    vector<Bucket> buckets(n);
    for(int i=0;i<n;i++){
        size[i]=m.local[i].size();
        for(auto &[j,f]:m.pairwise[i]){
            nbr[i].insert(j);
            nbr[j].insert(i);
        }
    }
    vector<int> order, rank(n,-1);
    for(int k=0;k<n;k++){
        double best=1e200;
        int x=-1;
        for(int i=0;i<n;i++) if(rank[i]<0){
            double work=size[i];
            for(int j:nbr[i]) work*=size[j];
            if(work<best) best=work,x=i;
        }
        if(best>3000000) throw runtime_error("width");
        order.push_back(x);
        rank[x]=k;
        for(int i:nbr[x]){
            nbr[i].erase(x);
            for(int j:nbr[x]) if(i!=j) nbr[i].insert(j);
        }
    }
    for(int x:order){
        auto &b=buckets[x];
        b.vars.push_back(x);
        int d=size[x],count=1;
        for(int j:nbr[x]){
            b.vars.push_back(j);
            count*=size[j];
        }
        if(count>1){
            int parent=*min_element(nbr[x].begin(),nbr[x].end(),
                                    [&](int u,int v){return rank[u]<rank[v];});
            buckets[parent].child.push_back(x);
        }
        b.conditional.resize(count*d);
        b.message.resize(count);
        for(int y:b.child)
            b.indices.emplace_back(count*d);
        vector<int> assignment(n);
        vector<pair<int,Table>> edges;
        for(int j:nbr[x]){
            if(m.pairwise[x].count(j)) edges.emplace_back(j,m.pairwise[x][j]);
            if(m.pairwise[j].count(x)){
                Table tr(d,Vec(size[j]));
                for(int r=0;r<d;r++) for(int s=0;s<size[j];s++)
                    tr[r][s]=m.pairwise[j][x][s][r];
                edges.emplace_back(j,move(tr));
            }
        }
        for(int a=0;a<count;a++){
            int h=a;
            for(int j:nbr[x]){
                assignment[j]=h%size[j];
                h/=size[j];
            }
            double *p=b.conditional.data()+a*d;
            for(int r=0;r<d;r++){
                assignment[x]=r;
                double z=m.local[x][r];
                for(auto &[j,f]:edges) z+=f[r][assignment[j]];
                int l=0;
                for(int y:b.child){
                    auto &c=buckets[y];
                    int idx=0;
                    for(int k=int(c.vars.size())-1;k>=1;k--){
                        int i=c.vars[k];
                        idx=idx*size[i]+assignment[i];
                    }
                    b.indices[l++][a*d+r]=idx;
                    z+=c.message[idx];
                }
                p[r]=z;
            }
            double top=*max_element(p,p+d),sum=0;
            for(int r=0;r<d;r++) sum+=(p[r]=exp(p[r]-top));
            for(int r=0;r<d;r++) p[r]/=sum;
            b.message[a]=top+log(sum);
        }
    }
    Table result(n);
    for(auto &b:buckets) fill(b.message.begin(),b.message.end(),b.message.size()==1?1.:0.);
    reverse(order.begin(),order.end());
    for(int x:order){
        auto &b=buckets[x];
        int d=size[x];
        result[x].resize(d);
        for(int t=0;t<(int)b.conditional.size();t++){
            double q=b.message[t/d]*b.conditional[t];
            result[x][t%d]+=q;
            for(int j=0;j<(int)b.child.size();j++)
                buckets[b.child[j]].message[b.indices[j][t]]+=q;
        }
    }
    return result;
}
