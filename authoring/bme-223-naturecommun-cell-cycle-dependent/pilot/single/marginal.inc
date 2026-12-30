// Scatter indices from a clique to a factor in its own storage order.
vector<int> project(const vector<int>& scope,const vector<int>& stride,
                    const vector<int>& dim,int count) {
    vector<int> index(count);
    int step=1;
    for(int v:scope) {
        for(int base=0;base<count;base+=stride[v]*dim[v])
            for(int x=1;x<dim[v];x++) {
                int* ptr=index.data()+base+stride[v]*x;
                for(int j=0;j<stride[v];j++) ptr[j]+=x*step;
            }
        step*=dim[v];
    }
    return index;
}
struct Bucket {
    vector<int> vars;
    vector<pair<int,vector<int>>> children;
    Vec cond, mass;
};
Probabilities calibrate(Problem& model) {
    int n=model.n;
    auto& d=model.dims;
    vector<set<int>> adj(n);
    for(auto& f:model.factors) for(int i:f.scope) for(int j:f.scope)
        if(i!=j) adj[i].insert(j);
    vector<int> order,rank(n,-1);
    for(int t=0;t<n;t++) {
        double best=1e300;
        int x=-1;
        for(int i=0;i<n;i++) if(rank[i]<0) {
            double z=d[i];
            for(int j:adj[i]) z*=d[j];
            if(z<best) best=z,x=i;
        }
        if(best>4000000) throw length_error("oversize clique");
        rank[x]=t;
        order.push_back(x);
        for(int j:adj[x]) {
            adj[j].erase(x);
            for(int k:adj[x]) if(k!=j) adj[j].insert(k);
        }
    }
    vector<Bucket> buckets(n);
    vector<vector<int>> queue(n);
    auto enqueue=[&](int i){
        auto& v=model.factors[i].scope;
        int root=*min_element(v.begin(),v.end(),[&](int a,int b){return rank[a]<rank[b];});
        queue[root].push_back(i);
    };
    int original=model.factors.size();
    vector<int> sender;
    for(int i=0;i<original;i++) enqueue(i);
    for(int x:order) {
        Bucket& b=buckets[x];
        vector<int> stride(n);
        stride[x]=1;
        int count=d[x];
        for(int j:adj[x]) {
            b.vars.push_back(j);
            stride[j]=count;
            count*=d[j];
        }
        b.cond.resize(count);
        for(int i:queue[x]) {
            auto& f=model.factors[i];
            auto idx=project(f.scope,stride,d,count);
            for(int k=0;k<count;k++) b.cond[k]+=f.logw[idx[k]];
            if(i>=original) b.children.emplace_back(sender[i-original],move(idx));
            Vec().swap(f.logw);
        }
        Vec message;
        for(int k=0;k<count;k+=d[x]) {
            double* a=&b.cond[k];
            double peak=*max_element(a,a+d[x]),sum=0;
            if(!isfinite(peak)) {
                fill(a,a+d[x],0.);
                message.push_back(-INFINITY);
                continue;
            }
            for(int j=0;j<d[x];j++) sum+=(a[j]=exp(a[j]-peak));
            for(int j=0;j<d[x];j++) a[j]/=sum;
            message.push_back(peak+log(sum));
        }
        b.mass.resize(message.size(),b.vars.empty()?1.:0.);
        if(!b.vars.empty()) {
            sender.push_back(x);
            model.factors.push_back({b.vars,move(message)});
            enqueue(model.factors.size()-1);
        }
    }
    reverse(order.begin(),order.end());
    Probabilities out(n-1);
    for(int x:order) {
        Bucket& b=buckets[x];
        Vec row(d[x]);
        for(int k=0;k<(int)b.cond.size();k++) {
            double joint=b.mass[k/d[x]]*b.cond[k];
            row[k%d[x]]+=joint;
            for(auto& [y,index]:b.children) buckets[y].mass[index[k]]+=joint;
        }
        double z=accumulate(row.begin(),row.end(),0.);
        for(double& p:row) p/=z;
        if(x<(int)model.original.size()) {
            out[x].resize(model.widths[x]);
            for(int j=0;j<d[x];j++) out[x][model.original[x][j]]=row[j];
        } else if(x<n-1) out[x]=move(row);
    }
    return out;
}
}
Probabilities infer(const Genome& g) {
    Problem model(g);
    return calibrate(model);
}
