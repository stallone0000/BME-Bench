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
struct Posterior {
    double logZ=-INFINITY;
    Probabilities rows;

    void include(Posterior branch) {
        if(!isfinite(branch.logZ)) return;
        if(!isfinite(logZ)) {
            *this=move(branch);
            return;
        }
        double peak=max(logZ,branch.logZ);
        double a=exp(logZ-peak), b=exp(branch.logZ-peak);
        for(size_t v=0;v<rows.size();v++)
            for(size_t j=0;j<rows[v].size();j++)
                rows[v][j]=(a*rows[v][j]+b*branch.rows[v][j])/(a+b);
        logZ=peak+log(a+b);
    }
};

Posterior calibrate(Problem& model,const Assay& data) {
    int n=model.n;
    auto& d=model.dims;
    vector<set<int>> adj(n);
    for(auto& f:model.factors) for(int i:f.scope) for(int j:f.scope)
        if(i!=j) adj[i].insert(j);
    vector<int> order,rank(n,-1);
    // Plan before allocating conditional tables or computing integer strides.
    // Each child also retains a projection into its parent's table.
    for(int t=0;t<n;t++) {
        double best=INFINITY;
        int x=-1;
        for(int i=0;i<n;i++) if(rank[i]<0) {
            double z=d[i];
            for(int j:adj[i]) z*=d[j];
            if(x<0 || z<best) best=z,x=i;
        }
        rank[x]=t;
        order.push_back(x);
        for(int j:adj[x]) {
            adj[j].erase(x);
            for(int k:adj[x]) if(k!=j) adj[j].insert(k);
        }
    }
    auto earlier=[&](int a,int b){return rank[a]<rank[b];};
    vector<int> children(n);
    for(int x:order) if(!adj[x].empty())
        children[*min_element(adj[x].begin(),adj[x].end(),earlier)]++;
    double remaining=4*tableBudget;
    for(int x:order) {
        double count=d[x];
        for(int j:adj[x]) count*=d[j];
        remaining-=count*(3*sizeof(double)+(1+children[x])*sizeof(int));
        if(remaining<0) {
            vector<int> clique(adj[x].begin(),adj[x].end());
            clique.push_back(x);
            model.splitLargest(clique);
            if(model.splitPath<0) model.splitLargest(order);
            return {};
        }
    }
    double logZ=0;
    vector<Bucket> buckets(n);
    vector<vector<int>> queue(n);
    auto enqueue=[&](int i){
        auto& v=model.factors[i].scope;
        int root=*min_element(v.begin(),v.end(),earlier);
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
        if(b.vars.empty()) {
            // Each disconnected component contributes its own normalizer.
            if(!isfinite(message[0])) return {};
            logZ+=message[0];
        } else {
            sender.push_back(x);
            model.factors.push_back({b.vars,move(message)});
            enqueue(model.factors.size()-1);
        }
    }
    reverse(order.begin(),order.end());
    Probabilities out(n);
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
            out[x].resize(data.states[x].size());
            for(int j=0;j<d[x];j++) out[x][model.original[x][j]]=row[j];
        } else out[x]=move(row);
    }
    return {logZ,move(out)};
}

Posterior solveBranch(const Assay& data,int order,vector<int>& fixed) {
    int v;
    vector<int> support;
    {
        Problem model;
        Posterior result;
        if(model.build(data,order,fixed)) result=calibrate(model,data);
        v=model.splitPath;
        if(v<0) return result;
        support=move(model.original[v]);
    } // Release all dense factors before recursing.
    Posterior total;
    for(int state:support) {
        fixed[v]=state;
        total.include(solveBranch(data,order,fixed));
    }
    fixed[v]=-1;
    return total;
}
}
Probabilities infer(const Genome& g) {
    Assay data(g);
    vector<int> fixed(g.paths.size(),-1);
    Posterior total;
    for(int order:{0,1}) {
        auto branch=solveBranch(data,order,fixed);
        branch.logZ+=order?log(g.swap_prior):log1p(-g.swap_prior);
        total.include(move(branch));
    }
    return move(total.rows);
}
