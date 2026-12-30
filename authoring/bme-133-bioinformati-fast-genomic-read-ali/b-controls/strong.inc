#include <algorithm>
vector<Pick> mb_pair(const Library& l,const vector<Hit>& hits){
    struct Edge {Pick p; int x,y; double w;};
    vector<Edge> edges;
    vector<double> locus,row;
    double z=0;
    for(int i=0;i<hits.size();i++){
        auto& h=hits[i];
        auto score=[&](Weights a,Weights b){return h.locus.prior*((1-l.mix)*a[0]*b[0]+l.mix*a[1]*b[1]);};
        auto& a=h.ext[0]; auto& b=h.ext[1];
        locus.push_back(score(a.total,b.total)); z+=locus.back();
        int u=row.size(), v=u+a.rows.size();
        for(auto& x:a.rows)row.push_back(score(x.value,b.total));
        for(auto& y:b.rows)row.push_back(score(a.total,y.value));
        for(int j=0;j<a.rows.size();j++)for(int k=0;k<b.rows.size();k++)
            edges.push_back({{i,j,k},u+j,v+k,score(a.rows[j].value,b.rows[k].value)});
    }
    for(auto& x:locus)x/=z;
    for(auto& x:row)x/=z;
    for(auto& e:edges)e.w/=z;
    stable_sort(edges.begin(),edges.end(),[](auto& a,auto& b){return a.w>b.w;});
    while(edges.size()>128 || (edges.size()>1 && edges.back().w<1e-6))edges.pop_back();
    vector<double> used(row.size()),share(locus.size());
    vector<int> active;
    vector<Pick> prefix,best;
    double H=0,M=1,cost=1e50;
    while(prefix.size()<64 && !edges.empty()){
        double low=1e50;
        int idx=-1;
        for(int i=0;i<edges.size();i++){
            auto e=edges[i];
            if(!e.w)continue;
            double mass=H+e.w,loss=M,T=0,V=0;
            for(int j=0;j<share.size();j++)
                T+=max(0.,(share[j]+(j==e.p.hit?e.w:0))/mass-locus[j]);
            int U=active.size();
            for(int j:active)
                V+=.5*max(0.,(used[j]+(j==e.x||j==e.y?e.w:0))/mass-row[j]);
            for(int j:{e.x,e.y})if(!used[j]){
                U++;loss-=.5*row[j];
                V+=.5*max(0.,e.w/mass-row[j]);
            }
            double c=(1-mass)/.171+loss/.0496+(prefix.size()+1)/19.+U/14.5+T/.00157+V/.0598;
            if(c<low)low=c,idx=i;
        }
        if(idx<0)break;
        auto e=edges[idx];edges.erase(edges.begin()+idx);
        H+=e.w; share[e.p.hit]+=e.w;
        for(int j:{e.x,e.y}){
            if(!used[j])active.push_back(j),M-=.5*row[j];
            used[j]+=e.w;
        }
        prefix.push_back(e.p);
        if(low<cost)cost=low,best=prefix;
    }
    return best;
}
