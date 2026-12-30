#include <algorithm>
vector<Pick> mb_pair(const Library& l,const vector<Hit>& hits){
    struct Edge {Pick p; double w; int x,y;};
    vector<Edge> v;
    vector<double> marginal;
    double z=0;
    for(int i=0;i<hits.size();i++){
        auto& h=hits[i];
        auto score=[&](Weights a,Weights b){return h.locus.prior*((1-l.mix)*a[0]*b[0]+l.mix*a[1]*b[1]);};
        z+=score(h.ext[0].total,h.ext[1].total);
        auto& x=h.ext[0].rows;auto& y=h.ext[1].rows;
        int a=marginal.size(), b=a+x.size();
        for(auto& r:x)marginal.push_back(score(r.value,h.ext[1].total));
        for(auto& r:y)marginal.push_back(score(h.ext[0].total,r.value));
        for(int j=0;j<x.size();j++)for(int k=0;k<y.size();k++)
            v.push_back({{i,j,k},score(x[j].value,y[k].value),a+j,b+k});
    }
    static double debt=0;
    double price=z*.019*exp(clamp(debt/180.,-3.,3.));
    vector<Pick> out;
    while(!v.empty()&&out.size()<64){
        auto gain=[&](const Edge& e){return e.w+.35*(marginal[e.x]+marginal[e.y]);};
        auto it=max_element(v.begin(),v.end(),[&](auto& a,auto& b){return gain(a)<gain(b);});
        if(!out.empty()&&gain(*it)<price)break;
        out.push_back(it->p);
        marginal[it->x]=marginal[it->y]=0;
        *it=v.back();v.pop_back();
    }
    debt=clamp(debt+out.size()-11.2,-540.,540.);
    return out;
}
