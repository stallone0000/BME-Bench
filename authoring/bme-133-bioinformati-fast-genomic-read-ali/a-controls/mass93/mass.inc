#include <algorithm>
vector<Pick> mb_pair(const Library& l,const vector<Hit>& hits){
    vector<pair<double,Pick>> v;
    double z=0;
    for(int i=0;i<hits.size();i++){
        auto& h=hits[i];
        auto score=[&](Weights a,Weights b){return h.locus.prior*((1-l.mix)*a[0]*b[0]+l.mix*a[1]*b[1]);};
        z+=score(h.ext[0].total,h.ext[1].total);
        auto& x=h.ext[0].rows;auto& y=h.ext[1].rows;
        for(int j=0;j<x.size();j++)for(int k=0;k<y.size();k++)
            v.push_back({score(x[j].value,y[k].value),{i,j,k}});
    }
    stable_sort(v.begin(),v.end(),[](auto&a,auto&b){return a.first>b.first;});
    vector<Pick> out;
    double mass=0;
    for(auto& p:v){
        if(out.size()==18||mass>=.93*z)break;
        out.push_back(p.second);
        mass+=p.first;
    }
    return out;
}
