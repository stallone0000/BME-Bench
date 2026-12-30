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
    vector<double> prior,counts(marginal.size()),kept(hits.size());
    for(auto& h:hits)
        prior.push_back(h.locus.prior*((1-l.mix)*h.ext[0].total[0]*h.ext[1].total[0]+
            l.mix*h.ext[0].total[1]*h.ext[1].total[1])/z);
    for(auto& x:marginal) x/=z;
    for(auto& e:v)e.w/=z;
    sort(v.begin(),v.end(),[](auto a, auto b){return a.w>b.w;});
    while(v.size()>1 && v.back().w<1e-7) v.pop_back();
    vector<int> rows;
    vector<Pick> path,answer;
    double best=1e30,sum=0,missing=1;
    // Full posterior, exact distortion-aware search along a greedy trajectory.
    // Damp locus penalty during construction to permit temporary imbalances.
    while(!v.empty() && path.size()<64){
        double low=1e30;
        int idx=-1;
        for(int i=0;i<int(v.size());++i){
            auto e=v[i];
            double s=sum+e.w;
            double m=missing,t=0,d=0;
            int u=rows.size();
            for(int j:{e.x,e.y})if(!counts[j]){
                m-=.5*marginal[j]; u++;
                d+=.5*max(0.,e.w/s-marginal[j]);
            }
            for(int j:rows)
                d+=.5*max(0.,(counts[j]+((j==e.x||j==e.y)?e.w:0))/s-marginal[j]);
            for(int j=0;j<int(prior.size());++j)
                t+=max(0.,(kept[j]+(j==e.p.hit?e.w:0))/s-prior[j]);
            double cost=1-s+.55*m+.9*d+.019*(path.size()+1)+.022*u;
            if(cost+1.5*t<best){
                best=cost+1.5*t;answer=path;answer.push_back(e.p);
            }
            if(cost+.35*t<low) low=cost+.35*t,idx=i;
        }
        auto e=v[idx];
        path.push_back(e.p);
        sum+=e.w;kept[e.p.hit]+=e.w;
        for(int j:{e.x,e.y}){
            if(!counts[j])rows.push_back(j),missing-=.5*marginal[j];
            counts[j]+=e.w;
        }
        v[idx]=v.back();v.pop_back();
    }
    return answer;
}
