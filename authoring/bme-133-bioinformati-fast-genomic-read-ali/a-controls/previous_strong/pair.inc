#include <algorithm>
struct Entry { Pick pick; double p; int a,b; };

// Full shared-state posterior. Spend a fixed allowance on diverse alternatives.
// Include joint and both marginal rewards. Suppress repeated row credit.
vector<Pick> mb_pair(const Library& l,const vector<Hit>& hits) {
    vector<Entry> edges;
    vector<double> mass;
    double z=0;
    for(int h=0;h<int(hits.size());++h) {
        auto prob=[&](Weights x,Weights y){
            return hits[h].locus.prior*((1-l.mix)*x[0]*y[0]+l.mix*x[1]*y[1]);
        };
        auto& e=hits[h].ext;
        z+=prob(e[0].total,e[1].total);
        int base[2];
        for(int j=0;j<2;++j) {
            base[j]=mass.size();
            for(auto& r:e[j].rows) mass.push_back(prob(r.value,e[1-j].total));
        }
        for(int i=0;i<int(e[0].rows.size());++i)
            for(int j=0;j<int(e[1].rows.size());++j)
                edges.push_back({{h,i,j},prob(e[0].rows[i].value,e[1].rows[j].value),base[0]+i,base[1]+j});
    }
    vector<Pick> out;
    vector<bool> used(mass.size());
    int rows=0;
    while(out.size()<11 && !edges.empty()) {
        double best=0;
        int take=-1;
        for(int i=0;i<int(edges.size());i++) {
            auto& e=edges[i];
            int added=!used[e.a]+!used[e.b];
            if(rows+added>10) continue;
            double score=e.p+.6*(mass[e.a]+mass[e.b]);
            if(score>best) best=score,take=i;
        }
        if(take<0 || (!out.empty() && best<.0001*z)) break;
        auto e=edges[take];
        out.push_back(e.pick);
        for(int i:{e.a,e.b}) {
            rows+=!used[i];
            used[i]=true;
            mass[i]=0;
        }
        edges[take]=edges.back();
        edges.pop_back();
    }
    return out;
}
