#include <algorithm>
namespace {
struct Proposal {
    Pick p;
    int a,b;
    double joint;
};
}

vector<Pick> mb_pair(const Library& l,const vector<Hit>& hits) {
    vector<double> marginal;
    vector<Proposal> candidates;
    double z=0;
    for(const auto& hit:hits) {
        const auto& e=hit.ext;
        z+=hit.locus.prior*((1-l.mix)*e[0].total[0]*e[1].total[0]+
                            l.mix*e[0].total[1]*e[1].total[1]);
    }
    for(int h=0;h<int(hits.size());++h) {
        const auto& e=hits[h].ext;
        auto prob=[&](Weights x,Weights y) {
            return hits[h].locus.prior*((1-l.mix)*x[0]*y[0]+l.mix*x[1]*y[1])/z;
        };
        int base[2];
        for(int j=0;j<2;j++) {
            base[j]=marginal.size();
            for(auto& r:e[j].rows) marginal.push_back(prob(r.value,e[1-j].total));
        }
        for(int a=0;a<int(e[0].rows.size());++a) for(int b=0;b<int(e[1].rows.size());++b) {
            double p=prob(e[0].rows[a].value,e[1].rows[b].value);
            candidates.push_back({{h,a,b},base[0]+a,base[1]+b,p});
        }
    }

    // Build a sequence of nested exports for each locus. Rank edges
    // by mass, first coverage and deficit in each endpoint's share.
    struct Menu {
        double weight=0;
        vector<Proposal> list;
        vector<double> mass{0};
    };
    vector<Menu> menus(hits.size());
    for(int h=0;h<int(hits.size());h++) {
        auto& e=hits[h].ext;
        menus[h].weight=hits[h].locus.prior*((1-l.mix)*e[0].total[0]*e[1].total[0]+
                                             l.mix*e[0].total[1]*e[1].total[1])/z;
    }
    for(auto c:candidates) if(c.joint>1e-8) menus[c.p.hit].list.push_back(c);
    vector<double> used(marginal.size());
    vector<double> targets{1};
    for(auto& m:menus) {
        auto& v=m.list;
        for(int k=0;k<min(64,int(v.size()));k++) {
            double best=-1;
            int idx=k;
            for(int j=k;j<int(v.size());j++) {
                auto& c=v[j];
                double gain=c.joint;
                for(int i:{c.a,c.b}) {
                    if(!used[i]) gain+=.13*marginal[i];
                    gain+=.6*clamp((m.mass.back()+c.joint)*marginal[i]/m.weight-used[i],0.,c.joint);
                }
                if(gain>best) best=gain,idx=j;
            }
            swap(v[k],v[idx]);
            auto& c=v[k];
            used[c.a]+=c.joint;
            used[c.b]+=c.joint;
            m.mass.push_back(m.mass.back()+c.joint);
            targets.push_back(m.mass.back()/m.weight);
        }
    }
    // Sweep common retention fractions. Each breakpoint induces a
    // coordinated proposal across homologs. Evaluate true global
    // distortions after conditioning, including missing support.
    vector<Pick> answer,trial;
    double best=1e100;
    vector<int> touched;
    fill(used.begin(),used.end(),0);
    vector<int> counts(menus.size());
    for(double target:targets) {
        double sum=0;
        int size=0;
        for(int i=0;i<int(menus.size());i++) {
            auto& m=menus[i];
            double goal=target*m.weight;
            int k=lower_bound(m.mass.begin(),m.mass.end(),goal)-m.mass.begin();
            if(k && (k==int(m.mass.size()) || goal-m.mass[k-1]<m.mass[k]-goal)) --k;
            counts[i]=k;
            sum+=m.mass[k];
            size+=k;
        }
        if(!size || size>64) continue;
        double tv=0;
        trial.clear();
        touched.clear();
        for(int i=0;i<int(menus.size());i++) {
            auto& m=menus[i];
            tv+=max(0.,m.mass[counts[i]]/sum-m.weight);
            for(int k=0;k<counts[i];k++) {
                auto& c=m.list[k];
                trial.push_back(c.p);
                for(int j:{c.a,c.b}) {
                    if(!used[j]) touched.push_back(j);
                    used[j]+=c.joint;
                }
            }
        }
        double missing=1,distortion=0;
        for(int j:touched) {
            missing-=.5*marginal[j];
            distortion+=.5*max(0.,used[j]/sum-marginal[j]);
            used[j]=0;
        }
        double loss=1-sum+.55*missing+.9*distortion+1.5*tv+.019*size+.022*touched.size();
        // Extra penalty for large individual shifts of locus support.
        loss+=12*max(0.,tv-.01);
        if(loss<best) best=loss,answer=trial;
    }
    if(answer.empty()) answer.push_back(max_element(candidates.begin(),candidates.end(),
        [](auto& a,auto& b){return a.joint<b.joint;})->p);
    return answer;
}
