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

    // Independent shadow prices for issuing a pair and opening a row.
    // Charge the latter only on first use, like the marginal coverage credit.
    static double pairDebt=0, rowDebt=0;
    double jointLoss=1,mateLoss=1;
    double price=.024*exp(clamp(pairDebt/110.,-3.,3.));
    double storage=.027*exp(clamp(rowDebt/65.,-3.,3.));
    vector<bool> exported(marginal.size());
    vector<Pick> out;
    while(out.size()<64 && !candidates.empty()) {
        int k=-1;
        double best=-1e100;
        for(int i=0;i<int(candidates.size());++i) {
            const auto& c=candidates[i];
            double gain=c.joint-price;
            for(int x:{c.a,c.b}) if(!exported[x]) gain+=.38*marginal[x]-storage;
            if(gain>best) best=gain,k=i;
        }
        if(best<=0 && !out.empty()) break;
        const auto& c=candidates[k];
        out.push_back(c.p);
        jointLoss-=c.joint;
        for(int x:{c.a,c.b}) if(!exported[x]) mateLoss-=.5*marginal[x];
        exported[c.a]=exported[c.b]=true;
        candidates[k]=candidates.back();
        candidates.pop_back();
    }
    // Reinvest part of the work saved on concentrated posteriors in
    // streams with high loss. Both residuals use full path partitions.
    // Limit accumulated debt so a change in library can reverse it.
    // Draw on a bounded work reserve when the running joint loss is high.
    static double excess=0, drawn=0;
    static int seen=0;
    excess+=jointLoss-.224;
    ++seen;
    double reserve=clamp(40*excess,0.,.70*seen);
    double delta=clamp(reserve-drawn,-2.,2.);
    drawn+=delta;
    pairDebt-=delta;
    rowDebt-=.52*delta;
    pairDebt=clamp(pairDebt+out.size()-7.5-13*(jointLoss-.19),-330.,330.);
    rowDebt=clamp(rowDebt+count(exported.begin(),exported.end(),true)-6.42-22*(mateLoss-.10),-195.,195.);
    return out;
}
