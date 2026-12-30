using namespace std;

// Estimate reciprocal containment using regularly sampled postings.
static vector<Keys> clusters(const Bins& bins) {
    const unsigned n=bins.size();
    vector<Keys> count(n,Keys(n));
    {
        Bins posting(3200000);
        for(unsigned b=0;b<n;b++)
            for(Key x:bins[b]) if(x%23==0) posting[x].push_back(b);
        for(auto& list:posting) for(Key a:list) for(Key b:list) count[a][b]++;
    }
    vector<bool> taken(n);
    vector<Keys> groups;
    for(unsigned b=0;b<n;b++) if(!taken[b]){
        Keys g{b};
        taken[b]=true;
        for(unsigned a=b+1;a<n;a++)
            if(!taken[a] && count[b][a]*100>max(count[b][b],count[a][a])*43 && g.size()<12){
                taken[a]=true;
                g.push_back(a);
            }
        groups.push_back(g);
    }
    return groups;
}

static vector<Lane> factor(const Bins& bins,const vector<Keys>& groups,double threshold){
    vector<Lane> lanes;
    vector<unsigned> mask(3200000);
    double avg=0;
    for(auto& bin:bins) avg+=bin.size()/double(bins.size());
    for(auto& g:groups){
        Bins parts(1<<g.size());
        Keys seen;
        for(unsigned i=0;i<g.size();i++)
            for(Key x:bins[g[i]]){
                if(!mask[x]) seen.push_back(x);
                mask[x]|=1u<<i;
            }
        for(Key x:seen) {
            parts[mask[x]].push_back(x);
            mask[x]=0;
        }
        // Preserve the exact supports giving the largest compression, and
        // fold low-payoff tails into per-reference lanes.
        for(unsigned m=1;m<parts.size();m++)
            if(popcount(m)>1 && parts[m].size()*(popcount(m)-1)<avg*threshold){
                for(unsigned i=0;i<g.size();i++) if((m>>i)&1)
                    parts[1<<i].insert(parts[1<<i].end(),parts[m].begin(),parts[m].end());
                parts[m].clear();
            }
        for(unsigned m=1;m<parts.size();m++) if(!parts[m].empty()){
            Keys labels;
            for(unsigned i=0;i<g.size();i++) if((m>>i)&1) labels.push_back(g[i]);
            lanes.push_back({move(labels),move(parts[m])});
        }
    }
    return lanes;
}
// A unit of false traffic on a long label list costs more than on a singleton.
// Sort by load corrected for this penalty and jointly price rows and hash count.
static Layout pack(vector<Lane> lanes, double E, unsigned B){
    auto weight=[](const Lane& l){return l.words.size()*cbrt(l.labels.size());};
    sort(lanes.begin(),lanes.end(),[&](auto& a,auto& b){return weight(a)>weight(b);});
    Layout result;
    for(unsigned p=0;p<lanes.size();){
        unsigned end=min(p+64, unsigned(lanes.size()));
        double sum=0;
        for(unsigned i=p;i<end;i++) sum+=lanes[i].words.size();
        double best=1e20;
        Panel winner{};
        for(unsigned h=1;h<=5;h++){
            for(double density=3;density<32;density+=.25){
                unsigned rows=min(unsigned(3.25*E/B),unsigned(ceil(density*sum/(end-p))));
                double loss=0;
                for(unsigned i=p;i<end;i++){
                    double sat=-expm1(-double(h)*lanes[i].words.size()/rows);
                    loss+=pow(sat,h)*lanes[i].labels.size();
                }
                double cost=(64*rows+2.8*sum*h)/E+(9*loss+.26*64*h)/B;
                if(cost<best){
                    best=cost;
                    winner={rows,h,{}};
                }
            }
        }
        for(;p<end;p++) winner.lanes.push_back(move(lanes[p]));
        result.push_back(move(winner));
    }
    return result;
}

Layout HIBF::partition(const Bins& bins) {
    double E=0, B=bins.size();
    for(auto& b:bins) E+=b.size();
    Layout winner;
    double best=1e20;
    const auto groups=clusters(bins);
    for(double threshold:{.28,.34,.38,.42,.46,.52,.58}) {
        auto layout=pack(factor(bins,groups,threshold),E,B);
        double bits=0,writes=0,reads=0,extra=0,links=0,peak=0;
        for(auto& p:layout) {
            bits+=64*p.rows;
            peak=max(peak,p.rows*B/E);
            reads+=64*p.hashes;
            for(auto& l:p.lanes) {
                double m=l.words.size(),a=l.labels.size();
                bits+=64+16*a;
                writes+=p.hashes*m;
                links+=a;
                extra+=a*pow(-expm1(-double(p.hashes)*m/double(p.rows)),p.hashes);
            }
        }
        // Balance predicted normalized violation against the pooled targets.
        double cost=max({bits/E/2.89,writes/E/.705,reads/B/3.80,extra/B/.210,links/B/4.73,peak/3.95});
        if(cost<best){best=cost;winner=move(layout);}
    }
    return winner;
}
void HIBF::multiIndexing(const Bins& bins,const Layout& layout,
                         const std::vector<Query>& queries) {
    // Each bit denotes one observed position, even for repeated words.
    // Keep this accumulator across splits, with only one filter resident.
    std::vector<Keys> evidence(queries.size(),Keys(bins.size()));
    for(auto& p:layout) {
        auto ibf=buildSingleIBF(p);
        for(size_t q=0;q<queries.size();++q) {
            uint32_t bit=1;
            for(Key x:queries[q].words) {
                uint64_t mask=ibf.probe(x);
                while(mask){
                    auto& lane=p.lanes[std::countr_zero(mask)];
                    mask&=mask-1;
                    for(Key b:lane.labels) evidence[q][b]|=bit;
                }
                bit<<=1;
            }
        }
    }
    std::vector<int> totalQueryHits(queries.size(),0),bits(bins.size(),0);
    unsigned queryIDX=0;
    for(const auto& query:queries){
        auto& counts=evidence[queryIDX];
        for(auto& count:counts) count=std::popcount(count);
        for(unsigned b=0;b<bins.size();++b){
            unsigned exact=0;
            if(counts[b]*100>=query.percent*query.words.size()){
                for(Key x:query.words)
                    exact+=std::binary_search(bins[b].begin(),bins[b].end(),x);
            }
            unsigned hit=exact*100>=query.percent*query.words.size();
            put32(counts[b]+256*hit);
            totalQueryHits[queryIDX]+=hit;
            bits[b]+=hit;
        }
        ++queryIDX;
    }
    for(int n:totalQueryHits) put32(n);
    for(int n:bits) put32(n);
}
