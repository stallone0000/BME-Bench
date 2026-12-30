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

static vector<Lane> factor(const Bins& bins){
    auto groups=clusters(bins);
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
        // A selected support may represent the common component of many
        // different observed supports. Price its marginal cost after retiling.
        const unsigned N=parts.size();
        Keys cost(N),choice(N),supports;
        for(unsigned m=1;m<N;++m){
            cost[m]=popcount(m);
            choice[m]=m&-m;
            if(parts[m].size()) supports.push_back(m);
        }
        for(;;){
            double best=avg*.26;
            unsigned pick=0;
            for(unsigned sub=3;sub<N;sub++) if(cost[sub]>1){
                double gain=0;
                for(auto m:supports) if((m&sub)==sub && cost[m]>cost[m^sub]+1)
                    gain+=(cost[m]-cost[m^sub]-1)*parts[m].size();
                if(gain>best) best=gain,pick=sub;
            }
            if(!pick) break;
            for(unsigned m=pick;m<N;++m) if((m&pick)==pick && cost[m]>cost[m^pick]+1){
                cost[m]=cost[m^pick]+1;
                choice[m]=pick;
            }
        }
        Bins packed(N);
        for(auto m:supports) for(unsigned rem=m;rem;rem^=choice[rem]){
            auto& dst=packed[choice[rem]];
            dst.insert(dst.end(),parts[m].begin(),parts[m].end());
        }
        parts.swap(packed);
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
    // Global traffic target. If the independent occupancy model predicts
    // a burst, reprice the panels before moving any payloads.
    for(double price:{9.,9.4,9.8,10.2,10.6,11.}) {
        result.clear();
        double predicted=0;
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
                    double cost=(64*rows+2.8*sum*h)/E+(price*loss+.26*64*h)/B;
                    if(cost<best){
                        best=cost;
                        winner={rows,h,{}};
                    }
                }
            }
            for(;p<end;p++){
                double load=double(winner.hashes)*lanes[p].words.size()/winner.rows;
                predicted+=pow(-expm1(-load),winner.hashes)*lanes[p].labels.size();
            }
            result.push_back(move(winner));
        }
        if(predicted/B<=.185) break;
    }
    for(unsigned i=0;i<lanes.size();++i) result[i/64].lanes.push_back(move(lanes[i]));
    return result;
}

Layout HIBF::partition(const Bins& bins) {
    double E=0;
    for(auto& b:bins) E+=b.size();
    return pack(factor(bins),E,bins.size());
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
