using namespace std;

// Estimate reciprocal containment using regularly sampled postings.
static vector<Keys> clusters(const Bins& bins) {
    const unsigned n=bins.size();
    vector<Keys> count(n,Keys(n));
    {
        Bins posting(3200000/13+1);
        for(unsigned b=0;b<n;b++)
            for(Key x:bins[b]) if(x%13==0) posting[x/13].push_back(b);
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
    unsigned active=0;
    for(auto& bin:bins) if(bin.size()) {avg+=bin.size(); active++;}
    if(!active) return {};
    avg/=active;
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
            sort(parts[m].begin(),parts[m].end());
            lanes.push_back({move(labels),move(parts[m])});
        }
    }
    return lanes;
}
// Size each group of parallel filters as a unit. The lane distribution
// is stratified by posting count and fanout to keep all channels busy.
// Use smaller rows for high-turnover cohorts. The stable reference can
// afford extra precision without paying a recurring publication charge.
static Layout pack(vector<Lane> lanes,unsigned h=3,double price=68) {
    auto weight=[](const Lane& l){return l.words.size()*cbrt(l.labels.size());};
    sort(lanes.begin(),lanes.end(),[&](auto& a,auto& b){return weight(a)>weight(b);});
    const unsigned count=lanes.size();
    Layout result;
    if(!count) return result;
    // Choose cuts between bands, paying the full row width for partial panels.
    struct Cut {double cost=1e99; unsigned end=0,n=0,h=0;};
    vector<Cut> dp(count+1);
    dp[count].cost=0;
    double mean=0;
    for(auto& l:lanes) mean+=double(l.words.size())/count;
    for(int i=int(count)-1;i>=0;--i) {
        if(i%6) continue;
        const unsigned last=min(count,i+192u);
        double keys=0;
        for(unsigned e=i+1;e<=last;e++){
            keys+=lanes[e-1].words.size();
            if(dp[e].cost>1e98 || (e<count && e-i<36)) continue;
            unsigned channels=min(3u,e-i);
            for(double density=5;density<=25;density+=.5){
                unsigned n=clamp(unsigned(ceil(density*keys/(e-i))),1u,2000000u);
                double fp=0;
                for(unsigned k=i;k<e;k++){
                    double z=-expm1(-double(h)*lanes[k].words.size()/n);
                    fp+=z*z*(h==3?z:1)*lanes[k].labels.size();
                }
                double cost=dp[e].cost+channels*64.*n+2*keys*h+mean*(price*fp+.18*192*h);
                if(cost<dp[i].cost) dp[i]={cost,e,n,h};
            }
        }
    }
    for(unsigned i=0;i<count;){
        auto [cost,end,n,h]=dp[i];
        auto start=result.size();
        result.resize(start+min(end-i,3u),Panel{n,h,{}});
        for(unsigned k=i;k<end;k++)
            result[start+(k-i)%3].lanes.push_back(move(lanes[k]));
        i=end;
    }
    return result;
}

static Layout makeLayer(const Bins& layer){
    return pack(factor(layer));
}

static void deduct(Bins& remaining,const Layout& layer){
    for(auto& panel:layer) for(auto& lane:panel.lanes) for(auto b:lane.labels){
        auto& keys=remaining[b];
        Keys diff;
        set_difference(keys.begin(),keys.end(),lane.words.begin(),lane.words.end(),back_inserter(diff));
        keys.swap(diff);
    }
}

Layout HIBF::partition(const Bins& bins) {
    if(!refresh) saved[0]=pack(factor(sources[0]),3,158);
    auto remaining=bins;
    deduct(remaining,saved[0]);
    unsigned changed=refresh ? (refresh-1)*2+revision : 4;
    if(refresh) for(unsigned i=0;i<4;i++)
        if(i!=changed) deduct(remaining,cache[i]);
    for(unsigned i=0;i<4;i++) if(!refresh || i==changed) {
        unsigned s=i/2+1;
        Bins layer(bins.size());
        for(unsigned b=0;b<bins.size();b++) if(cohort[s][b]==i%2){
            auto& a=remaining[b];
            auto& v=sources[s][b];
            set_intersection(a.begin(),a.end(),v.begin(),v.end(),back_inserter(layer[b]));
        }
        cache[i]=makeLayer(layer);
        deduct(remaining,cache[i]);
    }
    Layout result=saved[0];
    for(auto& layer:cache) result.insert(result.end(),layer.begin(),layer.end());
    // A surviving copy in a different feed may be the sole remaining
    // witness for an incidence that used to belong to the revised cohort.
    vector<Lane> spill;
    for(unsigned b=0;b<remaining.size();b++) if(!remaining[b].empty())
        spill.push_back({{b},move(remaining[b])});
    for(auto& panel:pack(move(spill),2,230)) result.push_back(move(panel));
    return result;
}
void HIBF::multiIndexing(const Bins& bins,const Layout& layout,
                         const std::vector<Query>& queries) {
    // Each bit denotes one observed position, even for repeated words.
    // Keep this accumulator across splits, with only one filter resident.
    std::vector<Keys> evidence(queries.size(),Keys(bins.size()));
    for(auto& p:layout) {
        // This variant owns a separate builder and performs the entire
        // query using the independently reconstructed filter.
        Filter ibf(p);
        for(unsigned j=0;j<p.lanes.size();++j)
            for(auto x:p.lanes[j].words) ibf.emplace(x,j);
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
