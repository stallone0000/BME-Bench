Layout HIBF::partition(const Bins& bins){
    Keys ids(bins.size());
    std::iota(ids.begin(),ids.end(),0);
    std::sort(ids.begin(),ids.end(),[&](Key a,Key b){return bins[a].size()>bins[b].size();});
    Layout layout;
    for(Key i=0;i<ids.size();i++){
        Key b=ids[i];
        if(i%64==0) layout.push_back({unsigned(6*bins[b].size()),2,{}});
        layout.back().lanes.push_back({{b},bins[b]});
    }
    return layout;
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
