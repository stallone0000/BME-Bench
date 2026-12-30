Layout HIBF::partition(const Bins& userBins) {
    // TODO replace contiguous splits with a storage-efficient layout.
    Layout result;
    for(unsigned b=0;b<userBins.size();++b) {
        if(b%64==0) result.push_back({1024,3,{}});
        result.back().lanes.push_back({{b},userBins[b]});
    }
    return result;
}

void HIBF::multiIndexing(const Bins& bins, const Layout& panels,
                         const std::vector<Query>& queries) {
    std::vector<int> totalQueryHits(queries.size(),0);
    std::vector<int> bits(bins.size(),0);
    // TODO restore probing, confirmation and global assignment accounting.
    for (auto& p:panels) {
        auto ibf=buildSingleIBF(p);
    }
    for(auto& query:queries) {
        for(auto& bin:bins) put32(0);
    }
    for(int x:totalQueryHits) put32(x);
    for(int x:bits) put32(x);
}
