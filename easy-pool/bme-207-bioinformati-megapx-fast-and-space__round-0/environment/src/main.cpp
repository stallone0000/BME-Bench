#include "engine.hpp"
#include "mutate.cpp"
#include "hibf_util.cpp"

int main() {
    std::ios::sync_with_stdio(false);
    auto batch=readBatch(std::cin);
    Mutate mutate("src/scores");
    Bins bins;
    for(auto& s:batch.proteins)
        bins.push_back(mutate.mutateSingleSequenceHashes(s,batch.loss));
    HIBF engine;
    auto layout=engine.partition(bins);
    writeLayout(layout);
    engine.multiIndexing(bins, layout, batch.queries);
}
