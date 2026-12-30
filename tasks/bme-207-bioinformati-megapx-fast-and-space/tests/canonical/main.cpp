#include "engine.hpp"
#include "mutate.cpp"
#include "hibf_util.cpp"

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    unsigned B, T;
    int loss;
    if (!(std::cin >> B >> T >> loss)) return 1;
    Mutate mutate("src/scores");
    HIBF engine;
    for (unsigned s=1;s<=2;s++)
        for (unsigned b=0;b<B;b++) std::cin >> engine.cohort[s][b];
    for (auto& bank : engine.sources) bank.resize(B);
    for (unsigned epoch=0;epoch<T;++epoch) {
        unsigned refresh=0;
        if (epoch) std::cin >> refresh >> engine.revision;
        for (unsigned s=0;s<3;s++) if (!epoch || refresh==s) {
            for (auto& v : engine.sources[s]) {
                std::string token;
                std::cin >> token;
                v = token=="-" ? Keys{} : mutate.mutateSingleSequenceHashes(token,loss);
                std::sort(v.begin(),v.end());
            }
        }
        if (!std::cin) return 1;
        Bins bins(B);
        for (unsigned b=0;b<B;b++) {
            for (auto& bank:engine.sources)
                bins[b].insert(bins[b].end(),bank[b].begin(),bank[b].end());
            auto& v=bins[b];
            std::sort(v.begin(),v.end());
            v.erase(std::unique(v.begin(),v.end()),v.end());
        }
        engine.refresh=refresh;
        auto layout=engine.partition(bins);
        writeLayout(layout);
        std::cout.flush();
        auto queries=readQueries(std::cin);
        engine.multiIndexing(bins,layout,queries);
        std::cout.flush();
        engine.previous=std::move(layout);
    }
}
