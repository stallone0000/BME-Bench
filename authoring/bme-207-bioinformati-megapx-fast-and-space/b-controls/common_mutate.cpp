// Fast exact BLOSUM62 5-mer expansion (shared by controls 2, 3, 4)
#include <array>
#include <utility>

Keys Mutate::mutateSingleSequenceHashes(const std::string& sequence, int loss) {
    static bool init = false;
    static std::array<std::vector<std::pair<int, int>>, 20> losses;
    if (!init) {
        for (int a = 0; a < 20; ++a) {
            int self_s = this->scoreGetter(a, a);
            for (int b = 0; b < 20; ++b) {
                losses[a].push_back({self_s - this->scoreGetter(a, b), b});
            }
            std::sort(losses[a].begin(), losses[a].end());
        }
        init = true;
    }

    static std::vector<uint32_t> seen(3200000, 0);
    static uint32_t stamp = 0;
    if (++stamp == 0) {
        std::fill(seen.begin(), seen.end(), 0);
        stamp = 1;
    }

    Keys out;
    out.reserve(sequence.size() * (loss >= 5 ? 32 : 14));
    size_t st = 0;
    while (st <= sequence.size()) {
        size_t star = sequence.find('*', st);
        size_t en = (star == std::string::npos) ? sequence.size() : star;
        if (en >= st + 5) {
            for (size_t i = st; i + 5 <= en; ++i) {
                const auto& l0 = losses[AminoAcidsProcessing::mapCharToIndex(sequence[i])];
                const auto& l1 = losses[AminoAcidsProcessing::mapCharToIndex(sequence[i + 1])];
                const auto& l2 = losses[AminoAcidsProcessing::mapCharToIndex(sequence[i + 2])];
                const auto& l3 = losses[AminoAcidsProcessing::mapCharToIndex(sequence[i + 3])];
                const auto& l4 = losses[AminoAcidsProcessing::mapCharToIndex(sequence[i + 4])];
                for (const auto& [d0, b0] : l0) {
                    if (d0 > loss) break;
                    int r1 = loss - d0;
                    uint32_t k0 = static_cast<uint32_t>(b0) * 20u;
                    for (const auto& [d1, b1] : l1) {
                        if (d1 > r1) break;
                        int r2 = r1 - d1;
                        uint32_t k1 = (k0 + static_cast<uint32_t>(b1)) * 20u;
                        for (const auto& [d2, b2] : l2) {
                            if (d2 > r2) break;
                            int r3 = r2 - d2;
                            uint32_t k2 = (k1 + static_cast<uint32_t>(b2)) * 20u;
                            for (const auto& [d3, b3] : l3) {
                                if (d3 > r3) break;
                                int r4 = r3 - d3;
                                uint32_t k3 = (k2 + static_cast<uint32_t>(b3)) * 20u;
                                for (const auto& [d4, b4] : l4) {
                                    if (d4 > r4) break;
                                    uint32_t k = k3 + static_cast<uint32_t>(b4);
                                    if (seen[k] != stamp) {
                                        seen[k] = stamp;
                                        out.push_back(k);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if (star == std::string::npos) break;
        st = star + 1;
    }
    std::sort(out.begin(), out.end());
    return out;
}
