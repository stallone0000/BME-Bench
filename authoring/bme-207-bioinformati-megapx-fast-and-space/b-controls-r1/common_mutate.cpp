// Fast exact branch-and-bound BLOSUM neighborhood expansion (used by Controls 2, 3, 5)
Keys Mutate::mutateSingleSequenceHashes(const std::string& sequence, int loss) {
    struct LossEntry { int d; uint32_t aa; };
    std::array<std::vector<LossEntry>, 20> tbl;
    for (int a = 0; a < 20; ++a) {
        int self_s = scoreGetter(a, a);
        tbl[a].reserve(20);
        for (int b = 0; b < 20; ++b) {
            int dl = self_s - scoreGetter(a, b);
            if (dl <= loss) tbl[a].push_back({dl, static_cast<uint32_t>(b)});
        }
        std::sort(tbl[a].begin(), tbl[a].end(),
                  [](const LossEntry& x, const LossEntry& y) { return x.d < y.d; });
    }

    Keys out;
    out.reserve(sequence.size() * 8);
    size_t st = 0;
    while (st <= sequence.size()) {
        size_t star = sequence.find('*', st);
        size_t en = (star == std::string::npos) ? sequence.size() : star;
        if (en >= st + 5) {
            for (size_t i = st; i + 5 <= en; ++i) {
                const auto& l0 = tbl[AminoAcidsProcessing::mapCharToIndex(sequence[i + 0])];
                const auto& l1 = tbl[AminoAcidsProcessing::mapCharToIndex(sequence[i + 1])];
                const auto& l2 = tbl[AminoAcidsProcessing::mapCharToIndex(sequence[i + 2])];
                const auto& l3 = tbl[AminoAcidsProcessing::mapCharToIndex(sequence[i + 3])];
                const auto& l4 = tbl[AminoAcidsProcessing::mapCharToIndex(sequence[i + 4])];
                for (const auto& e0 : l0) {
                    int r1 = loss - e0.d;
                    if (r1 < 0) break;
                    uint32_t k0 = e0.aa * 20u;
                    for (const auto& e1 : l1) {
                        int r2 = r1 - e1.d;
                        if (r2 < 0) break;
                        uint32_t k1 = (k0 + e1.aa) * 20u;
                        for (const auto& e2 : l2) {
                            int r3 = r2 - e2.d;
                            if (r3 < 0) break;
                            uint32_t k2 = (k1 + e2.aa) * 20u;
                            for (const auto& e3 : l3) {
                                int r4 = r3 - e3.d;
                                if (r4 < 0) break;
                                uint32_t k3 = (k2 + e3.aa) * 20u;
                                for (const auto& e4 : l4) {
                                    if (e4.d > r4) break;
                                    out.push_back(k3 + e4.aa);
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
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}
