Keys Mutate::mutateSingleSequenceHashes(const std::string& sequence, int loss) {
    using namespace AminoAcidsProcessing;
    std::array<std::array<int, TOTAL_RESIDUES>, TOTAL_RESIDUES> costs;
    for (unsigned r = 0; r < TOTAL_RESIDUES; ++r) {
        const int diagonal = scoreGetter(r, r);
        for (unsigned i = 0; i < TOTAL_RESIDUES; ++i) {
            costs[r][i] = diagonal - sortedSubstitutionMatrix[r][i].second;
        }
    }

    constexpr unsigned universe = 20 * 20 * 20 * 20 * 20;
    constexpr unsigned suffixModulus = universe / 20;
    std::vector<uint64_t> seen(universe / 64);
    std::vector<uint64_t> expanded(universe / 64);
    Keys result;
    auto add = [&](Key key) {
        uint64_t bit = uint64_t{1} << (key % 64);
        if (!(expanded[key / 64] & bit)) {
            expanded[key / 64] |= bit;
            result.push_back(key);
        }
    };

    Key word = 0;
    unsigned length = 0;
    for (char residue : sequence) {
        if (residue == '*' || residue == '-') {
            word = 0;
            length = 0;
            continue;
        }
        word = (word % suffixModulus) * 20 + mapCharToIndex(residue);
        if (++length < 5) continue;
        const uint64_t bit = uint64_t{1} << (word % 64);
        if (seen[word / 64] & bit) continue;
        seen[word / 64] |= bit;
        add(word);

        std::array<unsigned, 5> digits;
        Key remaining = word;
        for (unsigned i = 5; i > 0; --i) {
            digits[i - 1] = remaining % 20;
            remaining /= 20;
        }
        std::array<int, 6> suffixMinimum{};
        for (unsigned i = 5; i > 0; --i) {
            suffixMinimum[i - 1] = suffixMinimum[i] + costs[digits[i - 1]][0];
        }
        auto expand = [&](auto&& self, unsigned pos, int budget, Key key) -> void {
            if (pos == 5) {
                add(key);
                return;
            }
            unsigned row = digits[pos];
            for (unsigned i = 0; i < TOTAL_RESIDUES; ++i) {
                int left = budget - costs[row][i];
                if (left < suffixMinimum[pos + 1]) break;
                auto digit = mapCharToIndex(sortedSubstitutionMatrix[row][i].first[0]);
                self(self, pos + 1, left, key * 20 + digit);
            }
        };
        expand(expand, 0, loss, 0);
    }
    if (result.size() >= 4096 && result.capacity() - result.size() > result.size() / 4)
        result.shrink_to_fit();
    return result;
}
