namespace {
constexpr Key wordCount = 20 * 20 * 20 * 20 * 20;
constexpr Key wordPrefix = wordCount / 20;
}

Keys Mutate::mutateSingleSequenceHashes(const std::string& sequence, int loss) {
    struct Choice {
        Key digit;
        int loss;
    };
    std::array<std::vector<Choice>, 20> choices;
    for (unsigned digit = 0; digit < choices.size(); ++digit) {
        const int self = scoreGetter(digit, digit);
        for (const auto& [residue, score] : sortedSubstitutionMatrix[digit]) {
            if (self - score > loss) break;
            choices[digit].push_back({
                AminoAcidsProcessing::mapCharToIndex(residue.front()), self - score
            });
        }
    }

    // The diagonal is the maximum of each row in the supplied score table.
    // A branch can therefore stop as soon as it spends more than the budget.
    constexpr uint8_t expanded = 1;
    constexpr uint8_t enumerated = 2;
    std::vector<uint8_t> state(wordCount);
    Keys result;
    auto expand = [&](auto&& visit, const std::array<Key, 5>& digits,
                      unsigned position, Key key, int remaining) -> void {
        if (position == digits.size()) {
            if (!(state[key] & expanded)) {
                state[key] |= expanded;
                result.push_back(key);
            }
            return;
        }
        for (const Choice& choice : choices[digits[position]]) {
            if (choice.loss > remaining) break;
            visit(visit, digits, position + 1, 20 * key + choice.digit,
                  remaining - choice.loss);
        }
    };

    Key word = 0;
    unsigned length = 0;
    for (char residue : sequence) {
        if (residue == '*') {
            word = 0;
            length = 0;
            continue;
        }
        word = 20 * (word % wordPrefix) + AminoAcidsProcessing::mapCharToIndex(residue);
        if (++length < 5 || (state[word] & enumerated)) continue;
        state[word] |= enumerated;
        std::array<Key, 5> digits;
        Key suffix = word;
        for (auto digit = digits.rbegin(); digit != digits.rend(); ++digit) {
            *digit = suffix % 20;
            suffix /= 20;
        }
        expand(expand, digits, 0, 0, loss);
    }
    std::sort(result.begin(), result.end());
    return result;
}
