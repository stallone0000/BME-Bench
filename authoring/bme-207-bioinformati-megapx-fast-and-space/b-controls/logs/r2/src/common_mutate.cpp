// Independent Role B Control: exact expansion helper
Keys Mutate::mutateSingleSequenceHashes(const std::string& sequence, int loss) {
    static std::unordered_map<uint64_t, Keys> memo;
    Keys out;
    for (size_t i = 0; i + 5 <= sequence.size(); ++i) {
        std::string_view qm = std::string_view{sequence}.substr(i, 5);
        if (qm.find('*') != std::string_view::npos) continue;
        Key x = encode(qm);
        uint64_t ck = (static_cast<uint64_t>(static_cast<uint32_t>(loss)) << 24) | x;
        auto [it, ins] = memo.try_emplace(ck);
        if (ins) {
            std::string w(qm);
            auto res = scoring(qm, calculateQmerScore(w, w) - loss);
            for (const auto& [s, sc] : res.neighbors) it->second.push_back(encode(s));
            it->second.push_back(x);
            std::sort(it->second.begin(), it->second.end());
            it->second.erase(std::unique(it->second.begin(), it->second.end()), it->second.end());
        }
        out.insert(out.end(), it->second.begin(), it->second.end());
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}
