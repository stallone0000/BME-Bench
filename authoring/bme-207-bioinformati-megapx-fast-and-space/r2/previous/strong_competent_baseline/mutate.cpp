Keys Mutate::mutateSingleSequenceHashes(const std::string& sequence,int loss) {
    static std::unordered_map<Key,Keys> cache;
    Keys userBin;
    for(size_t i=0;i+5<=sequence.size();i++){
        const std::string_view qMer=std::string_view{sequence}.substr(i,5);
        if(qMer.find('*')!=std::string_view::npos) continue;
        Key x=encode(qMer);
        auto [entry,fresh]=cache.try_emplace(x+3200000u*(loss-4));
        if(fresh){
            std::string w(qMer);
            auto neighbors=scoring(qMer,calculateQmerScore(w,w)-loss);
            for(auto& [s,v]:neighbors.neighbors)
                entry->second.push_back(encode(s));
            entry->second.push_back(x);
        }
        auto& words=entry->second;
        userBin.insert(userBin.end(),words.begin(),words.end());
    }
    std::sort(userBin.begin(),userBin.end());
    userBin.erase(std::unique(userBin.begin(),userBin.end()),userBin.end());
    return userBin;
}
