// Port the expansion to the batch score convention and bounded local storage.
Keys Mutate::mutateSingleSequenceHashes(const std::string& sequence, int loss) {
    Keys userBin;
    for(size_t i=0;i+5<=sequence.size();i++) {
        const std::string_view qMer = std::string_view{sequence}.substr(i,5);
        if (qMer.find('*') != std::string_view::npos) continue;
        // TODO include all admissible neighbors.
        userBin.push_back(encode(qMer));
    }
    std::sort(userBin.begin(), userBin.end());
    auto uniqueValues=std::unique(userBin.begin(),userBin.end());
    userBin.erase(uniqueValues,userBin.end());
    return userBin;
}
