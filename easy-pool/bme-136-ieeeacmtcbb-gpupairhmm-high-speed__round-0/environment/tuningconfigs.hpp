// Modified extract: fixed layout and panel planning interface. Apache-2.0.
template<int blocksize_, int groupsize_, int numItems_>
struct AlignmentThreadLayout{
    static constexpr int blocksize = blocksize_;
    static constexpr int groupsize = groupsize_;
    static constexpr int numItems = numItems_;
    static constexpr int tileSize = groupsize * numItems;
    static constexpr int groupsPerBlock = blocksize / groupsize;
};

template<int blocksize_, int groupsize_, int numItems_>
struct PairHMMKernelConfig{
    using AlignmentThreadLayout = AlignmentThreadLayout<blocksize_, groupsize_, numItems_>;

    static constexpr int blocksize = AlignmentThreadLayout::blocksize;
    static constexpr int groupsize = AlignmentThreadLayout::groupsize;
    static constexpr int numItems = AlignmentThreadLayout::numItems;
    static constexpr int tileSize = AlignmentThreadLayout::tileSize;
    static constexpr int groupsPerBlock = AlignmentThreadLayout::groupsPerBlock;
};

using Layout = PairHMMKernelConfig<32,32,4>;

// BEGIN EDIT
std::vector<int> partition(const std::vector<std::string>& panel){
    std::vector<int> cuts;
    for(auto& h:panel) cuts.push_back(h.size()/2);
    return cuts;
}
// END EDIT
