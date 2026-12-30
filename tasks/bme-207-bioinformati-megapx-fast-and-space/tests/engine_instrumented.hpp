#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>

using Key = uint32_t;
using Keys = std::vector<Key>;
using Bins = std::vector<Keys>;

namespace AminoAcidsProcessing
{
    const unsigned short int TOTAL_RESIDUES = 20;

    const char INDEX_TO_AMINO_ACID[TOTAL_RESIDUES] = {
        'A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L',
        'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y'
    };

    char convertIndexToAminoAcid(unsigned i)
    {
    if (i >= AminoAcidsProcessing::TOTAL_RESIDUES)   return 'X';
    return AminoAcidsProcessing::INDEX_TO_AMINO_ACID[i];}

    const unsigned CHAR_TO_INT[256] =
  { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 0, 8, 9, 10, 11, 0,

    12, 13, 14, 15, 16, 0, 17, 18, 0, 19, 0, 0, 0, 0, 0, 0,

    0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 0, 8, 9, 10, 11, 0,

    12, 13, 14, 15, 16, 0, 17, 18, 0, 19, 0, 0, 0, 0, 0, 0,

    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };

    unsigned mapCharToIndex(char aminoAcid)
{
    return CHAR_TO_INT[static_cast<unsigned>(aminoAcid)];
}

}
std::vector<std::string> qMerizeSequence(const std::string& sequence, int qMerSize) {

    std::vector<std::string> substrings;
    for (size_t i = 0; i + qMerSize <= sequence.size(); ++i) {
        substrings.push_back(sequence.substr(i, qMerSize));
    }

    return substrings;
}
struct PairHash {
    template <class T1, class T2>
    std::size_t operator()(const std::pair<T1, T2>& stdPairCPlusPlus_11) const {

        auto h1 = std::hash<T1>{}(stdPairCPlusPlus_11.first);
        auto h2 = std::hash<T2>{}(stdPairCPlusPlus_11.second);
        return h1 ^ (h2 << 1);
    }
};
struct MatrixSearchResults
{
  std::string qMer;
  std::vector< std::pair <std::string, int> > neighbors;
};
class Mutate {
    std::unordered_map<std::pair<int,int>, int, PairHash> substitutionMatrix;
    std::vector<std::vector<std::pair<std::string, int>>> sortedSubstitutionMatrix;
    void loadMatrix(const std::string&);
    void processMatrix(const std::string&);
    void scoreSetter(int&, int&, int);
    bool compareAminoAcids(const std::pair<std::string,int>&, const std::pair<std::string,int>&);
public:
    explicit Mutate(const std::string& path) { processMatrix(path); }
    int scoreGetter(int,int);
    int calculateQmerScore(const std::string&, const std::string&);
    MatrixSearchResults scoring(const std::string_view&, int);
    Keys mutateSingleSequenceHashes(const std::string&, int);
};
bool Mutate::compareAminoAcids(const std::pair<std::string, int>& aa_1, const std::pair<std::string, int>& aa_2){

    return aa_1.second > aa_2.second;
}

void Mutate::loadMatrix(const std::string& matrixFilePath){

    std::ifstream matrixFile(matrixFilePath);
    if (!matrixFile.good())  throw std::runtime_error("[ERROR] Failed to open matrix file.");

        std::string column;
        std::vector<char> aminoAcid;
        bool knownAminoAcid = false;

        while (std::getline(matrixFile, column)) {
            if (!column.empty()) {
                std::istringstream iss(column);
                char aminoAcidTemp;
                if (!knownAminoAcid) {
                    while (iss >> aminoAcidTemp) {
                        aminoAcid.push_back(aminoAcidTemp);
                    }
                    knownAminoAcid = true;
                } else {
                    char rowAminoAcid;
                    iss >> rowAminoAcid;
                    for (char columnAminoAcid : aminoAcid) {
                        int aaScore;
                        iss >> aaScore;
                        int aa_1 = AminoAcidsProcessing::mapCharToIndex(rowAminoAcid);
                        int aa_2 = AminoAcidsProcessing::mapCharToIndex(columnAminoAcid);
                        this->scoreSetter(aa_1, aa_2, aaScore);

                    }
                }
            }
        }

        matrixFile.close();

    }

void Mutate::processMatrix(const std::string& matrixFilePath){

    loadMatrix(matrixFilePath);

    this->sortedSubstitutionMatrix.resize(AminoAcidsProcessing::TOTAL_RESIDUES);

    for (unsigned short int i = 0; i < AminoAcidsProcessing::TOTAL_RESIDUES; i++){

        for (unsigned short int j = 0; j < AminoAcidsProcessing::TOTAL_RESIDUES; j++){

            std::pair<std::string, int> rowHolder
            {};
            rowHolder.first.push_back(AminoAcidsProcessing::convertIndexToAminoAcid(j));
            rowHolder.second = this->scoreGetter(i, j);
            this->sortedSubstitutionMatrix[i].push_back(rowHolder);
        }
    }

    for (unsigned short int i = 0; i < AminoAcidsProcessing::TOTAL_RESIDUES; i++){

        std::sort(this->sortedSubstitutionMatrix[i].begin(), this->sortedSubstitutionMatrix[i].end(),
          [this](const std::pair<std::string, int>& a, const std::pair<std::string, int>& b) {
              return this->compareAminoAcids(a, b);
          });
    }

}

void Mutate::scoreSetter(int& aa_1, int& aa_2, int score){
    this->substitutionMatrix[std::make_pair(aa_1, aa_2)] = score;
    this->substitutionMatrix[std::make_pair(aa_2, aa_1)] = score;
}

int Mutate::scoreGetter(int aa_1, int aa_2){
    return (this->substitutionMatrix.find(std::make_pair(aa_1, aa_2)) != this->substitutionMatrix.end()) ?
           this->substitutionMatrix.find(std::make_pair(aa_1, aa_2))->second : 0;
}

int Mutate::calculateQmerScore(const std::string &qMer, const std::string &neighbor)
{
    int score {0};
    for(size_t i = 0; i < qMer.size(); i++)
    {
        score += this->scoreGetter(AminoAcidsProcessing::mapCharToIndex(qMer[i]), AminoAcidsProcessing::mapCharToIndex(neighbor[i]));

    }

    return score;
}
MatrixSearchResults Mutate::scoring(const std::string_view& qMer, int minScore){

    MatrixSearchResults neighboringResults;

    unsigned indexFirstAA = AminoAcidsProcessing::mapCharToIndex(qMer[0]);
    if (qMer.size() == 1){

        for (unsigned short int i = 0; i < AminoAcidsProcessing::TOTAL_RESIDUES; i++){

            int score = this->sortedSubstitutionMatrix[indexFirstAA][i].second;
            if(score >= minScore){
                neighboringResults.neighbors.emplace_back(this->sortedSubstitutionMatrix[indexFirstAA][i]);
            }
            else{

                break;
            }
        }
    }

    else{

        for (unsigned short int i = 0; i < AminoAcidsProcessing::TOTAL_RESIDUES; i++){

            int score = this->sortedSubstitutionMatrix[indexFirstAA][i].second;

            std::string qMerHolder
            {qMer};
            qMerHolder.erase(0,1);

            int newScore = minScore - score;
            MatrixSearchResults recursionCall = this->scoring(qMerHolder, newScore);

            unsigned recursionOutputSize = recursionCall.neighbors.size();
            if (recursionOutputSize > 0){

                for (unsigned j = 0; j<(recursionOutputSize); ++j){
                    const auto neighbors = this->sortedSubstitutionMatrix[indexFirstAA][i].first + recursionCall.neighbors[j].first;
                    auto scores = score + recursionCall.neighbors[j].second;
                    neighboringResults.neighbors.emplace_back(std::make_pair(neighbors,scores));
                }
            }
            else{

                break;
            }
        }

    }

    return neighboringResults;
}

Key encode(std::string_view word) {
    Key x=0;
    for (char c:word) x=20*x+AminoAcidsProcessing::mapCharToIndex(c);
    return x;
}

struct Lane { Keys labels, words; };
struct Panel {
    uint32_t rows, hashes;
    std::vector<Lane> lanes;
};
using Layout = std::vector<Panel>;
struct Query { uint32_t percent; Keys words; };
std::vector<Query> readQueries(std::istream& in) {
    size_t q;
    if (!(in >> q)) throw std::runtime_error("missing queries");
    std::vector<Query> queries(q);
    for (auto& x:queries) {
        std::string s;
        in >> x.percent >> s;
        for (auto& w:qMerizeSequence(s,5)) x.words.push_back(encode(w));
    }
    if (!in) throw std::runtime_error("query");
    return queries;
}

struct Filter {
    std::vector<uint64_t> data;
    uint32_t h;
    Filter(const Panel& p):data(p.rows),h(p.hashes){}
    size_t row(Key x, unsigned i) const {
        uint64_t v=x+0x9e3779b97f4a7c15ULL*(1+i);
        v=(v^(v>>30))*0xbf58476d1ce4e5b9ULL;
        v=(v^(v>>27))*0x94d049bb133111ebULL;
        return (v^(v>>31))%data.size();
    }
    void emplace(Key x, unsigned j) {
        for(unsigned i=0;i<h;i++) data[row(x,i)] |= 1ULL<<j;
    }
    uint64_t probe(Key x) const {
        uint64_t bits=~0ULL;
        for(unsigned i=0;i<h;i++) bits &= data[row(x,i)];
        return bits;
    }
};

namespace VerifierHooks {
    inline std::vector<Panel> build_calls;
    inline std::function<void(Filter&, const Panel&, size_t)> inject_hook;
    inline void reset() {
        build_calls.clear();
        inject_hook = nullptr;
    }
}

struct HIBF {
    std::array<Bins,3> sources;
    unsigned refresh=0;
    // Release cohorts for the two mutable feeds. Default cohort is 0.
    std::array<std::array<unsigned,512>,3> cohort{};
    unsigned revision=0;
    std::array<Layout,4> cache; // optional persistent storage
    Layout previous;
    std::array<Layout,3> saved; // optional persistent workspace for the implementation
    Filter buildSingleIBF(const Panel& p) {
        size_t idx = VerifierHooks::build_calls.size();
        VerifierHooks::build_calls.push_back(p);
        Filter ibf(p);
        uint64_t userBinID = 0;
        for (const auto& userBin : p.lanes){
            for (const auto& hashValue : userBin.words){
                ibf.emplace(hashValue, userBinID);
            }
            userBinID += 1;
        }
        if (VerifierHooks::inject_hook) {
            VerifierHooks::inject_hook(ibf, p, idx);
        }
        return ibf;
    }
    Layout partition(const Bins&);
    void multiIndexing(const Bins&, const Layout&, const std::vector<Query>&);
};

void put32(uint32_t x) {
    std::cout.write(reinterpret_cast<const char*>(&x),4);
}
void writeLayout(const Layout& layout) {
    put32(layout.size());
    for(auto& p:layout) {
        put32(p.rows); put32(p.hashes); put32(p.lanes.size());
        for(auto& l:p.lanes) {
            for(auto* xs:{&l.labels,&l.words}) {
                put32(xs->size());
                for(Key x:*xs) put32(x);
            }
        }
    }
}
