#ifndef CltLocalSearch_hpp
#define CltLocalSearch_hpp

#include <string>
#include <vector>
#include "MarginalTree.h"

class CltGenGenotypeMat;

struct CltSearchResult {
    std::string newick;
    double logLikelihood;
    std::string initialNewick;
};

CltSearchResult SearchCltTree(const CltGenGenotypeMat &genos, const std::string &initial,
                            bool njOnly, bool spr, bool reroot, int maxIters, int threads,
                            const std::vector<std::string> &names = {},
                            const std::string &callsPath = {});

class CltFastSPRLocalSearchLoop {
public:
    CltFastSPRLocalSearchLoop(const CltGenGenotypeMat &genos, const std::string &initial);
    double FindOpt(std::string &tree);
    void SetNumThreads(int t) { numThreads = t; }
    void SetHeuristicMode(bool, double, int) {}
    void SetVerbose(bool) {}
    void SetMaxNumIters(int iters) { maxIters = iters; }

private:
    const CltGenGenotypeMat &genosInput;
    std::string strTreeInit;
    int maxIters = 1000;
    int numThreads = 1;
};

class CltFastNNILocalSearch {
public:
    CltFastNNILocalSearch(const CltGenGenotypeMat &genos, const std::string &initial, int threads);
    double CalcCurrMaxProb(std::string &tree) const;
    void SetNumThreads(int t) { numThreads = t; }

private:
    const CltGenGenotypeMat &genosInput;
    std::string strTreeInit;
    int numThreads;
};

class CltFastRerootLocalSearch {
public:
    CltFastRerootLocalSearch(const CltGenGenotypeMat &genos, const std::string &initial, int threads);
    void SetNumThreads(int t) { numThreads = t; }
    void SetInitTree(const MarginalTree &tree);
    double CalcCurrMaxProb() const;
    void GetCurrTree(MarginalTree &tree) const;
    double GetOptSubtreeReroot(int &target, int &root);
    int GetNumSites() const;
    int GetNumCells() const;

private:
    const CltGenGenotypeMat &genosInput;
    MarginalTree mtree;
    int numThreads;
};

#endif
