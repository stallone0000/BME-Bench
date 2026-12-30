#ifndef CltLocalSearch_hpp
#define CltLocalSearch_hpp

#include <vector>
#include <map>
#include <set>
#include <string>
#include "Utils4.h"
#include "MarginalTree.h"
#include "CltPerfPhyUtils.hpp"

class CltPerfPhyGuideTree;
class CltGenGenotypeMat;
class CltPerfPhyProbOnTree;

// **************************************************************
// Rooted-SPR local search loop (starter stub; falls back to NNI)

class CltFastSPRLocalSearchLoop
{
public:
    CltFastSPRLocalSearchLoop(const CltGenGenotypeMat &genosInputIn, const std::string &strTreeInitIn);
    double FindOpt(std::string &strTreeOpt);
    void SetNumThreads(int t) { numThreads = t; }
    void SetHeuristicMode(bool f, double frac, int t) { fHeu = f; heuFracSPR = frac; thresSPRDrop = t; }
    void SetVerbose(bool f) { fVerbose = f; }
    void SetMaxNumIters(int iters) { maxIters = iters; }

private:
    const CltGenGenotypeMat &genosInput;
    const std::string &strTreeInit;
    MarginalTree mtreeOpt;
    double minProbInc;
    int maxIters;
    int numThreads;
    bool fHeu;
    double heuFracSPR;
    int thresSPRDrop;
    bool fVerbose;
};

// **************************************************************
// Fast NNI local search (provided baseline)

class CltFastNNILocalSearch
{
public:
    CltFastNNILocalSearch(const CltGenGenotypeMat &genosInputIn, const std::string &treeInitIn, int nt);
    double CalcCurrMaxProb(std::string &strNNIBestTree) const;
    void SetNumThreads(int n) { numThreads = n; }

private:
    double CalcCurrMaxProbMT(std::string &strNNIBestTree) const;
    void Init();
    void InitMT();
    int GetNumSites() const;
    int GetNumCells() const;
    int GetNumNodesInTree() const;

    const CltGenGenotypeMat &genosInput;
    MarginalTree mtree;
    int numThreads;
    std::vector<std::vector<double> > tblQ;
    std::vector<std::vector<double> > tblM0;
    std::vector<std::vector<double> > tblM1;
};

// **************************************************************
// Fast subtree re-rooting local search (starter stub)

class CltFastRerootLocalSearch
{
public:
    CltFastRerootLocalSearch(const CltGenGenotypeMat &genosInputIn, const std::string &strTreeInitIn, int nt);
    void SetNumThreads(int t) { numThreads = t; }
    void SetInitTree(const MarginalTree &mtreeInit);
    double CalcCurrMaxProb() const;
    void GetCurrTree(MarginalTree &treeOut) const;
    double GetOptSubtreeReroot(int &nodeSTRootNew, int &nodeST);
    int GetNumSites() const;
    int GetNumCells() const;

private:
    const CltGenGenotypeMat &genosInput;
    const std::string &strTreeInit;
    MarginalTree mtree;
    int numThreads;
};

#endif /* CltLocalSearch_hpp */
