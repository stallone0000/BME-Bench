//
//  CltPerfPhyImp.hpp
//  
//
//
//

#ifndef CltPerfPhyImp_hpp
#define CltPerfPhyImp_hpp

#include <set>
#include <vector>
#include <map>
#include "CltPerfPhyUtils.hpp"
#include "CltGenotype.hpp"
#include "TreeBuilder.h"
#include "UtilsNumerical.h"

class PhyloDistance;
class MarginalTree;

// *************************************************************************************
// Utiltiies

void OutputMutationTree( const char *filenameMT, const string &strMutTree, bool fLabel );


// *************************************************************************************
// Build phylogeny by tree search

class CltPerfPhyProbOnTree;

class CltPerfPhyMLE
{
public:
    CltPerfPhyMLE(CltGenGenotypeMat &genos, const std::string *pNJTree = NULL);
    double Infer( std::set< std::pair<std::pair<int,int>, int> > * plistChangedPlaces = NULL, std::string *pstrTreeNW = NULL );
    double InferFastNNI( std::set< std::pair<std::pair<int,int>, int> > * plistChangedPlaces = NULL, std::string *pstrTreeNW = NULL, map<pair<int,int>, set<int> > *pmapChangedPosHistory = NULL );
    double InferFastSPR( const std::string &treeInit, std::set< std::pair<std::pair<int,int>, int> > * plistChangedPlaces = NULL, std::string *pstrTreeNW = NULL, map<pair<int,int>, set<int> > *pmapChangedPosHistory = NULL );
    double InferFastSPRInitTrees( const std::vector<std::string> &listInitTreesMLE, std::set< std::pair<std::pair<int,int>, int> > * plistChangedPlaces = NULL, std::string *pstrTreeNW = NULL );
    double InferReroot( const string &strTreeInit, std::set< std::pair<std::pair<int,int>, int> > * plistChangedPlaces = NULL, std::string *pstrTreeNW = NULL );
    void SetVerbose(bool f) { fVerbose = f; }
    void SetBrOpt(bool f) { fOptBrLen = f; }
    void SetOutput(bool f) { fOutput = f; }
    void SetPPOut(bool f) { fOutputPPWithEdgeLabels = f; }
    void SetPPOutLabel(bool f) { fOutputLabel = f; }
    void SetSPR(bool f) { fSPR = f; }
    //void SetHeuSPRNum(int n) { maxHeuSPRNum = n; }
    void SetExactSPR(bool f) { fExactSPR = f; }
    void SetReroot(bool f) { fReroot = f; }
    void SetSPRSrcFrac(double f, int t) { fracSPRSrc = f; thresSPRDropStop = t; }
    void SetIterateMode(bool f) { fIterate = f; }
    void SetNumThreads(int n) { numThreads = n; }
    void SetCellNames( const std::vector<std::string> &listCellNamesIn ) { listCellNames=listCellNamesIn; }
    void SetSiteNames( const std::vector<std::string> &listSiteNamesIn ) { listSiteNames=listSiteNamesIn; }
    void SetMutTreeFileName(const std::string &strMutTreeFileNameIn) { this->strMutTreeFileName = strMutTreeFileNameIn; }
    void SetInitTrees(const std::vector<std::string> &listTreesIn) { this->listInitTrees = listTreesIn; }
    static void GetNgbrTreesFrom(int numHaps, const std::string &strTree, std::set<std::string> &setNgbrTrees );
    static void GetNgbrTreesFromSPR(int numHaps, const std::string &strTree, std::set<std::string> &setNgbrTrees );
    static std::string RemapLeafLbls(int numHaps, const std::string &strTree, const std::map<int,int> &mapLabels );
    
private:
    void Init();
    std::string ConsTreeFromSetClusters( const std::set<CltPerfPhyCluster> &setClusters ) const;
    void FindChangedGenos( int site, const std::pair<CltPerfPhyCluster,CltPerfPhyCluster> &clusToAdd, std::set< std::pair<std::pair<int,int>, int> > & listChangedPlaces ) const;
    static std::string RemapLeafLbls(int numHaps, const std::string &strTree0Based, const vector<int> &listLblsOld );
    double ScoreTree(const string &strTree, std::vector<std::pair<CltPerfPhyCluster,CltPerfPhyCluster> > &listChangedCluster) const;
    double ScoreTreeMT(const string &strTree, std::vector<std::pair<CltPerfPhyCluster,CltPerfPhyCluster> > &listChangedCluster) const;
    double ScoreTreeWithSite(CltPerfPhyProbOnTree &probTree, MarginalTree &tree, int site, CltPerfPhyCluster &clusChanged1, CltPerfPhyCluster &clusChanged2) const;
    double CalcMaxProbUpperBound() const;
    double OptBranchLens( const std::string &strTree, std::string &strTreeBrOpt );
    double CalcChangedGenosProb(const std::set< std::pair<std::pair<int,int>, int> > & listChangedPlaces) const;
    std::string ConvCellTreeStr(const std::string &strTree) const;
    std::string ConvMutTreeStr(const std::string &strTree) const;
    double FastFindBestNNITreeFrom(const string &strTreeFrom, string &strBestNNITree);
    double FastFindBestRerootTreeFrom(const string &strTreeFrom, string &strBestNNITree);
    void CollectUncertainGenosFrom( const std::map<std::pair<int,int>, std::set<int> > &mapChangedPlacesHist, std::set<std::pair<int,int> > &setUncertainPos ) const;
    
    CltGenGenotypeMat &genosInput;
    std::vector<CltPerfPhyCluster> listClusMutsInputHetero;
    std::vector<CltPerfPhyCluster> listClusMutsInputHomo;
    std::vector<int> listInputColMulti;
    CltPerfPhyGuideTree treeGuide;
    bool fVerbose;
    bool fOptBrLen;
    bool fOutput;
    bool fOutputPPWithEdgeLabels;
    bool fOutputLabel;
    bool fSPR;
    bool fExactSPR;
    bool fReroot;
    double fracSPRSrc;
    int thresSPRDropStop;
    bool fIterate;      // if on, would run it again during search
    //int maxHeuSPRNum;
    int numThreads;
    std::string strNJTree;
    std::vector<double> listSitePriorScore;
    std::vector<std::string> listCellNames;
    std::vector<std::string> listSiteNames;
    std::string strMutTreeFileName;
    std::vector<std::string> listInitTrees;
};

// *************************************************************************************
// Build phylogeny by tree search with branch length

class CltFullPerfPhyMLE : public NumericalAlgoUtils
{
public:
    CltFullPerfPhyMLE(CltGenGenotypeMat &genos);
    void Infer();
    void SetVerbose(bool f) { fVerbose = f; }
    virtual double EvaluateAt(double pt, void *pParam);
    double OptBranchLens(MarginalTree &tree);
    
private:
    void Init();
    double CalcLikelihoodOf(MarginalTree &tree) const;
    double CalcLikelihoodOf(CltPerfPhyProbOnTree &sppp, int site, MarginalTree &tree, double totEdgeLen, const std::vector<std::set<int> > &listClades) const;
    std::string ConsTreeFromSetClusters( const std::set<CltPerfPhyCluster> &setClusters ) const;
    
    CltGenGenotypeMat &genosInput;
    //std::vector<CltPerfPhyCluster> listClusMutsInput;
    std::vector<CltPerfPhyCluster> listClusMutsInputHetero;
    std::vector<CltPerfPhyCluster> listClusMutsInputHomo;
    std::vector<int> listInputColMulti;
    CltPerfPhyGuideTree treeGuide;
    bool fVerbose;
    std::vector<std::map<std::set<int>, double> > cacheProbMutClades;
    MarginalTree *pMargTreeOptBrLen;
    int brOptIndex;
};

// *************************************************************************************
// Tree probability

class CltPerfPhyProbOnTree
{
public:
    CltPerfPhyProbOnTree( CltGenGenotypeMat &genos, MarginalTree &mtreeIn );
    double CalcProbMaxForSite(int site, CltPerfPhyCluster &clusChangedMut, CltPerfPhyCluster &clusChangedHomoMut) const;
    void PrepareProbMaxQ(std::vector< std::vector<double> > &listProbsSite, std::vector<double> &probPre ) const;
    double CalcProbMaxForSiteForTree(int site, MarginalTree &treeEval);
    void PrepareProbMaxQ( );
    double CalcProbForSite(int site, double totEdgeLen, const std::vector<std::set<int> > &listClades) const;
    
private:
    void Init();
    double CalcProbMaxForSiteHap(int site, CltPerfPhyCluster &clusChanged) const;
    double CalcProbMaxForSiteGeno(int site, CltPerfPhyCluster &clusChangedHetero, CltPerfPhyCluster &clusChangedHomo) const;
    double CalcProbForSiteHap(int site, double totEdgeLen, const std::vector<std::set<int> > &listClades) const;
    double CalcProbForSiteGeno(int site, double totEdgeLen, const std::vector<std::set<int> > &listClades) const;
    
    CltGenGenotypeMat &genosInput;
    CltHaplotypeMat genosInputHap;
    MarginalTree &mtree;
    std::vector<double> listSitePriorScore;
    std::vector< std::vector<double> > listProbsSiteRepetitive;
    std::vector<double> listSiteMaxProbLeaf;
};



#endif /* CltPerfPhyImp_hpp */
