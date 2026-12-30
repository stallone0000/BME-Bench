#!/usr/bin/env bash
set -euo pipefail

cd /workspace

# 1. Implement fast O(m n^2) rooted-SPR + branch-and-bound + fixed ancestral SPR + subtree re-rooting in C++
cat << 'EOF_LS_HPP' > /workspace/src/CltLocalSearch.hpp
//
//  CltLocalSearch.hpp
//  
//
//  For fast local search of MLE
//  For the moment, only support haploid version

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

// **************************************************************
// Fast rSPR local search

class CltFastSPRLocalSearch
{
public:
    CltFastSPRLocalSearch(const CltGenGenotypeMat &genosInputIn, //const CltPerfPhyGuideTree &treeGuideIn,
                            const string &strTreeInit, int nt);
    void SetNumThreads(int t) { numThreads = t; }
    void SetHeuristicMode(bool f, double frac, int t) { fHeu = f; fracHeuSPRSrc = frac; thresSPRDropStop = t; }
    void SetInitTree(const MarginalTree &mtreeInit);
    double CalcCurrMaxProb() const;
    void GetCurrTree(MarginalTree &treeOut) const;
    double GetOpt1SPRMove3(int &nodeSPRSrc, int &nodeSPRDest, int &nodeLCA, std::vector<std::pair<int,double> > *pMapSPRVal );
    
    // find best SPR moves that are ancestral to pruned subtree
    double GetOpt1SPRMove3Ances( int &nodeSPRSrc, int &nodeSPRAncDest, std::vector<std::pair<int,double> > &listSPRValAnc );
    double GetOpt1SPRMove3AncesMT(int &nodeSPRSrc, int &nodeLCADest,  std::vector<std::pair<int,double> > &listSPRValAnc );
    
    double GetOptSubtreeReroot( int &nodeSTRootNew, int &nodeST );
    int GetNumSites() const;
    int GetNumCells() const;
    double GetCurrMaxProb() const { return this->logProbCurr; }
    void SetCurrMaxProb(double p) { this->logProbCurr = p; }
    double GetSumLogAllele0Prob() const { return this->sumLogprobAllele0; }
    
    // not really interface functions but for multithreading code...
    double CalcMaxQForSPR(int site, int noder, int nodeu, int nodew, int nodev, /*int nodev1,*/ int nodewAnces, int nodevAnces, /*int nodev1Ances,*/ int nodevp, int nodevpAnces, int nodeuAnces) const;
    double CalcMaxQForReroot(int site, int node, int nodeSub, vector<vector<map<int,double> > > & tblM4) const;
    double GetQVal(int site, int node) const { return this->tblQ[site][node]; }
    double GetM0Val(int site, int node) const { return this->tblM0[site][node]; }
    bool IsNodeAncestralTo(int node1, int node2) const;
    int GetNumNodesInTree() const;
    int GetAncesIndex(int nodeDesc, int nodeAnces) const;
    double CalcMaxQPruneSite(int site, int noder, int nodeu) const;
    bool FastEvalSTForSPR(const std::set<int> &setTaxaST, double probMaxCurr ) const;
    double GetOpt1SPRMove3OnePruneST( int nodeuPrune, int &nodeSPRDest, int &nodeLCA );
    double GetOpt1SPRMove3OnePruneSTAnc( int nodeuPrune, int &nodeLCARegraft );
    
private:
    void Init();
    void InitM0Tbl();
    void InitM0TblMT();
    void InitM1Tbl();
    void InitM2Tbl();
    std::string ConsTreeFromSetClusters( const std::set<CltPerfPhyCluster> &setClusters ) const;
    int GetNumAncesForNode(int node) const { return mapListAnces[node].size(); }
    bool QuickCheckSPRSrc(int noder, int nodeu, int noderChildOtherSide, double maxQRootCur ) const;
    bool QuickCheckSPRHeu(int noder, int nodeChild, int noderChildOtherSide, double maxQRootCur) const;
    double CalcMaxQPrune(int noder, int nodeu, int noderChildOtherSide) const;
    double CalcMaxQPruneHeu(int noder, int nodeChild, int noderChildOtherSide) const;
    double CalcMaxQCurr() const;
    
    // bounding approach
    void PreCalcQBoundForST();
    // bounding the max Q when pruning the subtree rooted at nodeu into a subtree that is rooted at the other child of noder for a site
    double CalcMaxQBoundPrunedST(int site, int nodeu, int noder, int noderPreIndex, int noderSideST, int rootIndex) const;
    // bounding the max Q when pruning the subtree rooted at nodeu into a subtree that is rooted at the other side of noder for a site
    double CalcMaxQBoundPrunedSTGen(int site, int nodeu, int noder, int noderPreIndex, int nodew, int rootIndexu, int nodeAncIndexw) const;
    // estimate qbound for a SPR from an ST into another ST
    double EstQBoundForSPR(int nodeu, int noder, int nodew) const;
    // calc max Q value for a SPR
    double CalcMaxQForSPRImp(int nodeu, int noder, int nodew) const;
    // calc max Q for a SPR where subtree is pruned to be as sibling of an ancestral node (a special case of SPR)
    double CalcMaxQForSPRAncesImp(int nodeu, int noder) const;
    // Recursively search for better SPR within a target tree to regraft
    double FindBestRegraft(int nodeu, int noder, int nodew, double qMaxCur, int &nodeSTRegraftOpt);
    // non-recursive version of FindBestRegraft
    double FindBestRegraftNoRec(int nodeu, int noder, int noderDesc, double qMaxCur, int &nodeSTRegraftOpt);
    double GetOpt1SPRMove3MT(int &nodeSPRSrc, int &nodeSPRDest, int &nodeLCA, std::vector<std::pair<int,double> > *pMapSPRVal );
    
    const CltGenGenotypeMat &genosInput;
    //const CltPerfPhyGuideTree &treeGuide;
    const string &strTreeInit;
    MarginalTree mtree;
    int numThreads;
    bool fHeu;
    double fracHeuSPRSrc;
    int thresSPRDropStop;
    double logProbCurr;
    double sumLogprobAllele0;
    std::vector<std::vector<double> > tblQ;
    std::vector<std::vector<double> > tblM0;
    std::vector<std::vector<double> > tblM0a;
    std::vector<std::vector< std::vector<double> > > tblM1;
    std::vector<std::vector< std::vector<double> > > tblM2;
    
    // for bounding
    // [pruned ST][parent node] = max Q if pruning ST into the other subtree under the parent node
    std::vector<std::vector<double> > tblSPRPruneSTQBounds;

    // helper: decide whether a node is ancestral to a node
    std::vector< set<int> > mapListAnces;
    std::vector< map<int,int> > mapListAncesLookup;     // which index of the ancestor for the particular ancestor to look up
};



// **************************************************************
// Fast rSPR local search to find opt tree
class CltPerfPhyProbOnTree;

class CltFastSPRLocalSearchLoop
{
public:
    CltFastSPRLocalSearchLoop(const CltGenGenotypeMat &genosInputIn, const string &strTreeInit /*const CltPerfPhyGuideTree &treeGuideIn*/);
    double FindOpt(std::string &strTreeOpt);
    //double FindOptMulti(string &strTreeOpt);
    double FindOpt2(std::string &strTreeOpt);
    double FindOpt2Multi(string &strTreeOpt);
    void SetNumThreads(int t) {numThreads = t;}
    void SetHeuristicMode(bool f, double frac, int t) { fHeu = f; heuFracSPR = frac; thresSPRDrop = t;}
    void SetVerbose(bool f) { fVerbose = f; }
    void SetMaxNumIters(int iters) {maxIters = iters; }
    
private:
    void FindSPRSrcLoserFrom( const std::map<int, double> &mapSrcScore, const std::set<int> &setAvoided, double frac, std::set<int> &setSrcLosers ) const;
    double ScoreTree(MarginalTree &mtree, CltPerfPhyProbOnTree *pTreeCalc);
    double ScoreTreeMulti(MarginalTree &mtree, CltPerfPhyProbOnTree *pTreeCalc);
    
    const CltGenGenotypeMat &genosInput;
    const string &strTreeInit;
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
// Fast NNI local search

class CltFastNNILocalSearch
{
public:
    //CltFastNNILocalSearch(const CltGenGenotypeMat &genosInputIn, const CltPerfPhyGuideTree &treeGuideIn, int nt);
    CltFastNNILocalSearch(const CltGenGenotypeMat &genosInputIn, const string &treeInitIn, int nt);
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
    //const CltPerfPhyGuideTree &treeGuide;
    MarginalTree mtree;
    int numThreads;
    std::vector<std::vector<double> > tblQ;
    //std::vector<double> tblQMax;    // max Q value at sites
    std::vector<std::vector<double> > tblM0;   // tblM0[s][node] = max Q value of nodes in the subtree rooted at node for site s
    std::vector<std::vector<double> > tblM1;   // tblM1[s][node] = max Q value of nodes NOT in the subtree rooted at node for site s
};

// **************************************************************
// Fast re-rooting local search

class CltFastRerootLocalSearch
{
public:
    CltFastRerootLocalSearch(const CltGenGenotypeMat &genosInputIn,
                            const string &strTreeInit, int nt);
    void SetNumThreads(int t) { numThreads = t; }
    void SetInitTree(const MarginalTree &mtreeInit);
    void SetExcludeSTs(const std::set<int> &excSTs) { setSTExcluded = excSTs; }
    //void SetCandSizeLimit(double f) { fracCands = f;}    // set to any size limit f: from 0.0 to number of taxa
    double CalcCurrMaxProb() const;
    void GetCurrTree(MarginalTree &treeOut) const;
    double GetOptSubtreeReroot( int &nodeSTRootNew, int &nodeST );
    double GetOptSubtreeRerootMT( int &nodeSTRootNew, int &nodeST );
    int GetNumSites() const;
    int GetNumCells() const;
    double GetCurrMaxProb() const { return this->logProbCurr; }
    void SetCurrMaxProb(double p) { this->logProbCurr = p; }
    double GetSumLogAllele0Prob() const { return this->sumLogprobAllele0; }
    
    // not really interface functions but for multithreading code...
    double CalcMaxQForReroot(int site, int node, int nodeSub, int rootIndex, int rootSubIndex, int childOtherside, int nodeSubNodeIndex) const;
    double GetQVal(int site, int node) const { return this->tblQ[site][node]; }
    double GetM0Val(int site, int node) const { return this->tblM0[site][node]; }
    bool IsNodeAncestralTo(int node1, int node2) const;
    int GetAncesIndex(int nodeDesc, int nodeAnces) const;
    
private:
    void Init();
    void InitQTbl();
    void InitM0Tbl();
    void InitM1Tbl();
    void InitM1TblMT();
    void InitM2Tbl();
    void InitM2TblMT();
    void InitM4Tbl();
    void InitM4TblMT();
    void InitCandidates();
    int GetNumNodesInTree() const;
    std::string ConsTreeFromSetClusters( const std::set<CltPerfPhyCluster> &setClusters ) const;
    void CollectRerootCands( );
    int GetNumAncesForNode(int node) const { return mapListAnces[node].size(); }
    
    const CltGenGenotypeMat &genosInput;
    //const CltPerfPhyGuideTree &treeGuide;
    const string &strTreeInit;
    MarginalTree mtree;
    int numThreads;
    bool fHeu;
    int thresSPRDropStop;
    double logProbCurr;
    double sumLogprobAllele0;
    std::vector<std::vector<double> > tblQ;
    std::vector<std::vector<double> > tblM0;
    std::vector<std::vector< std::vector<double> > > tblM1;
    std::vector<std::vector< std::vector<double> > > tblM2;
    std::vector<std::vector< std::vector<double> > > tblM4;
    // helper: decide whether a node is ancestral to a node
    std::vector< set<int> > mapListAnces;
    std::vector< map<int,int> > mapListAncesLookup;     // which index of the ancestor for the particular ancestor to look up
    std::vector<std::pair<int,int> > listCandsReroot;
    std::set<int> setSTExcluded;
    //double fracCands;
};




#endif /* CltLocalSearch_hpp */

EOF_LS_HPP

cat << 'EOF_LS_CPP' > /workspace/src/CltLocalSearch.cpp
//
//  CltLocalSearch.cpp
//  
//
//

#include "CltLocalSearch.hpp"
#include "CltPerfPhyUtils.hpp"
#include "CltPerfPhyImp.hpp"
#include "CltGenotype.hpp"
#include "Utils3.h"
#include "Utils4.h"
#include "TreeBuilder.h"
#include "MarginalTree.h"
#include "RBT.h"
#include "PhylogenyTree.h"
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <thread>
#include <mutex>
#include <queue>
#include <stack>
#include "UtilsNumerical.h"

// **************************************************************
// Fast rSPR local search

CltFastSPRLocalSearch :: CltFastSPRLocalSearch(const CltGenGenotypeMat &genosInputIn, /*const CltPerfPhyGuideTree &treeGuideIn, */ const string &strTreeInitIn, int nt) : genosInput(genosInputIn), //treeGuide(treeGuideIn),
    strTreeInit(strTreeInitIn), numThreads(nt), fHeu(true), fracHeuSPRSrc(1.0), thresSPRDropStop(100)
{
    Init();
//cout << "SPR: initialized.\n";
}

double CltFastSPRLocalSearch :: CalcCurrMaxProb() const
{
    double probMaxAll = 0.0;
    for(int site=0; site<GetNumSites(); ++site)
    {
        double val = this->tblM0[site][this->mtree.GetRoot()];
        if( val < 0.0 )
        {
            // if no best cut, then we just choose to not to cut
            val = 0.0;
        }
        probMaxAll += val;
    }
    return probMaxAll;
}

void CltFastSPRLocalSearch :: GetCurrTree(MarginalTree &treeOut) const
{
    treeOut = mtree;
}

double CltFastSPRLocalSearch :: GetOpt1SPRMove3(int &nodeSPRSrc, int &nodeSPRDest, int &nodeLCA, std::vector<std::pair<int,double> > *pMapSPRVal )
{
    // init to be non-informative
    if( pMapSPRVal != NULL )
    {
        pMapSPRVal->clear();
        (*pMapSPRVal).resize( GetNumNodesInTree() );
        for(int u=0; u<GetNumNodesInTree(); ++u)
        {
            (*pMapSPRVal)[u].first = -1;
            (*pMapSPRVal)[u].second = MAX_NEG_DOUBLE_VAL;
        }
    }
    if( this->numThreads > 1 && GetNumNodesInTree() > this->numThreads  )
    {
        //
        return GetOpt1SPRMove3MT(nodeSPRSrc, nodeSPRDest, nodeLCA, pMapSPRVal);
    }
//cout << "GetOpt1SPRMove: current tree: " << this->mtree.GetNewickNoBrLen() << endl;
//this->mtree.Dump();
    
    // consider all rSPR move
    double probMax = MAX_NEG_DOUBLE_VAL;
    nodeSPRSrc = -1;
    nodeSPRDest = -1;
    nodeLCA = -1;
    
    double maxQSoFar = MAX_NEG_DOUBLE_VAL;
    //int numSkippedSTs = 0;
    //int numEarlyAbortSTs = 0;
    
    // statt from each node
    for( int nodeu = 0; nodeu < GetNumNodesInTree(); ++nodeu )
    {
        int nodeSPRDestStep = -1, nodeLCAStep = -1;
        double maxQStep = GetOpt1SPRMove3OnePruneST(nodeu, nodeSPRDestStep, nodeLCAStep);
//cout << "nodeu:" << nodeu << ", nodeSPRDestStep:" << nodeSPRDestStep << ",nodeLCAStep:" << nodeLCAStep << ", maxQStep:" << maxQStep << ", sumLogprobAllele0:" << this->sumLogprobAllele0 << endl;
        
        // update prune ST result
        if( pMapSPRVal != NULL )
        {
            (*pMapSPRVal)[nodeu].first = nodeSPRDestStep;
            (*pMapSPRVal)[nodeu].second = maxQStep + this->sumLogprobAllele0;
        }
        
        if( maxQStep > maxQSoFar )
        {
            maxQSoFar = maxQStep;
            nodeSPRSrc = nodeu;
            nodeSPRDest = nodeSPRDestStep;
            nodeLCA = nodeLCAStep;
        }
//cout << "--- max Q value over ALL sites: " << probMaxStep << endl;
    }

//cout << "++++ Number of pruned subtrees skipped: " << numSkippedSTs << ", number of early aborted subtrees: " << numEarlyAbortSTs  << " among total " << totPrunedSTs <<" prunable subtrees" << ", probMax: " << probMax << endl;
    
    
    // if fail to find SPR, just return the smallest
    if( nodeSPRSrc < 0 || nodeSPRDest < 0 || nodeLCA < 0 )
    {
        //cout << "Warning: fail to find 1-SPR move. \n";
        return MAX_NEG_DOUBLE_VAL;
    }
    
    probMax = maxQSoFar + this->sumLogprobAllele0;
    
    //CLT_ASSERT_INFO(nodeSPRSrc >= 0 && nodeSPRDest >=0 && nodeLCA >=0, "Fail to find optimal SPR");
//cout << "***** Max prob of one SPR move: " << probMax << ", nodeSPRSrc:" << nodeSPRSrc << ", nodeSPRDest:" << nodeSPRDest << endl;
    //
    return probMax;
}

// use mutex to
static void UtilFastSPRSearch4( CltFastSPRLocalSearch *pthis, int numTotNodes, vector<bool> *pvecNodeProcessed, vector<double> *pListProb, vector<int> *pListDest, vector<int> *pListLCA, double sumLogprobAllele0 )
{
    int nodeu = 0;
    static std::mutex mut;
    while(nodeu < numTotNodes)
    {
        // find a node that is not being processed
        mut.lock();
        while( nodeu < numTotNodes && (*pvecNodeProcessed)[nodeu] == true )
        {
            ++nodeu;
        }
        if( nodeu < numTotNodes )
        {
            (*pvecNodeProcessed)[nodeu] = true;
        }
        mut.unlock();
        if( nodeu >= numTotNodes )
        {
            break;
        }
        //
        int nodeSPRDestStep = -1, nodeLCAStep = -1;
        double maxQStep = pthis->GetOpt1SPRMove3OnePruneST(nodeu, nodeSPRDestStep, nodeLCAStep);
        
        // update prune ST result
        (*pListProb)[nodeu] = maxQStep + sumLogprobAllele0;
        (*pListDest)[nodeu] = nodeSPRDestStep;
        (*pListLCA)[nodeu] = nodeLCAStep;
    }
}

double CltFastSPRLocalSearch :: GetOpt1SPRMove3MT(int &nodeSPRSrc, int &nodeSPRDest, int &nodeLCA,  std::vector<std::pair<int,double> > *pMapSPRVal )
{
    // do multi-threading
//cout << "Start multi-threading...\n";
    int numThreadsUse = numThreads;
    if( GetNumNodesInTree() < numThreadsUse )
    {
        numThreadsUse = GetNumNodesInTree();
    }
    vector<double> listProbs(GetNumNodesInTree());
    vector<int> listDests(GetNumNodesInTree());
    vector<int> listLCAs(GetNumNodesInTree());
    //int numItems = GetNumNodesInTree();
    // vector for a node being processed
    vector<bool> vecNodeProcessed(GetNumNodesInTree());
    for(int i=0; i<GetNumNodesInTree(); ++i)
    {
        vecNodeProcessed[i] = false;
    }
    vector<thread *> listPtrThreads;
    for(int t=0; t<numThreadsUse; ++t)
    {
        thread *pthr = new thread(UtilFastSPRSearch4, this, GetNumNodesInTree(), &vecNodeProcessed, &listProbs, &listDests, &listLCAs, this->sumLogprobAllele0 );
        listPtrThreads.push_back(pthr);
    }
    
    // wait to join
    for(unsigned int j=0; j<listPtrThreads.size(); ++j)
    {
      listPtrThreads[j]->join();
    }
    for(unsigned int j=0; j<listPtrThreads.size(); ++j)
    {
      delete listPtrThreads[j];
    }
    listPtrThreads.clear();
    
    // consider all rSPR move
    double probMax = MAX_NEG_DOUBLE_VAL;
    nodeSPRSrc = -1;
    nodeSPRDest = -1;
    nodeLCA = -1;
    
    // statt from each node
    for( int nodeu = 0; nodeu < (int)listProbs.size(); ++nodeu )
    {
        int nodeSPRDestStep = listDests[nodeu], nodeLCAStep = listLCAs[nodeu];
        double maxQStep = listProbs[nodeu];
        
        // update prune ST result
        if( pMapSPRVal != NULL )
        {
            (*pMapSPRVal)[nodeu].first = nodeSPRDestStep;
            (*pMapSPRVal)[nodeu].second = maxQStep;
        }
        
        if( maxQStep > probMax )
        {
            probMax = maxQStep;
            nodeSPRSrc = nodeu;
            nodeSPRDest = nodeSPRDestStep;
            nodeLCA = nodeLCAStep;
        }
//cout << "--- max Q value over ALL sites: " << probMaxStep << endl;
    }

//cout << "++++ Number of pruned subtrees skipped: " << numSkippedSTs << ", number of early aborted subtrees: " << numEarlyAbortSTs  << " among total " << totPrunedSTs <<" prunable subtrees" << ", probMax: " << probMax << endl;
    
    
    // if fail to find SPR, just return the smallest
    if( nodeSPRSrc < 0 || nodeSPRDest < 0 || nodeLCA < 0 )
    {
        //cout << "Warning: fail to find 1-SPR move. \n";
        return MAX_NEG_DOUBLE_VAL;
    }
    
    //CLT_ASSERT_INFO(nodeSPRSrc >= 0 && nodeSPRDest >=0 && nodeLCA >=0, "Fail to find optimal SPR");
//cout << "***** Max prob of one SPR move: " << probMax << ", nodeSPRSrc:" << nodeSPRSrc << ", nodeSPRDest:" << nodeSPRDest << endl;
    //
    return probMax;
}


// find best SPR moves that are ancestral to pruned subtree
double CltFastSPRLocalSearch :: GetOpt1SPRMove3Ances(int &nodeSPRSrc, int &nodeSPRAncDest, std::vector<std::pair<int,double> > &listSPRValAnc )
{
//cout << "GetOpt1SPRMove3Ances: sum of allele 0 prob: " << this->sumLogprobAllele0 << endl;
    // init to be non-informative
    nodeSPRSrc = -1;
    nodeSPRAncDest = -1;
    listSPRValAnc.clear();
    listSPRValAnc.resize( GetNumNodesInTree() );
    for(int u=0; u<GetNumNodesInTree(); ++u)
    {
        listSPRValAnc[u].first = -1;
        listSPRValAnc[u].second = MAX_NEG_DOUBLE_VAL;
    }
    if( this->numThreads > 1 && GetNumNodesInTree() > this->numThreads  )
    {
        return GetOpt1SPRMove3AncesMT(nodeSPRSrc, nodeSPRAncDest, listSPRValAnc);
    }
//cout << "GetOpt1SPRMove: current tree: " << this->mtree.GetNewickNoBrLen() << endl;
//this->mtree.Dump();
    
    // statt from each node
    double probMax = MAX_NEG_DOUBLE_VAL;
    for( int nodeu = 0; nodeu < GetNumNodesInTree(); ++nodeu )
    {
        int  nodeLCAStep = -1;
        double maxQStep = GetOpt1SPRMove3OnePruneSTAnc(nodeu, nodeLCAStep);
        
        // update prune ST result
        listSPRValAnc[nodeu].first = nodeLCAStep;
        listSPRValAnc[nodeu].second = maxQStep + this->sumLogprobAllele0;
//cout << "--- max prob value over ALL sites: " << listSPRValAnc[nodeu].second << endl;
        
        if( listSPRValAnc[nodeu].second > probMax )
        {
            probMax = listSPRValAnc[nodeu].second;
            nodeSPRSrc = nodeu;
            nodeSPRAncDest = nodeLCAStep;
        }
    }
    
    return probMax;
}

// use mutex to
static void UtilFastSPRSearchAnces( CltFastSPRLocalSearch *pthis, int numTotNodes, vector<bool> *pvecNodeProcessed, vector<double> *pListProb, vector<int> *pListLCA, double sumLogprobAllele0 )
{
    int nodeu = 0;
    static std::mutex mut;
    while(nodeu < numTotNodes)
    {
        // find a node that is not being processed
        mut.lock();
        while( nodeu < numTotNodes && (*pvecNodeProcessed)[nodeu] == true )
        {
            ++nodeu;
        }
        if( nodeu < numTotNodes )
        {
            (*pvecNodeProcessed)[nodeu] = true;
        }
        mut.unlock();
        if( nodeu >= numTotNodes )
        {
            break;
        }
        //
        int nodeLCAStep = -1;
        double maxQStep = pthis->GetOpt1SPRMove3OnePruneSTAnc(nodeu, nodeLCAStep);
        
        // update prune ST result
        (*pListProb)[nodeu] = maxQStep + sumLogprobAllele0;
        (*pListLCA)[nodeu] = nodeLCAStep;
    }
}

double CltFastSPRLocalSearch :: GetOpt1SPRMove3AncesMT(int &nodeSPRSrc, int &nodeLCADest,  std::vector<std::pair<int,double> > &listSPRValAnc )
{
    // do multi-threading
//cout << "Start multi-threading...\n";
    int numThreadsUse = numThreads;
    if( GetNumNodesInTree() < numThreadsUse )
    {
        numThreadsUse = GetNumNodesInTree();
    }
    vector<double> listProbs(GetNumNodesInTree());
    vector<int> listLCAs(GetNumNodesInTree());
    // vector for a node being processed
    vector<bool> vecNodeProcessed(GetNumNodesInTree());
    for(int i=0; i<GetNumNodesInTree(); ++i)
    {
        vecNodeProcessed[i] = false;
    }
    vector<thread *> listPtrThreads;
    for(int t=0; t<numThreadsUse; ++t)
    {
        thread *pthr = new thread(UtilFastSPRSearchAnces, this, GetNumNodesInTree(), &vecNodeProcessed, &listProbs, &listLCAs, this->sumLogprobAllele0 );
        listPtrThreads.push_back(pthr);
    }
    
    // wait to join
    for(unsigned int j=0; j<listPtrThreads.size(); ++j)
    {
      listPtrThreads[j]->join();
    }
    for(unsigned int j=0; j<listPtrThreads.size(); ++j)
    {
      delete listPtrThreads[j];
    }
    listPtrThreads.clear();
    
    // consider all rSPR move
    double probMax = MAX_NEG_DOUBLE_VAL;
    nodeSPRSrc = -1;
    nodeLCADest = -1;
    
    // statt from each node
    for( int nodeu = 0; nodeu < (int)listProbs.size(); ++nodeu )
    {
        int nodeLCAStep = listLCAs[nodeu];
        double maxQStep = listProbs[nodeu];
        
        // update prune ST result
        listSPRValAnc[nodeu].first = nodeLCAStep;
        listSPRValAnc[nodeu].second = maxQStep;
        
        if( maxQStep > probMax )
        {
            probMax = maxQStep;
            nodeSPRSrc = nodeu;
            nodeLCADest = nodeLCAStep;
        }
//cout << "--- max Q value over ALL sites: " << probMaxStep << endl;
    }
    
    // if fail to find SPR, just return the smallest
    if( nodeSPRSrc < 0 || nodeLCADest < 0 )
    {
        //cout << "Warning: fail to find 1-SPR move. \n";
        return MAX_NEG_DOUBLE_VAL;
    }
    
    //CLT_ASSERT_INFO(nodeSPRSrc >= 0 && nodeSPRDest >=0 && nodeLCA >=0, "Fail to find optimal SPR");
//cout << "***** Max prob of one SPR move: " << probMax << ", nodeSPRSrc:" << nodeSPRSrc << ", nodeSPRDest:" << nodeSPRDest << endl;
    //
    return probMax;
}

double CltFastSPRLocalSearch :: GetOpt1SPRMove3OnePruneST( int nodeuPrune, int &nodeSPRDest, int &nodeLCA )
{
    //
    // try all ancestors
    double maxQSoFar = MAX_NEG_DOUBLE_VAL;
    nodeSPRDest = -1;
    nodeLCA = -1;
    int nodeAncesDesc = nodeuPrune;
    int nodeAnces = mtree.GetParent(nodeuPrune);
    if( nodeAnces < 0 )
    {
        return maxQSoFar;
    }
    
    while( nodeAnces >= 0 )
    {
        int nodew = mtree.GetSibling(nodeAncesDesc);
        int nodeRegraft = -1;
        //double qmaxOptStep = FindBestRegraft( nodeuPrune, nodeAnces, nodew, maxQSoFar, nodeRegraft );
        double qmaxOptStep = FindBestRegraftNoRec( nodeuPrune, nodeAnces, nodew, maxQSoFar, nodeRegraft );
        
        if( qmaxOptStep > maxQSoFar )
        {
            nodeSPRDest = nodeRegraft;
            nodeLCA = nodeAnces;
            maxQSoFar = qmaxOptStep;
//cout << "Max prob updated to: " << maxQSoFar + this->sumLogprobAllele0 << endl;
        }
        
        // move up
        nodeAncesDesc = nodeAnces;
        nodeAnces = mtree.GetParent(nodeAnces);
    }
    
    return maxQSoFar;
}

double CltFastSPRLocalSearch :: GetOpt1SPRMove3OnePruneSTAnc( int nodeuPrune, int &nodeLCARegraft )
{
    // try all ancestors
    double maxQSoFar = MAX_NEG_DOUBLE_VAL;
    nodeLCARegraft = -1;
    int nodeAnces = mtree.GetParent(nodeuPrune);
    if( nodeAnces < 0 )
    {
        return maxQSoFar;
    }
    
    while( nodeAnces >= 0 )
    {
        // if it is root, do nothing
        if( nodeAnces == mtree.GetRoot() )
        {
            break;
        }
        
        double qmaxOptStep = CalcMaxQForSPRAncesImp( nodeuPrune, nodeAnces );
        
        if( qmaxOptStep > maxQSoFar )
        {
            nodeLCARegraft = nodeAnces;
            maxQSoFar = qmaxOptStep;
//cout << "Max prob updated to: " << maxQSoFar + this->sumLogprobAllele0 << endl;
        }
        
        // move up
        nodeAnces = mtree.GetParent(nodeAnces);
    }
    
    return maxQSoFar;
}

// initialization code
void CltFastSPRLocalSearch :: Init()
{
//cout << "CltFastSPRLocalSearch :: Init()\n";
    // construct marg tree to work with
    string strTree = this->strTreeInit;
//cout << "Initial tree: " << strTree << endl;
    ReadinMarginalTreesNewickWLenString(strTree, GetNumCells(), mtree);
    //cout << "Marginal tree: ";
    //mtree.Dump();
    
    SetInitTree(mtree);
}

void CltFastSPRLocalSearch :: SetInitTree(const MarginalTree &mtreeInit)
{
    this->mtree = mtreeInit;
    // initialize ancestral relations
    mapListAnces.clear();
    mapListAncesLookup.clear();
    mapListAnces.resize( mtree.GetTotNodesNum() );
    mapListAncesLookup.resize( mtree.GetTotNodesNum() );
    for(int node=0; node<mtree.GetTotNodesNum(); ++node)
    {
     int nodeAnces = node;
     set<int> ss;
     int ancesIndex = 0;
     while(true)
     {
         ss.insert(nodeAnces);
         mapListAncesLookup[node][ nodeAnces ] = ancesIndex++;
         if( mtree.GetRoot() == nodeAnces)
         {
             break;
         }
         else
         {
             nodeAnces = mtree.GetParent(nodeAnces);
         }
     }
     mapListAnces[node] = ss;
    }
//cout << "Now initialize tables\n";
    //InitQTbl();
    //if( listEdgeCandidacy.size() == 0 )
    //{
    //    InitCandidates();
    //}
//cout << "pass1\n";
    InitM0Tbl();
//cout << "pass2\n";
    InitM1Tbl();
//cout << "pass3\n";
    InitM2Tbl();
//cout << "pass4\n";

    // init prob
    this->sumLogprobAllele0 = this->genosInput.CalcSumLogProbAllele0All();
    this->logProbCurr = CalcCurrMaxProb();
    this->logProbCurr += this->sumLogprobAllele0;
    
    // Testing: 01/25/2024
    // init bounding
    this->tblSPRPruneSTQBounds.clear();
    this->tblSPRPruneSTQBounds.resize( mtree.GetTotNodesNum() );

    for(int node=0; node<mtree.GetTotNodesNum(); ++node)
    {
        this->tblSPRPruneSTQBounds[node].resize( GetNumAncesForNode(node) );
        for(int kk=0; kk<(int)this->tblSPRPruneSTQBounds[node].size(); ++kk)
        {
            this->tblSPRPruneSTQBounds[node][kk] = 0.0;
        }
    }
    // now init q-bounds
    PreCalcQBoundForST();
}

void CltFastSPRLocalSearch :: InitM0Tbl()
{
    //cout << "InitM0Tbl: " << endl;
    // collect the maximum Q values of each subtree
//#if 0
    this->tblQ.clear();
    this->tblQ.resize( GetNumSites() );
    for(int s=0; s<GetNumSites(); ++s)
    {
        this->tblQ[s].resize( mtree.GetTotNodesNum() );
    }
//#endif
    this->tblM0.clear();
    this->tblM0.resize( GetNumSites() );
    this->tblM0a.clear();
    this->tblM0a.resize(GetNumSites());
    for(int s=0; s<GetNumSites(); ++s)
    {
        this->tblM0[s].resize( mtree.GetTotNodesNum() );
        this->tblM0a[s].resize( mtree.GetTotNodesNum() );
    }
    // also init other tables
    this->tblM1.clear();
    this->tblM1.resize( GetNumSites() );
    for(int s=0; s<GetNumSites(); ++s)
    {
        this->tblM1[s].resize(  GetNumNodesInTree() );
        for(int v=0; v<GetNumNodesInTree(); ++v)
        {
            this->tblM1[s][v].resize( GetNumAncesForNode(v) );
        }
    }
    this->tblM2.clear();
    this->tblM2.resize( GetNumSites() );
    for(int s=0; s<GetNumSites(); ++s)
    {
        this->tblM2[s].resize( GetNumNodesInTree() );
        for(int v=0; v<GetNumNodesInTree(); ++v)
        {
            this->tblM2[s][v].resize( GetNumAncesForNode(v) );
        }
    }
    
    if( this->numThreads > 1 )
    {
        InitM0TblMT();
        return;
    }
//#if 0
    // Init Q first
    for(int site=0; site<GetNumSites(); ++site)
    {
//cout << "InitQTbl: site:" << site << endl;
        // do a bottom up
        vector<double> &listNodeSplitProb = this->tblQ[site];
        // init to be bad
        for(int node=0; node<mtree.GetTotNodesNum(); ++node)
        {
            //listNodeSplitProb.push_back( -1.0*HAP_MAX_INT );
            listNodeSplitProb[node] =  -1.0*HAP_MAX_INT ;
        }
        
    //cout << "CalcProbMaxForSiteHap: mtree: " << mtree.GetNewickSorted(false) << endl;
    //mtree.Dump();
        
        for(int node=0; node<mtree.GetTotNodesNum(); ++node)
        {
            //cout << "node " << node << endl;
            double logpStep = 0.0;
            if( mtree.IsLeaf(node) )
            {
                // a single leaf in the split
                int lvlbl = mtree.GetLabel(node)-1;
                //cout << "Leaf: " << lvlbl << endl;
                double p0 = this->genosInput.GetGenotypeProbAllele0At(lvlbl, site);
                if( p0 < CLT_VERY_SMALL_FRACTION)
                {
                    p0 = CLT_VERY_SMALL_FRACTION;
                }
                else if( p0 > 1.0-CLT_VERY_SMALL_FRACTION)
                {
                    p0 = 1.0-CLT_VERY_SMALL_FRACTION;
                }
                logpStep = log((1-p0)/p0);
    //cout << "Set leaf " << node << " log prob to: " << logpStep << ", p0=" << p0 << endl;
            }
            else
            {
                // get the two children and add them up
                int childLeft = mtree.GetLeftDescendant(node);
                int childRight = mtree.GetRightDescendant(node);
    //cout << "node: " << node << ", childLeft: " << childLeft << ", childRight: " << childRight << endl;
                //cout << "childLeft: " << childLeft << ", right: " << childRight << endl;
                
                CLT_ASSERT_INFO( listNodeSplitProb[childLeft] > -1.0*HAP_MAX_INT, "Bad left-a" );
                CLT_ASSERT_INFO( listNodeSplitProb[childRight] > -1.0*HAP_MAX_INT, "Bad right1-a" );
                logpStep = listNodeSplitProb[childLeft] + listNodeSplitProb[childRight];
            }
//cout << "log prob: " << logpStep << " for node: " << node << endl;
            listNodeSplitProb[node] = logpStep;
        }
        
        // save the probs
        //this->tblQ[site] = listNodeSplitProb;
    }
//#endif
    for(int site=0; site<GetNumSites(); ++site)
    {
//cout << "site: " << site << endl;
        for(int node=0; node<mtree.GetTotNodesNum(); ++node)
        {
            if( mtree.IsLeaf(node) )
            {
                // a single leaf in the split
                tblM0[site][node] = tblQ[site][node];
            }
            else
            {
                // get the two children and add them up
                int childLeft = mtree.GetLeftDescendant(node);
                int childRight = mtree.GetRightDescendant(node);
    //cout << "node: " << node << ", childLeft: " << childLeft << ", childRight: " << childRight << endl;
                //cout << "childLeft: " << childLeft << ", right: " << childRight << endl;
                
                CLT_ASSERT_INFO( tblM0[site][childLeft] > -1.0*HAP_MAX_INT, "Bad left-b" );
                CLT_ASSERT_INFO( tblM0[site][childRight] > -1.0*HAP_MAX_INT, "Bad right1-b" );
                double probM0 = std::max(tblM0[site][childLeft], tblM0[site][childRight]);
                tblM0[site][node] = std::max(probM0, tblQ[site][node]);
            }
//cout << "Set tblM0: site:" << site << ", node:" << node << ", to: " << tblM0[site][node] << endl;
        }
        
        // init M0a table: M0a[v] = max Q outside T_v (but v is allowed)
        // now init M1 table.

    //cout << "Init tblM1: " << site << endl;
        // start from root down to leaf
        // for root, set to the smallest log-prob
        this->tblM0a[site].resize(GetNumNodesInTree());
        tblM0a[site][mtree.GetRoot()] = this->tblQ[site][mtree.GetRoot()];
        for(int node=GetNumNodesInTree()-2; node >=0; --node )
        {
            int nodeSib = mtree.GetSibling(node);
            int nodePar = mtree.GetParent(node);
            CLT_ASSERT_INFO(nodeSib >= 0, "Fail to find sibling");
            CLT_ASSERT_INFO(nodePar >= 0, "Fail to find parent");
            tblM0a[site][node] = std::max( this->tblQ[site][node], tblM0[site][nodeSib] );
            tblM0a[site][node] = std::max( this->tblM0a[site][node], tblM0a[site][nodePar]  );
        }
    }
}

// muliti-threading
static void UtilsInitM0Tbl( CltFastSPRLocalSearch *pthis, MarginalTree *ptree, int posStart, int posEnd, std::vector<std::vector<double> >  *pTblQ, std::vector<std::vector<double> >  *pTblM0, std::vector<std::vector<double> >  *pTblM0a, const CltGenGenotypeMat *pgenosInput, std::vector<std::vector< vector<double> > > *pTblM1, std::vector<std::vector< vector<double> > > *pTblM2 )
{
//#if 0
    // Init Q first
    for(int node=0; node<ptree->GetTotNodesNum(); ++node)
    {
//cout << "InitQTbl: site:" << site << endl;
        // do a bottom up
        //vector<double> &listNodeSplitProb = (*pTblQ)[site];
        // init to be bad
        if( ptree->IsLeaf(node) )
        {
            // a single leaf in the split
            int lvlbl = ptree->GetLabel(node)-1;
            for(int site=posStart; site<=posEnd; ++site)
            {
                //listNodeSplitProb.push_back( -1.0*HAP_MAX_INT );
                //(*pTblQ)[site][node] =  -1.0*HAP_MAX_INT ;
                
                //cout << "node " << node << endl;
                //double logpStep = 0.0;
                
                //cout << "Leaf: " << lvlbl << endl;
                double p0 = pgenosInput->GetGenotypeProbAllele0At(lvlbl, site);
                if( p0 < CLT_VERY_SMALL_FRACTION)
                {
                    p0 = CLT_VERY_SMALL_FRACTION;
                }
                else if( p0 > 1.0-CLT_VERY_SMALL_FRACTION)
                {
                    p0 = 1.0-CLT_VERY_SMALL_FRACTION;
                }
                double logpStep = log((1-p0)/p0);
                (*pTblQ)[site][node] = logpStep;
                //cout << "Set leaf " << node << " log prob to: " << logpStep << ", p0=" << p0 << endl;
            }
        }
        else
        {
            // get the two children and add them up
            int childLeft = ptree->GetLeftDescendant(node);
            int childRight = ptree->GetRightDescendant(node);
    //cout << "node: " << node << ", childLeft: " << childLeft << ", childRight: " << childRight << endl;
                //cout << "childLeft: " << childLeft << ", right: " << childRight << endl;
                
                //CLT_ASSERT_INFO( listNodeSplitProb[childLeft] > -1.0*HAP_MAX_INT, "Bad left-a" );
                //CLT_ASSERT_INFO( listNodeSplitProb[childRight] > -1.0*HAP_MAX_INT, "Bad right1-a" );
            for(int site=posStart; site<=posEnd; ++site)
            {
                double logpStep = (*pTblQ)[site][childLeft] + (*pTblQ)[site][childRight];
                //cout << "log prob: " << logpStep << " for node: " << node << endl;
                (*pTblQ)[site][node] = logpStep;
            }

        }
        
        // save the probs
        //this->tblQ[site] = listNodeSplitProb;
    }
//#endif
    
    // first iterate over sites
    for(int node=0; node<ptree->GetTotNodesNum(); ++node)
    {
        if( ptree->IsLeaf(node) )
        {
            // a single leaf in the split
            for(int site=posStart; site<=posEnd; ++site)
            {
                (*pTblM0)[site][node] = (*pTblQ)[site][node];
            }
        }
        else
        {
            // get the two children and add them up
            int childLeft = ptree->GetLeftDescendant(node);
            int childRight = ptree->GetRightDescendant(node);
            //cout << "node: " << node << ", childLeft: " << childLeft << ", childRight: " << childRight << endl;
            //cout << "childLeft: " << childLeft << ", right: " << childRight << endl;
            for(int site=posStart; site<=posEnd; ++site)
            {
                //CLT_ASSERT_INFO( tblM0[site][childLeft] > -1.0*HAP_MAX_INT, "Bad left-b" );
                //CLT_ASSERT_INFO( tblM0[site][childRight] > -1.0*HAP_MAX_INT, "Bad right1-b" );
                double probM0 = std::max((*pTblM0)[site][childLeft], (*pTblM0)[site][childRight]);
                (*pTblM0)[site][node] = std::max(probM0, (*pTblQ)[site][node]);
            }
            //cout << "Set tblM0: site:" << site << ", node:" << node << ", to: " << tblM0[site][node] << endl;
        }
    }
    // init M0a table: M0a[v] = max Q outside T_v (but v is allowed)
    // now init M1 table.

    //cout << "Init tblM1: " << site << endl;
        // start from root down to leaf
        // for root, set to the smallest log-prob
    for(int site=posStart; site<=posEnd; ++site)
    {
        (*pTblM0a)[site][ptree->GetRoot()] = (*pTblQ)[site][ptree->GetRoot()];
    }
    
    for(int node=pthis->GetNumNodesInTree()-2; node >=0; --node )
    {
        int nodeSib = ptree->GetSibling(node);
        int nodePar = ptree->GetParent(node);
        for(int site=posStart; site<=posEnd; ++site)
        {
            //CLT_ASSERT_INFO(nodeSib >= 0, "Fail to find sibling");
            //CLT_ASSERT_INFO(nodePar >= 0, "Fail to find parent");
            (*pTblM0a)[site][node] = std::max( (*pTblQ)[site][node], (*pTblM0)[site][nodeSib] );
            (*pTblM0a)[site][node] = std::max( (*pTblM0a)[site][node], (*pTblM0a)[site][nodePar]  );
        }
    }
    
    // init M1
    for(int site=posStart; site<=posEnd; ++site)
    {
        // do iteration over each node from bottom up
        for(int node=0; node<ptree->GetTotNodesNum(); ++node)
        {
            int nodeAncesIndex = 0;
            // trace up until reaching the root
            int nodeAnces = node;
            double probMaxPath = MAX_NEG_DOUBLE_VAL;
            while(nodeAnces >= 0)
            {
                //
                (*pTblM1)[site][node][nodeAncesIndex++] = probMaxPath;
//cout << "Set tblM1: site:" << site << ", node:" << node << ", nodeAnces: " << nodeAnces << ", to: " << tblM1[site][node][nodeAnces] << endl;
                double prob2 = pthis->GetQVal(site, nodeAnces);
                if( prob2 > probMaxPath )
                {
                    probMaxPath = prob2;
                }
                if( nodeAnces == ptree->GetRoot() )
                {
                    break;
                }
                else
                {
                    nodeAnces = ptree->GetParent(nodeAnces);
                }
            }
        }
    }
    
    // Init M2
    for(int site=posStart; site<=posEnd; ++site)
    {
//cout << "site: " << site << endl;
        // do iteration over each node from bottom up
        for(int node=0; node<ptree->GetTotNodesNum(); ++node)
        {
            (*pTblM2)[site][node][0] = MAX_NEG_DOUBLE_VAL;
            if( node == ptree->GetRoot() )
            {
                continue;
            }
            
            // trace up until reaching the root
            int nodeAnces = ptree->GetParent( node );
            int nodeAncesIndex = 1;
            int nodeAncesBelow = node;
            double probMaxPath = MAX_NEG_DOUBLE_VAL;
            while(nodeAnces >= 0)
            {
                //
                (*pTblM2)[site][node][nodeAncesIndex++] = probMaxPath;
//cout << "set M2: node:" << node << ", nodeAnces: " << nodeAnces << " to : " << probMaxPath << endl;
                if( nodeAnces == ptree->GetRoot() )
                {
                    break;
                }
                else
                {
                    nodeAncesBelow = nodeAnces;
                    nodeAnces = ptree->GetParent(nodeAnces);
                }
                // get the side chain at nodeAnces
                int nodeSide = ptree->GetLeftDescendant(nodeAncesBelow);
                if( pthis->IsNodeAncestralTo( nodeSide, node) )
                {
                    nodeSide = ptree->GetRightDescendant(nodeAncesBelow);
                }
                //CLT_ASSERT_INFO(nodeSide != nodeAncesBelow, "Fail to find side chain node");
//cout << "nodeside:" << nodeSide << ", node: " << node << ", M0: at side node: " << this->tblM0[site][nodeSide] << endl;
                
                double prob2 = pthis->GetM0Val(site, nodeSide);
                if( prob2 > probMaxPath )
                {
                    probMaxPath = prob2;
                }
            }
        }
    }
}
void CltFastSPRLocalSearch :: InitM0TblMT()
{
//cout << "InitM0TblMT:\n";
    int numItems = GetNumSites();
    int blkStart = 0;
    int numThreadsUse = this->numThreads;
    if( this->numThreads > GetNumSites() )
    {
        numThreadsUse = GetNumSites();
    }
    int blkSize = numItems/numThreadsUse;
    vector<thread *> listPtrThreads;
    for(int t=0; t<numThreadsUse; ++t)
    {
        int blkEnd = blkStart + blkSize - 1;
        if( blkEnd >= numItems  || t == numThreadsUse-1)
        {
            blkEnd = numItems-1;
        }
        // cout << "blkStart: " << blkStart << ", blkEnd: " << blkEnd << " ,blkStart" << blkSize << ", numThread" << numThreads << endl;
        CLT_ASSERT_INFO(blkEnd >= blkStart, "WRONG345");
        // start thread
        //thread *pthr = new thread(UtilsInitM0Tbl, this, &mtree, blkStart, blkEnd, &tblQ, &tblM0, &tblM0a, &(this->genosInput), &tblM1, &tblM2, &tblM10, &tblM8, &tblM9, &tblM11 );
        thread *pthr = new thread(UtilsInitM0Tbl, this, &mtree, blkStart, blkEnd, &tblQ, &tblM0, &tblM0a, &(this->genosInput), &tblM1, &tblM2 );
        listPtrThreads.push_back(pthr);
        blkStart += blkSize;
    }
    
    // wait to join
    for(unsigned int j=0; j<listPtrThreads.size(); ++j)
    {
      listPtrThreads[j]->join();
    }
    for(unsigned int j=0; j<listPtrThreads.size(); ++j)
    {
      delete listPtrThreads[j];
    }
    listPtrThreads.clear();
//cout << "InitM1TblMT: multithreading done\n";
}

void CltFastSPRLocalSearch :: InitM1Tbl()
{
    //if( this->numThreads > 1 && GetNumSites() > this->numThreads )
    if( this->numThreads > 1 )
    {
        return;
    }
    this->tblM1.clear();
    this->tblM1.resize( GetNumSites() );
//cout << "InitM1Tbl: " << endl;
    // first iterate over sites
    for(int site=0; site<GetNumSites(); ++site)
    {
//cout << "site: " << site << endl;
        // do iteration over each node from bottom up
        this->tblM1[site].resize(mtree.GetTotNodesNum());
        for(int node=0; node<mtree.GetTotNodesNum(); ++node)
        {
            this->tblM1[site][node].resize( GetNumAncesForNode(node) );
            //this->tblM1[site][node].resize( mtree.GetTotNodesNum() );
            // trace up until reaching the root
            int nodeAnces = node;
            int nodeAncesIndex = 0;
            double probMaxPath = MAX_NEG_DOUBLE_VAL;
            while(nodeAnces >= 0)
            {
                //
                this->tblM1[site][node][nodeAncesIndex++] = probMaxPath;
                //this->tblM1[site][node][nodeAnces] = probMaxPath;
//cout << "Set tblM1: site:" << site << ", node:" << node << ", nodeAncesIndex: " << nodeAncesIndex << ", nodeAnces: " << nodeAnces << ", to: " << probMaxPath << endl;
                double prob2 = this->tblQ[site][nodeAnces];
                if( prob2 > probMaxPath )
                {
                    probMaxPath = prob2;
                }
                
                if( nodeAnces == mtree.GetRoot() )
                {
                    break;
                }
                else
                {
                    nodeAnces = mtree.GetParent(nodeAnces);
                }
            }
        }
    }
}

void CltFastSPRLocalSearch :: InitM2Tbl()
{
    if( this->numThreads > 1 )
    {
        //InitM2TblMT();
        return;
    }
//cout << "^^^^^^^Init M2:\n";
    this->tblM2.clear();
    this->tblM2.resize( GetNumSites() );

    // first iterate over sites
    for(int site=0; site<GetNumSites(); ++site)
    {
        this->tblM2[site].resize(mtree.GetTotNodesNum());
//cout << "site: " << site << endl;
        // do iteration over each node from bottom up
        for(int node=0; node<mtree.GetTotNodesNum(); ++node)
        {
            this->tblM2[site][node].resize( GetNumAncesForNode(node) );
            //this->tblM2[site][node].resize( mtree.GetTotNodesNum() );
            this->tblM2[site][node][0] = MAX_NEG_DOUBLE_VAL;
            if( node == mtree.GetRoot() )
            {
                continue;
            }
            
            // trace up until reaching the root
            int nodeAnces = mtree.GetParent( node );
            int nodeAncesIndex = 1;
            int nodeAncesBelow = node;
            double probMaxPath = MAX_NEG_DOUBLE_VAL;
            while(nodeAnces >= 0)
            {
                //
                this->tblM2[site][node][nodeAncesIndex++] = probMaxPath;
                //this->tblM2[site][node][nodeAnces] = probMaxPath;
//cout << "set M2: node:" << node << ", nodeAncesIndex: " << nodeAncesIndex << ", nodeAnces: " << nodeAnces << " to : " << probMaxPath << endl;
                if( nodeAnces == mtree.GetRoot() )
                {
                    break;
                }
                else
                {
                    nodeAncesBelow = nodeAnces;
                    nodeAnces = mtree.GetParent(nodeAnces);
                }
                // get the side chain at nodeAnces
                int nodeSide = mtree.GetLeftDescendant(nodeAncesBelow);
                if( IsNodeAncestralTo( nodeSide, node) )
                {
                    nodeSide = mtree.GetRightDescendant(nodeAncesBelow);
                }
                //CLT_ASSERT_INFO(nodeSide != nodeAncesBelow, "Fail to find side chain node");
//cout << "nodeside:" << nodeSide << ", node: " << node << ", M0: at side node: " << this->tblM0[site][nodeSide] << endl;
                
                double prob2 = this->tblM0[site][nodeSide];
                if( prob2 > probMaxPath )
                {
                    probMaxPath = prob2;
                }
            }
        }
    }
}


bool CltFastSPRLocalSearch :: IsNodeAncestralTo(int node1, int node2) const
{
    // is node1 ancestral to node2?
    //map<int, set<int> > :: const_iterator it1 = mapListAnces.find(node2);
    //return it1->second.find(node1) != it1->second.end();
    return mapListAnces[node2].find(node1) != mapListAnces[node2].end();
}

int CltFastSPRLocalSearch :: GetNumSites() const
{
    return genosInput.GetNumSites();
}
int CltFastSPRLocalSearch :: GetNumCells() const
{
    return genosInput.GetNumHaps();
}
int CltFastSPRLocalSearch :: GetNumNodesInTree() const
{
    return 2*GetNumCells()-1;
}
std::string CltFastSPRLocalSearch :: ConsTreeFromSetClusters( const std::set<CltPerfPhyCluster> &setClusters ) const
{
    //
    // now construct tree
    CltInfPerfPhyUtils treeBuild;
    map<int, CltPerfPhyCluster> mapPickedClus;
    int s = 0;
    for(set<CltPerfPhyCluster>:: iterator it = setClusters.begin(); it != setClusters.end(); ++it)
    {
        mapPickedClus[s] = *it;
        ++s;
    }
    string strTree = treeBuild.ConsTreeWCombDistClus( this->genosInput, mapPickedClus );
    return strTree;
}


double CltFastSPRLocalSearch :: CalcMaxQCurr() const
{
    //
    double res = 0.0;
    for(int site=0; site<GetNumSites(); ++site )
    {
        res += this->tblM0[site][mtree.GetRoot()];
    }
    return res;
}

bool CltFastSPRLocalSearch :: QuickCheckSPRSrc(int noder, int nodeu, int noderChildOtherSide, double maxQRootCur) const
{
    double qvalPrune = CalcMaxQPrune( noder, nodeu, noderChildOtherSide);
    return qvalPrune > maxQRootCur;    // || qvalRegraft > maxQRootCur;
}

double CltFastSPRLocalSearch :: CalcMaxQPrune(int noder, int nodeu, int noderChildOtherSide) const
{
    return MAX_NEG_DOUBLE_VAL;
}

bool CltFastSPRLocalSearch :: QuickCheckSPRHeu(int noder, int nodeChild, int noderChildOtherSide, double maxQRootCur) const
{
    double qvalPrune = CalcMaxQPruneHeu( noder, nodeChild, noderChildOtherSide);
    return qvalPrune > maxQRootCur;    // || qvalRegraft > maxQRootCur;
}

double CltFastSPRLocalSearch :: CalcMaxQPruneHeu(int noder, int nodeChild, int noderChildOtherSide) const
{
    return MAX_NEG_DOUBLE_VAL;
}


double CltFastSPRLocalSearch :: CalcMaxQPruneSite(int site, int noder, int nodeu) const
{
    return MAX_NEG_DOUBLE_VAL;
}


double CltFastSPRLocalSearch :: CalcMaxQForSPR(int site, int noder, int nodeu, int nodew, int nodev, /*int nodev1,*/ int nodewAnces, int nodevAnces, /*int nodev1Ances, */ int nodevp, int nodevpAnces, int nodeuAnces) const
//double CltFastSPRLocalSearch :: CalcMaxQForSPR(int site, int noder, int nodeu, int nodew, int nodewAnces, int nodeuAnces) const
{
    double prob2 = this->tblM0[site][nodeu];
    double prob3 = this->tblM0[site][nodew];
    double prob4 = this->tblM2[site][nodeu][nodeuAnces];
    double prob5 = this->tblM2[site][nodew][nodewAnces];
    double prob8 = MAX_NEG_DOUBLE_VAL;
    if( nodev != noder)
    {
        if( nodevp != noder )
        {
            prob8 = this->tblM1[site][nodevp][nodevpAnces] - this->tblQ[site][nodeu];
        }
    }
    double prob9 = MAX_NEG_DOUBLE_VAL;
    if( nodew != noder)
    {
        prob9 = this->tblM1[site][nodew][nodewAnces] + this->tblQ[site][nodeu];
    }
    double prob12 = this->tblM0a[site][noder];
    double res = std::max(prob2, std::max(prob3, std::max( prob4, std::max(prob5,std::max(prob8, std::max( prob9, prob12)) ))));
    if( res < 0.0 )
    {
        res = 0.0;
    }
    return res;
}

int CltFastSPRLocalSearch :: GetAncesIndex(int nodeDesc, int nodeAnces) const
{
    std::map<int,int> :: const_iterator it = mapListAncesLookup[nodeDesc].find(nodeAnces);
    CLT_ASSERT_INFO( it != mapListAncesLookup[nodeDesc].end(), "Fail to find ancestor" );
    return it->second;
}

// bounding approach
void CltFastSPRLocalSearch :: PreCalcQBoundForST()
{
    //
    for(int node=0; node<mtree.GetTotNodesNum(); ++node)
    {
        // trace up until reaching the root
        int nodeAnces = node;
        int nodeAncesPre = -1;
        int nodeAncesInd = 0;
        while(nodeAnces >= 0)
        {
            //
            if( nodeAnces != node )
            {
                int nodeSideST = mtree.GetSibling(nodeAncesPre);
                int rootIndex = GetAncesIndex(nodeAnces, mtree.GetRoot());
                for(int site=0; site<GetNumSites(); ++site)
                {
                    double mq = CalcMaxQBoundPrunedST(site, node, nodeAnces, nodeAncesInd-1, nodeSideST, rootIndex);
                    this->tblSPRPruneSTQBounds[node][nodeAncesInd] += mq;
                }
            }
            ++nodeAncesInd;
            
            if( nodeAnces == mtree.GetRoot() )
            {
                break;
            }
            else
            {
                nodeAncesPre = nodeAnces;
                nodeAnces = mtree.GetParent(nodeAnces);
            }
        }
    }
#if 0
    // calculate the largest Q for now
    double maxQ0 = 0.0;
    for(int site=0; site<GetNumSites(); ++site)
    {
        maxQ0 += this->tblM0[site][mtree.GetRoot()];
    }
    cout << "[maxQ]: " << maxQ0 << ".  Computed Q bounds: \n";
    for(int node=0; node<mtree.GetTotNodesNum(); ++node)
    {
        cout << "Node " << node << ": ";
        DumpDoubleVec( this->tblSPRPruneSTQBounds[node] );
    }
    //exit(1);
#endif
}

// bounding the max Q when pruning the subtree rooted at nodeu into a subtree that is rooted at the other child of noder for a site, noderPreIndex: index of child of noder that is ancestral to nodeu
double CltFastSPRLocalSearch :: CalcMaxQBoundPrunedST(int site, int nodeu, int noder, int noderPreIndex, int noderSideST, int rootIndex) const
{
    double res = 0.0;
    CLT_ASSERT_INFO( noderPreIndex >=0 && noderSideST >= 0, "Cannot be negative" );
    //
    double qu = tblQ[site][nodeu];
    //double qconst = std::max( this->tblM0[site][nodeu], std::max( tblQ[site][noder], std::max( this->tblM2[site][noder][rootIndex], this->tblM2[site][nodeu][noderPreIndex+1]  ) ) );
    double qconst = std::max( this->tblM0[site][nodeu], std::max( tblM0a[site][noder], this->tblM2[site][nodeu][noderPreIndex+1] ) );
    res = std::max( qconst, std::max(this->tblM1[site][nodeu][noderPreIndex] - qu, std::max(this->tblM0[site][noderSideST] + qu, this->tblM0[site][noderSideST]) ) );
    return max(res, 0.0);
}

// bounding the max Q when pruning the subtree rooted at nodeu into a subtree that is rooted at the other side of noder for a site, noderPreIndex: index of child of noder that is ancestral to nodeu
double CltFastSPRLocalSearch :: CalcMaxQBoundPrunedSTGen(int site, int nodeu, int noder, int noderPreIndex, int nodew, int rootIndexu, int nodeAncIndexw) const
{
    double res = 0.0;
    CLT_ASSERT_INFO( noderPreIndex >=0 && nodeAncIndexw >= 0, "Cannot be negative" );
    //
    double qu = tblQ[site][nodeu];
    //double qconst = std::max( this->tblM0[site][nodeu], std::max( tblQ[site][noder], std::max( this->tblM2[site][noder][rootIndex], this->tblM2[site][nodeu][noderPreIndex+1]  ) ) );
    double qconst = std::max( this->tblM0[site][nodeu], std::max( tblM0a[site][noder], this->tblM2[site][nodeu][noderPreIndex+1] ) );
    res = std::max( qconst, std::max(this->tblM1[site][nodeu][noderPreIndex+1] - qu, std::max(this->tblM0[site][nodew] + qu, this->tblM0[site][nodew]) ) );
    res = std::max( res, this->tblM2[site][nodew][nodeAncIndexw]  );
    res = std::max( res, this->tblM1[site][nodew][nodeAncIndexw] + qu );
    return max(res, 0.0);
}

double CltFastSPRLocalSearch :: EstQBoundForSPR(int nodeu, int noder, int nodew) const
{
    double res = 0.0;
    int noderAncIndex = GetAncesIndex(nodeu, noder);
    int rootIndex = GetAncesIndex(noder, mtree.GetRoot());
    int nodeAncIndexw = GetAncesIndex(nodew, noder);
    for(int site=0; site<GetNumSites(); ++site)
    {
        res += CalcMaxQBoundPrunedSTGen( site, nodeu, noder, noderAncIndex-1, nodew, rootIndex, nodeAncIndexw );
    }
    return res;
}

// Recursively search for better SPR within a target tree to regraft
double CltFastSPRLocalSearch :: FindBestRegraft(int nodeu, int noder, int nodew, double qMaxCur, int &nodeSTRegraftOpt)
{
    //
    nodeSTRegraftOpt = -1;      // set to no-result for now
    
    // calc a quick bound; if not better than current one, stop
    double qbound = EstQBoundForSPR(nodeu, noder, nodew);
    //const double MIN_INC = log(1.00001);
    const double MIN_INC = 0.0;
    if( qbound <= qMaxCur + MIN_INC )
    {
        return MAX_NEG_DOUBLE_VAL;
    }
    
    // first calc the regraft to nodew's maxQ
    double maxQw = CalcMaxQForSPRImp(nodeu, noder, nodew);
    nodeSTRegraftOpt = nodew;

    // if it is a leaf, just return its SPR value
    if( mtree.IsLeaf(nodew) == false )
    {
        int cn1 = mtree.GetLeftDescendant(nodew);
        int cn2 = mtree.GetRightDescendant(nodew);
        int pruneST1 = -1, pruneST2 = -1;
        double maxQcn1 = FindBestRegraft(nodeu, noder, cn1, std::max(qMaxCur, maxQw), pruneST1);
        if( maxQcn1 > maxQw )
        {
            maxQw = maxQcn1;
            nodeSTRegraftOpt = pruneST1;
        }
        double maxQcn2 = FindBestRegraft(nodeu, noder, cn2, std::max(qMaxCur, maxQw), pruneST2);
        if( maxQcn2 > maxQw )
        {
            maxQw = maxQcn2;
            nodeSTRegraftOpt = pruneST2;
        }
    }
    //CLT_ASSERT_INFO( nodeSTRegraftOpt >=0, "Fail to find regraft" );
    return maxQw;
}

// non-recursive version of FindBestRegraft
double CltFastSPRLocalSearch :: FindBestRegraftNoRec(int nodeu, int noder, int noderDesc, double qMaxCur, int &nodeSTRegraftOpt)
{
    //
    nodeSTRegraftOpt = -1;      // set to no-result for now
    
    // create a queue of subtrees to evaluate
    stack<int> queueSTsRegraft;
    queueSTsRegraft.push(noderDesc);
    
    double maxQSoFar = qMaxCur;
    
    // process until no STs to process
    while( queueSTsRegraft.empty() == false )
    {
        int nodew = queueSTsRegraft.top();
        queueSTsRegraft.pop();
        
        // calc a quick bound; if not better than current one, stop
        double qbound = EstQBoundForSPR(nodeu, noder, nodew);
        //const double MIN_INC = log(1.00001);
        const double MIN_INC = 0.0;
        if( qbound <= maxQSoFar + MIN_INC )
        {
            // donot go down this subtree
            continue;
        }
        
        // first calc the regraft to nodew's maxQ
        double maxQw = CalcMaxQForSPRImp(nodeu, noder, nodew);
        int nodeSTRegraftOptStep = nodew;
        
        if( maxQw > maxQSoFar )
        //if( maxQw > maxQSoFar + MIN_INC )
        {
            maxQSoFar = maxQw;
            nodeSTRegraftOpt = nodeSTRegraftOptStep;
        }
        // if it is a leaf, just return its SPR value
        if( mtree.IsLeaf(nodew) == false )
        {
            int cn1 = mtree.GetLeftDescendant(nodew);
            int cn2 = mtree.GetRightDescendant(nodew);
            queueSTsRegraft.push(cn1);
            queueSTsRegraft.push(cn2);
        }
    }
    //CLT_ASSERT_INFO( nodeSTRegraftOpt >=0, "Fail to find regraft" );
    return maxQSoFar;
}

double CltFastSPRLocalSearch :: CalcMaxQForSPRImp(int nodeu, int noder, int nodew) const
{
    int nodev = mtree.GetParent(nodeu);
    //int nodev1 = mtree.GetSibling(nodeu);
    int nodewAnces = GetAncesIndex(nodew, noder);
    int nodevAnces = GetAncesIndex(nodev, noder);
    //int nodev1Ances = GetAncesIndex(nodev1, noder);
    int nodeuAnces = GetAncesIndex(nodeu, noder);
    int nodevp = -1;
    int nodevpAnces = -1;
    if( nodev != noder)
    {
        nodevp = mtree.GetParent(nodev);
        nodevpAnces = GetAncesIndex(nodevp, noder);
    }
    double probMaxStep = 0.0;
    for(int site=0; site<GetNumSites(); ++site)
    {
        double probs = CalcMaxQForSPR(site, noder, nodeu, nodew, nodev, /*nodev1,/*/ nodewAnces, nodevAnces, /*nodev1Ances,*/ nodevp, nodevpAnces, nodeuAnces);
        //cout << "Max Q value for SPR: site:" << site << ", noder:" << noder << ", nodeu:" << nodeu << ", nodew:" << nodew << ", v,v1,wa,va,v1a " << nodev << "," << nodev1 << "," << nodewAnces << "," << nodevAnces << "," << nodev1Ances << " is " << probs << endl;
        probMaxStep += probs;
    }
    return probMaxStep;
}

// calc max Q for a SPR where subtree is pruned to be as sibling of an ancestral node (a special case of SPR)
double CltFastSPRLocalSearch :: CalcMaxQForSPRAncesImp(int nodeu, int noder) const
{
//cout << "CalcMaxQForSPRAncesImp: nodeu: " << nodeu << ", noder: " << noder << endl;
    // assume: noder != nodeu and noder != parent(nodeu)
    int nodev = mtree.GetParent(nodeu);
    
    if( nodeu == noder || nodev == noder)
    {
        return MAX_NEG_DOUBLE_VAL;
    }
    int nodeuAnces = GetAncesIndex(nodeu, noder);
    int nodevp = -1;
    int nodevpAnces = -1;
    nodevp = mtree.GetParent(nodev);
    nodevpAnces = GetAncesIndex(nodevp, noder);
    int noderSib = -1;
    if( noder != mtree.GetRoot() )
    {
        noderSib = mtree.GetSibling(noder);
    }
    // child of noder that is on the other side
    int nodeSide = -1;
    if( mtree.IsLeaf(noder) == false && noder != nodeu)
    {
        nodeSide = mtree.GetLeftDescendant(noder);
        if( IsNodeAncestralTo( nodeSide, nodeu ) )
        {
            nodeSide = mtree.GetRightDescendant(noder);
        }
    }
    (void)noderSib;
    double probMaxStep = 0.0;
    for(int site=0; site<GetNumSites(); ++site)
    {
        double maxQSite = std::max(0.0, this->tblM0[site][nodeu]);
        maxQSite = std::max(maxQSite, this->tblM0a[site][noder]);
        if( nodeSide >= 0 )
        {
            maxQSite = std::max(maxQSite, this->tblM0[site][nodeSide]);
        }
        maxQSite = std::max(maxQSite, this->tblM2[site][nodeu][nodeuAnces]);
        double maxAncPath = this->tblQ[site][noder];
        if( nodevp != noder )
        {
            maxAncPath = std::max(maxAncPath, this->tblM1[site][nodevp][nodevpAnces]);
        }
        maxQSite = std::max(maxQSite, maxAncPath - this->tblQ[site][nodeu]);
        probMaxStep += maxQSite;
    }
    return probMaxStep;
}

// **************************************************************
// Fast rSPR local search to find opt tree

// default search opt parameters
const int DEF_MAX_NUM_ITERS = 1000;
//const int DEF_MAX_MULTI_SPRS_MOVES = 0;
const double DEF_THRES_PROB_INC = log(1.00001);

CltFastSPRLocalSearchLoop :: CltFastSPRLocalSearchLoop(const CltGenGenotypeMat &genosInputIn, const string &strTreeInitIn /*const CltPerfPhyGuideTree &treeGuideIn*/) : genosInput(genosInputIn), strTreeInit(strTreeInitIn), /*treeGuide(treeGuideIn),*/ minProbInc(DEF_THRES_PROB_INC), maxIters(DEF_MAX_NUM_ITERS), numThreads(1), /*maxMultiSPRsMoves(DEF_MAX_MULTI_SPRS_MOVES), */ fHeu(true), heuFracSPR(1.0), thresSPRDrop(100), fVerbose(false)
{
}
double CltFastSPRLocalSearchLoop :: FindOpt(string &strTreeOpt)
{
    return FindOpt2(strTreeOpt);
}

double CltFastSPRLocalSearchLoop :: FindOpt2(string &strTreeOpt)
{
    // TEST, don't do multiple moves for now
    return FindOpt2Multi(strTreeOpt);
#if 0
    // now adjust by the overall prob(allele=0)
    // strTreeOpt: already initialzed with the initial tree
    //double sumLogprobAllele0 = this->genosInput.CalcSumLogProbAllele0All();
//cout << "sum of log prob allele 0 = " << sumLogprobAllele0 << endl;
//cout << "FindOpt...\n";
    //
    CltFastSPRLocalSearch treeSearchCur(this->genosInput, /*this->treeGuide, */ this->strTreeInit, this->numThreads );
    treeSearchCur.SetHeuristicMode( this->fHeu, this->heuFracSPR, this->thresSPRDrop );
    //double probMaxCurr = treeSearchCur.CalcCurrMaxProb();
    double probMaxCurr = treeSearchCur.GetCurrMaxProb();
    //cout << "Initial SPR log-likelihood: " << probMaxCurr << endl;
//cout << "Initial max Q value : " << probMaxCurr << endl;
    
    // keep track for each SPR source, the maximum changed prob it can get
    int numHaps = this->genosInput.GetNumHaps();
    vector<double> mapMaxProbSPRSrc( 2*numHaps ), mapMaxProbSPRDest(2*numHaps);
    for(int i=0; i<2*numHaps; ++i)
    {
        mapMaxProbSPRSrc[i] = MAX_NEG_DOUBLE_VAL;
        mapMaxProbSPRDest[i] = MAX_NEG_DOUBLE_VAL;
    }
    //set<int> setLowPerformerSrc;
    
    //probMaxCurr += sumLogprobAllele0;
    
    MarginalTree mTreeCurr;
    treeSearchCur.GetCurrTree(mTreeCurr);
    
    //double score0 = ScoreTree(mTreeCurr);
    //cout << "(INITIIAL tree: Re-computing log-likelihood: " << score0 << endl;
    
    // now start SPR local search
    //bool fMultiModeEnabled = true;
    int numIters = 0;
    
    while(++numIters <= this->maxIters)
    {
//cout << "**** Current max prob: " << probMaxCurr << "    treeSearchCur: ";
//cout << mTreeCurr.GetNewickNoBrLen() << endl;
        // search for opt
        int nodeSPRSrc, nodeSPRDest, nodeLCA;
        double probMaxStep = treeSearchCur.GetOpt1SPRMove3(nodeSPRSrc, nodeSPRDest, nodeLCA, NULL );
//cout << "Done with 1-SPR neighborhood search\n";
        
        // adjust
        //probMaxStep += sumLogprobAllele0;
        
        if( probMaxStep < probMaxCurr + this->minProbInc)
        {
            //cout << "SPR: cannot improve.\n";
            break;
        }
        
        probMaxCurr = probMaxStep;
        // move to the next
        //cout << "Prior to SPR: tree = " << mTreeCurr.GetNewickNoBrLen() << endl;
        //mTreeCurr.Dump();
        //double scorep = ScoreTree(mTreeCurr);
        //cout << "(Before SPR: Re-computing log-likelihood: " << scorep << endl;
        //mTreeCurr.Dump();
        
        mTreeCurr.PerformSPR(nodeSPRSrc, nodeSPRDest);
//cout << "AFTER performing 1 SPR: tree is: " << mTreeCurr.GetNewickNoBrLen() << endl;
//mTreeCurr.Dump();
        
        // temp code
        //double score = ScoreTree(mTreeCurr);
        //cout << "Re-computing log-likelihood: " << score << endl;
        
        treeSearchCur.SetInitTree(mTreeCurr);
        treeSearchCur.SetCurrMaxProb( probMaxCurr );
        
        if( fVerbose )
        {
            //cout << "++ 1-rSPR local search: likelihood improved to " << probMaxCurr << endl;
        }
    }
    //cout << "Total number of rSPR local search steps: " << numIters << endl;
    //cout << "**** Maximum log-likelihood: " << probMaxCurr << endl;
    //cout << "Constructed single cell phylogeny: " << mTreeCurr.GetNewickNoBrLen() << endl;
    
    strTreeOpt = mTreeCurr.GetNewickNoBrLen();
    
    // now valid to make sure it is indeed the same prob
    //CltPerfPhyGuideTree treeGuidThis;
    //treeGuidThis.InitDecAll(strTreeOpt);
    //CltFastSPRLocalSearch treeSearchCur2(this->genosInput, treeGuidThis );
    //double probMaxCurr2 = treeSearchCur.CalcCurrMaxProb();
    //probMaxCurr2 += sumLogprobAllele0;
    //cout << "Recomputed log-likelihood: " << probMaxCurr2 << endl;
    
    return probMaxCurr;
#endif
}

double CltFastSPRLocalSearchLoop :: FindOpt2Multi(string &strTreeOpt)
{
    //
    CltFastSPRLocalSearch treeSearchCur(this->genosInput,this->strTreeInit, this->numThreads );
    //treeSearchCur.SetHeuristicMode( this->fHeu, this->heuFracSPR, this->thresSPRDrop );
    //treeSearchCur.SetHeuristicMode( false, this->heuFracSPR, this->thresSPRDrop );
    //double probMaxCurr = treeSearchCur.CalcCurrMaxProb();
    double probMaxCurr = treeSearchCur.GetCurrMaxProb();
    //cout << "Initial SPR log-likelihood: " << probMaxCurr << endl;
//cout << "Initial max Q value : " << probMaxCurr << endl;
    
    // keep track for each SPR source, the maximum changed prob it can get
    int numHaps = this->genosInput.GetNumHaps();
    
    MarginalTree mTreeCurr;
    treeSearchCur.GetCurrTree(mTreeCurr);
    
    //double score0 = ScoreTree(mTreeCurr);
    //cout << "(INITIIAL tree: Re-computing log-likelihood: " << score0 << endl;
    
    // now start SPR local search
    int numIters = 0;
    
    //set<int> setDropped, setDroppedDest;
    //set<set<int> > setDroppedSrcSTsHist, setDroppedDestSTsHist;
    
    //bool fRetry = false;
    while(++numIters <= this->maxIters)
    {
        if( fVerbose )
        {
            //cout << "++FindOptMulti: iteration " << numIters << ", max prob: " << probMaxCurr << endl;
        }
        
        //vector<set<int> > listDescLavesTaxa;
        //mTreeCurr.ConsDecedentLeavesInfoLabels( listDescLavesTaxa );
        
        // find out all the clades of current ree
        vector<set<int> > listDescLaves;
        mTreeCurr.ConsDecedentLeavesInfo( listDescLaves );
        
//cout << "**** Current max prob: " << probMaxCurr << "    treeSearchCur: ";
//cout << mTreeCurr.GetNewickNoBrLen() << endl;
//mTreeCurr.Dump();
        // search for opt
        int nodeSPRSrc, nodeSPRDest, nodeLCA;
        std::vector<std::pair<int,double> > mapSPRProbs(2*numHaps);
        double probMaxStep = treeSearchCur.GetOpt1SPRMove3(nodeSPRSrc, nodeSPRDest, nodeLCA, &mapSPRProbs);
//cout << "Done with 1-SPR neighborhood search\n";
        //cout << "Set of normal SPR: probMaxStep: " << probMaxStep  << "\n";
        //for(unsigned int jjj=0; jjj<mapSPRProbs.size(); ++jjj)
        //{
        //    cout << "node: " << mapSPRProbs[jjj].first << ": likeli: " << mapSPRProbs[jjj].second << endl;
        //}
        
        // also get the ances special cases
        std::vector<std::pair<int,double> > mapSPRProbsAnc;
        int nodeSPRSrcAnc, nodeLCAAnc;
        double probMaxStepAnc = treeSearchCur.GetOpt1SPRMove3Ances( nodeSPRSrcAnc, nodeLCAAnc, mapSPRProbsAnc );
        //cout << "Set of ancestral SPR: probMaxStepAnc: " << probMaxStepAnc << "\n";
        //for(unsigned int jjj=0; jjj<mapSPRProbsAnc.size(); ++jjj)
        //{
        //    cout << "Ancestor: " << mapSPRProbsAnc[jjj].first << ": likeli: " << mapSPRProbsAnc[jjj].second << endl;
        //}
//exit(1);
        
//cout << "probMaxStep: " << probMaxStep << ", probMaxStepAnc: " << probMaxStepAnc << endl;
        
        // pick the overall better one
        double probMaxStepCombo = std::max(probMaxStep, probMaxStepAnc);
        
        
        // adjust
        //probMaxStep += sumLogprobAllele0;
        
        if( probMaxStepCombo < probMaxCurr + this->minProbInc)
        {
            //cout << "SPR: cannot improve.\n";
            break;
        }
        
        double probMaxCurrPre = probMaxCurr;
        probMaxCurr = probMaxStepCombo;
        if( probMaxStepAnc > probMaxStep )
        {
            nodeSPRSrc = nodeSPRSrcAnc;
            nodeSPRDest = nodeLCAAnc;
//cout << "Using the ancesteral version of SPR: nodeSPRSrcAnc=" << nodeSPRSrcAnc << ", nodeLCAAnc:" << nodeLCAAnc << endl;
        }
        // move to the next
        //cout << "Prior to SPR: tree = " << mTreeCurr.GetNewickNoBrLen() << endl;
        //mTreeCurr.Dump();
        //double scorep = ScoreTree(mTreeCurr);
        //cout << "(Before SPR: Re-computing log-likelihood: " << scorep << endl;
        //mTreeCurr.Dump();
        
        // keep track what STs have been pruned; no duplicate prunning of the same ST is allowed
        //set<int> setPrunedSTs;
        
        mTreeCurr.PerformSPR(nodeSPRSrc, nodeSPRDest);
        //setPrunedSTs.insert(nodeSPRSrc);
        //setDropped.insert(nodeSPRSrc);
//cout << "AFTER performing 1 SPR: tree is: " << mTreeCurr.GetNewickNoBrLen() << endl;
//mTreeCurr.Dump();
        //treeSearchCur.SetInitTree(mTreeCurr);
        //treeSearchCur.SetCurrMaxProb( probMaxCurr );
        
        //set< set<int> > setCladesInSPRs;
        //setCladesInSPRs.insert( listDescLaves[nodeSPRSrc] );
        //setCladesInSPRs.insert( listDescLaves[nodeSPRDest] );
        map<set<int>, int> mapSTToLeaves;
        mTreeCurr.ConsDecedentLeavesInfo2(mapSTToLeaves);
        
        // prepare to score tree
        CltGenGenotypeMat &genosInputUse = const_cast<CltGenGenotypeMat &>(this->genosInput);
        CltPerfPhyProbOnTree phTreeCalc( genosInputUse, mTreeCurr );
        phTreeCalc.PrepareProbMaxQ();
        
        // now perform all possible SPR moves that is good
        int numExtraSPR = 0;
        
        //int numSPREval = 0;
        map<double, vector<pair<int,int> > > mapSPRProbs2;
        const double MIN_INC2 = log(1.01);
        for(int nodeaa = 0; nodeaa<(int)mapSPRProbs.size(); ++nodeaa)
        {
            if( mapSPRProbs[nodeaa].first < 0 || mapSPRProbs[nodeaa].second < probMaxCurrPre + MIN_INC2 )
            {
                continue;
            }
            //cout << "extra SPR: max prob " << mapSPRProbs[nodeaa].second << ", nodeaa:" << nodeaa << ", dest:" << mapSPRProbs[nodeaa].first  << endl;
            mapSPRProbs2[mapSPRProbs[nodeaa].second].push_back( std::make_pair( nodeaa, mapSPRProbs[nodeaa].first ) );
            //++numSPREval;
        }
        // add the second version
        //int numAdded2 = 0;
        for(int nodeaa = 0; nodeaa<(int)mapSPRProbsAnc.size(); ++nodeaa)
        {
            if( mapSPRProbsAnc[nodeaa].first < 0 || mapSPRProbsAnc[nodeaa].second < probMaxCurrPre + MIN_INC2 )
            {
                continue;
            }
            //cout << "extra SPR: max prob " << mapSPRProbs[nodeaa].second << ", nodeaa:" << nodeaa << ", dest:" << mapSPRProbs[nodeaa].first  << endl;
            mapSPRProbs2[mapSPRProbsAnc[nodeaa].second].push_back( std::make_pair( nodeaa, mapSPRProbsAnc[nodeaa].first ) );
            //++numSPREval;
            //++numAdded2;
        }
//cout << "Type-2 SPR added: " << numAdded2 << endl;

        if( fVerbose )
        {
            //cout << "Number of extra SPRs to evaluate: " << numSPREval << endl;
        }
//cout << "Current tree: " << mTreeCurr.GetNewickSorted(false) << endl;
//#if 0
        // now work the way back
        //int numExtraCand = 0, numExtraBad = 0;
        for( map<double, vector<pair<int,int> > > :: reverse_iterator it22 = mapSPRProbs2.rbegin(); it22 != mapSPRProbs2.rend(); ++it22 )
        {
            //if( it22->first <= probMaxCurrPre )
            //{
            //    break;
            //}
            
            for(vector<pair<int,int> > :: iterator it23 = it22->second.begin(); it23 != it22->second.end(); ++it23)
            {
                int nodeSrcStep = it23->first, nodeDestStep = it23->second;
                
                //if(setPrunedSTs.find(nodeSrcStep) != setPrunedSTs.end() )
                //{
                //    continue;
                //}
                
                // get their subtrees
                set<int> ssSrc = listDescLaves[nodeSrcStep];
                set<int> ssDest = listDescLaves[nodeDestStep];
                // find the STs for these in the current tree
                map<set<int>, int> :: iterator itt4 = mapSTToLeaves.find(ssSrc);
                if( itt4 == mapSTToLeaves.end() )
                {
                    continue;
                }
                map<set<int>, int> :: iterator itt5 = mapSTToLeaves.find(ssDest);
                if( itt5 == mapSTToLeaves.end() )
                {
                    continue;
                }
                int nodeSrc2 = itt4->second, nodeDest2 = itt5->second;
                if( mTreeCurr.GetSibling(nodeSrc2) == nodeDest2 )
                {
                    continue;
                }
//cout << "Evaluating source: " << nodeSrc2 << ", dest: " << nodeDest2 << ", source subtree: ";
//DumpIntSet(ssSrc);
//cout << "   dest subtree: ";
//DumpIntSet(ssDest);
                // now try to perform the rSPR (on a copy of current tree)
                MarginalTree mTreeCurrCopy = mTreeCurr;
                mTreeCurrCopy.PerformSPR(nodeSrc2, nodeDest2);
                double score2 = ScoreTree(mTreeCurrCopy, &phTreeCalc);
                //++numExtraCand;
                // TEST: use larger threshold
                const double THRES_MIN_INC = log(1.001);
                if( score2 > probMaxCurr + THRES_MIN_INC )
                {
                    // take it
                    if( fVerbose )
                    {
                        //cout << "----- Taking one extra SPR move: src subtree: likelihood improved to: " << score2 << endl;
                    }
                    ++numExtraSPR;
                    probMaxCurr = score2;
                    mTreeCurr.PerformSPR(nodeSrc2, nodeDest2);
                    //treeSearchCur.SetInitTree(mTreeCurr);
                    //treeSearchCur.SetCurrMaxProb( probMaxCurr );
                    mTreeCurr.ConsDecedentLeavesInfo2(mapSTToLeaves);
                    // testing: 01/30/24
                    //phTreeCalc.PrepareProbMaxQ();
                    
                    // remember we have performed SPR on this ST
                    //setPrunedSTs.insert(nodeSrcStep);
                    //setDropped.insert(nodeSrcStep);
#if 0
                    double scoreRecalc = ScoreTree(mTreeCurr);
                    CLT_ASSERT_INFO( std::fabs(scoreRecalc-probMaxCurr) < 0.01, "Wrong in additional SPRs" );
                    //cout << "Re-computing log-likelihood: " << score << endl;
#endif
                    
//cout << "After extra SPR move: tree is: " << mTreeCurr.GetNewickSorted(false) << endl;
                }
                else
                {
                    //++numExtraBad;
                }
            }
        }
//cout << "numExtraCand: " << numExtraCand << ", numExtraBad: " << numExtraBad << endl;
        
        // update search
        treeSearchCur.SetInitTree(mTreeCurr);
        treeSearchCur.SetCurrMaxProb( probMaxCurr );
        
        if( fVerbose && numExtraSPR > 0 )
        {
            //cout << "Number of extra SPR moves taken: " << numExtraSPR << endl;
        }
//#endif
        // temp code
        //double score = ScoreTree(mTreeCurr);
        //cout << "Re-computing log-likelihood: " << score << endl;
        
        if( fVerbose )
        {
            cout << "++ 1-rSPR local search: likelihood improved to " << probMaxCurr << endl;
        }

//#endif
    }
    //cout << "Total number of rSPR local search steps: " << numIters << endl;
    //cout << "**** Maximum log-likelihood: " << probMaxCurr << endl;
    //cout << "Constructed single cell phylogeny: " << mTreeCurr.GetNewickNoBrLen() << endl;
    
    strTreeOpt = mTreeCurr.GetNewickNoBrLen();
    
    // now valid to make sure it is indeed the same prob
    //CltPerfPhyGuideTree treeGuidThis;
    //treeGuidThis.InitDecAll(strTreeOpt);
    //CltFastSPRLocalSearch treeSearchCur2(this->genosInput, treeGuidThis );
    //double probMaxCurr2 = treeSearchCur.CalcCurrMaxProb();
    //probMaxCurr2 += sumLogprobAllele0;
    //cout << "Recomputed log-likelihood: " << probMaxCurr2 << endl;
    
//cout << "FindOptMulti log-likelihood: " << probMaxCurr << ", tree: " << strTreeOpt << endl;
    
    return probMaxCurr;
}

void CltFastSPRLocalSearchLoop :: FindSPRSrcLoserFrom( const std::map<int, double> &mapSrcScore, const std::set<int> &setAvoided, double frac, std::set<int> &setSrcLosers ) const
{
    // find the bottom frac (say 0.5) of spr candidates that are not faring well
    setSrcLosers.clear();
    vector<pair<double, int> > listPairs;
    for( std::map<int, double> :: const_iterator it = mapSrcScore.begin(); it != mapSrcScore.end(); ++it )
    {
        if( setAvoided.find(it->first) == setAvoided.end() )
        {
            listPairs.push_back(std::make_pair( it->second, it->first ));
        }
    }
    std::sort( listPairs.begin(), listPairs.end() );
    // put the bottom range
    int posLoser = (int)listPairs.size() * (1.0-frac);
    for(int i=0; i<posLoser; ++i)
    {
        setSrcLosers.insert( listPairs[i].second );
    }
}

double CltFastSPRLocalSearchLoop :: ScoreTree(MarginalTree &mtree, CltPerfPhyProbOnTree *pTreeCalc)
{
    if( this->numThreads > 1)
    {
        return ScoreTreeMulti(mtree, pTreeCalc);
    }
//cout << "Score tree: " << treeToScore.GetNewick() << endl;
    //set<pair<CltPerfPhyCluster,CltPerfPhyCluster> > setClusDone;
    //map<pair<CltPerfPhyCluster,CltPerfPhyCluster>, pair<CltPerfPhyCluster,CltPerfPhyCluster> > mapChangedClus;
    double res = 0.0;;
    //CltGenGenotypeMat &genosInputUse = const_cast<CltGenGenotypeMat &>(this->genosInput);
    //CltPerfPhyProbOnTree probTree( genosInputUse, mtree );
    //probTree.PrepareProbMaxQ();
    
    // Note: do we really need the map as above? TBD
    for(int site=0; site<genosInput.GetNumSites(); ++site)
    {
//cout << "ScoreTree: site " << site << endl;
//cout << "Heterozygote clus: ";
//listClusMutsInputHetero[site].Dump();
//cout << "Homozygous clus: ";
//listClusMutsInputHomo[site].Dump();
        //pair<CltPerfPhyCluster,CltPerfPhyCluster> clusChanged;
        //double loglikeliSite = probTree.CalcProbMaxForSite( site, clusChanged.first, clusChanged.second );
        //double loglikeliSite = probTree.CalcProbMaxForSite2( site );
        double loglikeliSite = pTreeCalc->CalcProbMaxForSiteForTree( site, mtree );
        //mapChangedClus[ pp0 ] = clusChanged;
        //listChangedCluster.push_back(clusChanged);
        res += loglikeliSite;
        //setClusDone.insert( pp0 );
//cout << "site: " << site << ", loglikesite: " << loglikeliSite << endl;
//cout << "site prob: " << loglikeliSite << ": clusChanged: ";
//clusChanged.first.Dump();
//cout << "  and ";
//clusChanged.second.Dump();
    }
    return res;
}

static void UtilsScoreTree(CltGenGenotypeMat *pMatIn, MarginalTree *ptree, CltPerfPhyProbOnTree *pProbTree, int blkStart, int blkEnd, double *pProb)
{
//cout << "Score tree: " << treeToScore.GetNewick() << endl;
    //set<pair<CltPerfPhyCluster,CltPerfPhyCluster> > setClusDone;
    //map<pair<CltPerfPhyCluster,CltPerfPhyCluster>, pair<CltPerfPhyCluster,CltPerfPhyCluster> > mapChangedClus;
    double res = 0.0;;
    //CltGenGenotypeMat &genosInputUse = *pMatIn;
    
    // Note: do we really need the map as above? TBD
    for(int site=blkStart; site<=blkEnd; ++site)
    {
//cout << "ScoreTree: site " << site << endl;
//cout << "Heterozygote clus: ";
//listClusMutsInputHetero[site].Dump();
//cout << "Homozygous clus: ";
//listClusMutsInputHomo[site].Dump();
        //pair<CltPerfPhyCluster,CltPerfPhyCluster> clusChanged;
        //double loglikeliSite = pProbTree->CalcProbMaxForSite( site, clusChanged.first, clusChanged.second );
        double loglikeliSite = pProbTree->CalcProbMaxForSiteForTree( site, *ptree );
        //mapChangedClus[ pp0 ] = clusChanged;
        //listChangedCluster.push_back(clusChanged);
        res += loglikeliSite;
        //setClusDone.insert( pp0 );
//cout << "site: " << site << ", loglikesite: " << loglikeliSite << endl;
//cout << "site prob: " << loglikeliSite << ": clusChanged: ";
//clusChanged.first.Dump();
//cout << "  and ";
//clusChanged.second.Dump();
    }
    *pProb = res;
}

double CltFastSPRLocalSearchLoop :: ScoreTreeMulti(MarginalTree &mtree, CltPerfPhyProbOnTree *pTreeCalc)
{
//cout << "ScoreTreeMulti\n";
    CltGenGenotypeMat &genosInputUse = const_cast<CltGenGenotypeMat &>(this->genosInput);
    //CltPerfPhyProbOnTree probTree( genosInputUse, mtree );
    //probTree.PrepareProbMaxQ();
    
    int numItems = genosInputUse.GetNumSites();
    int blkStart = 0;
    int numThreadsUse = this->numThreads;
    if( this->numThreads > genosInputUse.GetNumSites() )
    {
        numThreadsUse = genosInputUse.GetNumSites();
    }
    int blkSize = numItems/numThreadsUse;
    vector<thread *> listPtrThreads;
    vector<double> listProbOut( numThreadsUse );
    for(int t=0; t<numThreadsUse; ++t)
    {
        int blkEnd = blkStart + blkSize - 1;
        if( blkEnd >= numItems  || t == numThreadsUse-1)
        {
            blkEnd = numItems-1;
        }
        CLT_ASSERT_INFO(blkEnd >= blkStart, "WRONG345");
        // start thread
        //thread *pthr = new thread(UtilsInitM0Tbl, this, &mtree, blkStart, blkEnd, &tblQ, &tblM0, &tblM0a, &(this->genosInput), &tblM1, &tblM2, &tblM10, &tblM8, &tblM9, &tblM11 );
        //thread *pthr = new thread(UtilsScoreTree, &genosInputUse, &probTree, blkStart, blkEnd, &listProbOut[t] );
        thread *pthr = new thread(UtilsScoreTree, &genosInputUse, &mtree, pTreeCalc, blkStart, blkEnd, &listProbOut[t] );
        listPtrThreads.push_back(pthr);
        blkStart += blkSize;
    }
    
    // wait to join
    for(unsigned int j=0; j<listPtrThreads.size(); ++j)
    {
      listPtrThreads[j]->join();
    }
    for(unsigned int j=0; j<listPtrThreads.size(); ++j)
    {
      delete listPtrThreads[j];
    }
    listPtrThreads.clear();
    
    double res = 0.0;
    for(unsigned int i=0; i<listProbOut.size(); ++i)
    {
        res += listProbOut[i];
    }
    return res;
}



// **************************************************************
// Fast NNI local search

CltFastNNILocalSearch :: CltFastNNILocalSearch(const CltGenGenotypeMat &genosInputIn, const string &treeInitIn, int nt) : genosInput(genosInputIn), numThreads(nt)
{
//cout << "**CltFastNNILocalSearch:Initial tree: " << strTree << endl;
    ReadinMarginalTreesNewickWLenString(treeInitIn, GetNumCells(), mtree);
    mtree.RearrangeParIncOrder();
    mtree.BuildDescendantInfo();
//cout << "Marginal tree: ";
//mtree.Dump();
    
    Init();
}


void CltFastNNILocalSearch :: Init()
{
    if( this->numThreads > 1)
    {
        InitMT();
        return;
    }
//cout << "CltFastNNILocalSearch: Init\n";
    // store values of Q table
    this->tblQ.clear();
    this->tblQ.resize( GetNumSites() );
    this->tblM0.resize(GetNumSites() );
    //this->tblQMax.resize( GetNumSites() );
    for(int s=0; s<GetNumSites(); ++s)
    {
        this->tblQ[s].resize( mtree.GetTotNodesNum() );
        this->tblM0[s].resize( mtree.GetTotNodesNum() );
    }
    //
    for(int site=0; site<GetNumSites(); ++site)
    {
//cout << "InitQTbl: site:" << site << endl;
        // do a bottom up
        vector<double> listNodeSplitProb;
        // init to be bad
        for(int node=0; node<mtree.GetTotNodesNum(); ++node)
        {
            listNodeSplitProb.push_back( -1.0*HAP_MAX_INT );
        }
        
    //cout << "CalcProbMaxForSiteHap: mtree: " << mtree.GetNewickSorted(false) << endl;
    //mtree.Dump();
        //this->tblQMax[site] = MAX_NEG_DOUBLE_VAL;
        
        for(int node=0; node<mtree.GetTotNodesNum(); ++node)
        {
//cout << "node " << node << endl;
            double logpStep = 0.0;
            if( mtree.IsLeaf(node) )
            {
//cout << "Leaf label: " << mtree.GetLabel(node) << endl;
                // a single leaf in the split
                int lvlbl = mtree.GetLabel(node)-1;
                //cout << "Leaf: " << lvlbl << endl;
                double p0 = this->genosInput.GetGenotypeProbAllele0At(lvlbl, site);
                if( p0 < CLT_VERY_SMALL_FRACTION)
                {
                    p0 = CLT_VERY_SMALL_FRACTION;
                }
                else if( p0 > 1.0-CLT_VERY_SMALL_FRACTION)
                {
                    p0 = 1.0-CLT_VERY_SMALL_FRACTION;
                }
                logpStep = log((1-p0)/p0);
                
                this->tblM0[site][node] = logpStep;
//cout << "Set leaf " << node << " log prob to: " << logpStep << ", p0=" << p0 << endl;
            }
            else
            {
                // get the two children and add them up
                int childLeft = mtree.GetLeftDescendant(node);
                int childRight = mtree.GetRightDescendant(node);
    //cout << "node: " << node << ", childLeft: " << childLeft << ", childRight: " << childRight << endl;
                //cout << "childLeft: " << childLeft << ", right: " << childRight << endl;
                
                CLT_ASSERT_INFO( listNodeSplitProb[childLeft] > -1.0*HAP_MAX_INT, "Bad left-c" );
                CLT_ASSERT_INFO( listNodeSplitProb[childRight] > -1.0*HAP_MAX_INT, "Bad right1-c" );
                logpStep = listNodeSplitProb[childLeft] + listNodeSplitProb[childRight];
                
                this->tblM0[site][node] = logpStep;
                this->tblM0[site][node] = std::max(this->tblM0[site][node], this->tblM0[site][childLeft] );
                this->tblM0[site][node] = std::max(this->tblM0[site][node], this->tblM0[site][childRight] );
//cout << "node: " << node << ", prob: " << logpStep << ", childLeft: " << childLeft << ", childRight: " << childRight << endl;
            }
//cout << "log prob: " << logpStep << " for node: " << node << endl;
            listNodeSplitProb[node] = logpStep;
            
            //if( logpStep > this->tblQMax[site] )
            //{
            //    this->tblQMax[site] = logpStep;
            //}
        }
        
        // save the probs
        this->tblQ[site] = listNodeSplitProb;
    }
    
    // now init M1 table.
    this->tblM1.resize(GetNumSites());
    for(int site=0; site<GetNumSites(); ++site)
    {
//cout << "Init tblM1: " << site << endl;
        // start from root down to leaf
        // for root, set to the smallest log-prob
        this->tblM1[site].resize(GetNumNodesInTree());
        tblM1[site][mtree.GetRoot()] = MAX_NEG_DOUBLE_VAL;
        for(int node=GetNumNodesInTree()-2; node >=0; --node )
        {
            int nodeSib = mtree.GetSibling(node);
            int nodePar = mtree.GetParent(node);
            CLT_ASSERT_INFO(nodeSib >= 0, "Fail to find sibling");
            CLT_ASSERT_INFO(nodePar >= 0, "Fail to find parent");
            tblM1[site][node] = std::max( this->tblQ[site][nodePar], tblM0[site][nodeSib] );
            tblM1[site][node] = std::max( this->tblM1[site][node], tblM1[site][nodePar]  );
        }
    }
#if 0
    cout << "****** TblQ: \n";
    for(int site=0; site<GetNumSites(); ++site)
    {
        DumpDoubleVec(this->tblQ[site]);
    }
    cout << "****** TblM0: \n";
    for(int site=0; site<GetNumSites(); ++site)
    {
        DumpDoubleVec(this->tblM0[site]);
    }
    cout << "****** TblM1: \n";
    for(int site=0; site<GetNumSites(); ++site)
    {
        DumpDoubleVec(this->tblM1[site]);
    }
#endif
}

static void UtilsInitMTProc(MarginalTree *ptree, const CltGenGenotypeMat *pgenosInput, int siteStart, int siteEnd, int numSites, vector<std::vector<double> > *pTblQ, vector<std::vector<double> > *pTblM0, vector<std::vector<double> > *pTblM1 )
{
    //
    for(int site=siteStart; site<=siteEnd; ++site)
    {
//cout << "InitQTbl: site:" << site << endl;
        // do a bottom up
        vector<double> listNodeSplitProb;
        // init to be bad
        for(int node=0; node<ptree->GetTotNodesNum(); ++node)
        {
            listNodeSplitProb.push_back( -1.0*HAP_MAX_INT );
        }
        
    //cout << "CalcProbMaxForSiteHap: mtree: " << mtree.GetNewickSorted(false) << endl;
    //mtree.Dump();
        //this->tblQMax[site] = MAX_NEG_DOUBLE_VAL;
        
        for(int node=0; node<ptree->GetTotNodesNum(); ++node)
        {
//cout << "node " << node << endl;
            double logpStep = 0.0;
            if( ptree->IsLeaf(node) )
            {
//cout << "Leaf label: " << mtree.GetLabel(node) << endl;
                // a single leaf in the split
                int lvlbl = ptree->GetLabel(node)-1;
                //cout << "Leaf: " << lvlbl << endl;
                double p0 = pgenosInput->GetGenotypeProbAllele0At(lvlbl, site);
                if( p0 < CLT_VERY_SMALL_FRACTION)
                {
                    p0 = CLT_VERY_SMALL_FRACTION;
                }
                else if( p0 > 1.0-CLT_VERY_SMALL_FRACTION)
                {
                    p0 = 1.0-CLT_VERY_SMALL_FRACTION;
                }
                logpStep = log((1-p0)/p0);
                
                (*pTblM0)[site][node] = logpStep;
//cout << "Set leaf " << node << " log prob to: " << logpStep << ", p0=" << p0 << endl;
            }
            else
            {
                // get the two children and add them up
                int childLeft = ptree->GetLeftDescendant(node);
                int childRight = ptree->GetRightDescendant(node);
    //cout << "node: " << node << ", childLeft: " << childLeft << ", childRight: " << childRight << endl;
                //cout << "childLeft: " << childLeft << ", right: " << childRight << endl;
                
                CLT_ASSERT_INFO( listNodeSplitProb[childLeft] > -1.0*HAP_MAX_INT, "Bad left-d" );
                CLT_ASSERT_INFO( listNodeSplitProb[childRight] > -1.0*HAP_MAX_INT, "Bad right1-d" );
                logpStep = listNodeSplitProb[childLeft] + listNodeSplitProb[childRight];
                
                (*pTblM0)[site][node] = logpStep;
                (*pTblM0)[site][node] = std::max( (*pTblM0)[site][node], (*pTblM0)[site][childLeft] );
                (*pTblM0)[site][node] = std::max((*pTblM0)[site][node], (*pTblM0)[site][childRight] );
//cout << "node: " << node << ", prob: " << logpStep << ", childLeft: " << childLeft << ", childRight: " << childRight << endl;
            }
//cout << "log prob: " << logpStep << " for node: " << node << endl;
            listNodeSplitProb[node] = logpStep;
            
            //if( logpStep > this->tblQMax[site] )
            //{
            //    this->tblQMax[site] = logpStep;
            //}
        }
        
        // save the probs
        (*pTblQ)[site] = listNodeSplitProb;
    }
    
    // now init M1 table.
    for(int site=siteStart; site<=siteEnd; ++site)
    {
//cout << "Init tblM1: " << site << endl;
        // start from root down to leaf
        // for root, set to the smallest log-prob
        (*pTblM1)[site][ptree->GetRoot()] = MAX_NEG_DOUBLE_VAL;
        for(int node=ptree->GetTotNodesNum()-2; node >=0; --node )
        {
            int nodeSib = ptree->GetSibling(node);
            int nodePar = ptree->GetParent(node);
            CLT_ASSERT_INFO(nodeSib >= 0, "Fail to find sibling");
            CLT_ASSERT_INFO(nodePar >= 0, "Fail to find parent");
            (*pTblM1)[site][node] = std::max( (*pTblQ)[site][nodePar], (*pTblM0)[site][nodeSib] );
            (*pTblM1)[site][node] = std::max( (*pTblM1)[site][node], (*pTblM1)[site][nodePar]  );
        }
    }
}

void CltFastNNILocalSearch :: InitMT()
{
//cout << "CltFastNNILocalSearch: Init\n";
    // store values of Q table
    this->tblQ.clear();
    this->tblQ.resize( GetNumSites() );
    this->tblM0.resize(GetNumSites() );
    this->tblM1.resize(GetNumSites());
    //this->tblQMax.resize( GetNumSites() );
    for(int s=0; s<GetNumSites(); ++s)
    {
        this->tblQ[s].resize( mtree.GetTotNodesNum() );
        this->tblM0[s].resize( mtree.GetTotNodesNum() );
        this->tblM1[s].resize( mtree.GetTotNodesNum() );
    }
    int numThreadsUse = this->numThreads;
    if( numThreadsUse > GetNumSites() )
    {
        numThreadsUse = GetNumSites();
    }
    int blkSize = GetNumSites()/numThreadsUse;
    int blkStart = 0;
    vector<thread *> listPtrThreads;
    for(int t=0; t<numThreadsUse; ++t)
    {
        int blkEnd = blkStart + blkSize - 1;
        if( blkEnd >= GetNumSites()  || t == numThreadsUse-1)
        {
            blkEnd = GetNumSites()-1;
        }
        CLT_ASSERT_INFO(blkEnd >= blkStart, "WRONG345");
        // start thread
        thread *pthr = new thread(UtilsInitMTProc, &mtree, &genosInput, blkStart, blkEnd, GetNumSites(), &tblQ, &tblM0, &tblM1);
        listPtrThreads.push_back(pthr);
        blkStart += blkSize;
    }
    
    // wait to join
    for(unsigned int j=0; j<listPtrThreads.size(); ++j)
    {
      listPtrThreads[j]->join();
    }
    for(unsigned int j=0; j<listPtrThreads.size(); ++j)
    {
      delete listPtrThreads[j];
    }
    listPtrThreads.clear();

#if 0
    cout << "****** TblQ: \n";
    for(int site=0; site<GetNumSites(); ++site)
    {
        DumpDoubleVec(this->tblQ[site]);
    }
    cout << "****** TblM0: \n";
    for(int site=0; site<GetNumSites(); ++site)
    {
        DumpDoubleVec(this->tblM0[site]);
    }
    cout << "****** TblM1: \n";
    for(int site=0; site<GetNumSites(); ++site)
    {
        DumpDoubleVec(this->tblM1[site]);
    }
#endif
}


double CltFastNNILocalSearch :: CalcCurrMaxProb(std::string &strNNIBestTree) const
{
    //if(this->numThreads > 1 && GetNumNodesInTree() > this->numThreads )
    if(this->numThreads > 1 )
    {
        return CalcCurrMaxProbMT(strNNIBestTree);
    }
    
    //
    double logProbMaxNNI = MAX_NEG_DOUBLE_VAL;
    int nodeNNI = -1, nodeNNIDest = -1;;
    for(int node=0; node<GetNumNodesInTree(); ++node)
    {
        if( node == mtree.GetRoot() )
        {
            continue;
        }
        int nodePar = mtree.GetParent(node);
        if( nodePar == mtree.GetRoot() )
        {
            continue;
        }
        int nodeParSib =mtree.GetSibling(nodePar);
        int nodeSib = mtree.GetSibling(node);
        CLT_ASSERT_INFO(nodeParSib >= 0, "Fail to find sibling of parent node");
        CLT_ASSERT_INFO(nodeSib >=0, "Fail to find sibling of node");
        //
//cout << "--NNI: node:" << node << ", sibliing: " << nodeParSib << endl;
        double logProbNewNode = 0.0;
        for(int site=0; site<GetNumSites(); ++site)
        {
            double probMaxNode = this->tblQ[site][node] + this->tblQ[site][nodeParSib];
            double probSub1 = this->tblM0[site][node];
            double probSub = std::max(probSub1, this->tblM0[site][nodeSib]);
            double maxProbStep = std::max(probMaxNode, probSub);
            //double maxProbStep2 = std::max(maxProbStep, this->tblM0[site][nodeParSib]);
            double probPar = this->tblM1[site][nodePar];
            maxProbStep = std::max(maxProbStep, probPar);
            
            // finally if the result is not better than all-0, use all-0. That is, if max is smaller than 0, use 0
            if( 0.0 > maxProbStep )
            {
//cout << "**** TAKING all-0 option at site: " << site << endl;
                maxProbStep = 0.0;
            }
            
            logProbNewNode += maxProbStep;
//cout << "max prob at site: " << site << ": " << maxProbStep << "  probMaxNode:" << probMaxNode << ", probSub:" << probSub << ", probPar:" << probPar << ", max BEFORE NNI: " << this->tblM0[site][mtree.GetRoot()] << endl;
        }
        if( logProbMaxNNI + DEF_THRES_PROB_INC  < logProbNewNode )
        {
//cout << "Higher NNI: nodeNNI: " << node << ", NNI dest:" << nodeParSib << ", logProbNewNode: " << logProbNewNode << endl;
            logProbMaxNNI = logProbNewNode;
            nodeNNI = node;
            nodeNNIDest = nodeParSib;
        }
    }
    
    // construct current tree
    CLT_ASSERT_INFO(nodeNNI >= 0 && nodeNNIDest >= 0, "Fail to find NNI" );
    MarginalTree mTreeCurr = this->mtree;
    mTreeCurr.PerformSPR(nodeNNI, nodeNNIDest);
    strNNIBestTree = mTreeCurr.GetNewickNoBrLen();
    
    // add on the overall prob of zero for all genotypes
    double prob0All = this->genosInput.CalcSumLogProbAllele0All();
//cout << "ProbZeroAll: " << prob0All << endl;
    double logProbMaxNNIRes = logProbMaxNNI + prob0All;
//cout << "logProbMaxNNIRes: " << logProbMaxNNIRes << ", nodeNNI:" << nodeNNI << ", nodeNNIDest:" << nodeNNIDest << endl;
    
// test code
//double probM0Orig = 0.0;
//for(int site=0; site<GetNumSites(); ++site)
//{
//probM0Orig += this->tblM0[site][mtree.GetRoot()];
//}
//probM0Orig += prob0All;
//cout << "CHECKING: log-likelihood computed by M0 table on original tree: " << probM0Orig << endl;
    
    return logProbMaxNNIRes;
}


static void UtilsFindBestNNIMove( const MarginalTree *ptree, int tindex, int siteStart, int siteEnd, int numNodes, const vector<std::vector<double> > *pTblQ, const vector<std::vector<double> > *pTblM0, const vector<std::vector<double> > *pTblM1, vector<double> *pListProb)
{
    //double logProbMaxNNI = MAX_NEG_DOUBLE_VAL;
    //int nodeNNISrc = -1;
    //int nodeNNIDest = -1;
    for(int node=0; node<numNodes; ++node)
    {
        if( node == ptree->GetRoot() )
        {
            continue;
        }
        int nodePar = ptree->GetParent(node);
        if( nodePar == ptree->GetRoot() )
        {
            continue;
        }
        int nodeParSib =ptree->GetSibling(nodePar);
        int nodeSib = ptree->GetSibling(node);
        CLT_ASSERT_INFO(nodeParSib >= 0, "Fail to find sibling of parent node");
        CLT_ASSERT_INFO(nodeSib >=0, "Fail to find sibling of node");
        //
//cout << "--NNI: node:" << node << ", sibliing: " << nodeParSib << endl;
        double logProbNewNode = 0.0;
        for(int site=siteStart; site<=siteEnd; ++site)
        {
            double probMaxNode = (*pTblQ)[site][node] + (*pTblQ)[site][nodeParSib];
            double probSub1 = (*pTblM0)[site][node];
            double probSub = std::max(probSub1, (*pTblM0)[site][nodeSib]);
            double maxProbStep = std::max(probMaxNode, probSub);
            double probPar = (*pTblM1)[site][nodePar];
            maxProbStep = std::max(maxProbStep, probPar);
            
            // finally if the result is not better than all-0, use all-0. That is, if max is smaller than 0, use 0
            if( 0.0 > maxProbStep )
            {
//cout << "**** TAKING all-0 option at site: " << site << endl;
                maxProbStep = 0.0;
            }
            
            logProbNewNode += maxProbStep;
//cout << "max prob at site: " << site << ": " << maxProbStep << "  probMaxNode:" << probMaxNode << ", probSub:" << probSub << ", probPar:" << probPar << ", max BEFORE NNI: " << this->tblM0[site][mtree.GetRoot()] << endl;
        }
        (*pListProb)[node] = logProbNewNode;
    }
}

double CltFastNNILocalSearch :: CalcCurrMaxProbMT(std::string &strNNIBestTree) const
{
    // split nodes into buckets, each for a thread
    int numThreadsUse = this->numThreads;
    if( GetNumSites() < numThreadsUse )
    {
        numThreadsUse = GetNumSites();
    }
    vector<vector<double> > listNNIProbs(numThreadsUse);
    for(int i=0; i<numThreadsUse; ++i)
    {
        listNNIProbs[i].resize( GetNumNodesInTree() );
        for(int j=0; j<GetNumNodesInTree(); ++j)
        {
            listNNIProbs[i][j] = 0.0;
        }
    }
    int blkSize = GetNumSites()/numThreadsUse;
    int blkStart = 0;
    vector<thread *> listPtrThreads;
    for(int t=0; t<numThreadsUse; ++t)
    {
        int blkEnd = blkStart + blkSize - 1;
        if( blkEnd >= GetNumSites()  || t == numThreadsUse-1)
        {
            blkEnd = GetNumSites()-1;
        }
        CLT_ASSERT_INFO(blkEnd >= blkStart, "WRONG345");
        // start thread
        thread *pthr = new thread(UtilsFindBestNNIMove, &mtree, t, blkStart, blkEnd, GetNumNodesInTree(), &tblQ, &tblM0, &tblM1, &listNNIProbs[t] );
        listPtrThreads.push_back(pthr);
        blkStart += blkSize;
    }
    
    // wait to join
    for(unsigned int j=0; j<listPtrThreads.size(); ++j)
    {
      listPtrThreads[j]->join();
    }
    for(unsigned int j=0; j<listPtrThreads.size(); ++j)
    {
      delete listPtrThreads[j];
    }
    listPtrThreads.clear();
    
    // find the best NNI move
    double logProbMaxNNI = MAX_NEG_DOUBLE_VAL;
    int nodeNNI = -1;
    int nodeNNIDest = -1;
    // sum over the main
    vector<double> listNNIProbsSum( GetNumNodesInTree() );
    for(int node=0; node<GetNumNodesInTree(); ++node)
    {
        if( node == this->mtree.GetRoot() )
        {
            continue;
        }
        int nodePar = this->mtree.GetParent(node);
        if( nodePar == this->mtree.GetRoot() )
        {
            continue;
        }
        int nodeParSib =this->mtree.GetSibling(nodePar);
        
        listNNIProbsSum[node] = 0;
        for(int t=0; t<numThreadsUse; ++t )
        {
            listNNIProbsSum[node] += listNNIProbs[t][node];
        }
        if( listNNIProbsSum[node] > logProbMaxNNI + DEF_THRES_PROB_INC )
        //if( listNNIProbsSum[node] > logProbMaxNNI  )
        {
            logProbMaxNNI = listNNIProbsSum[node];
            nodeNNI = node;
            nodeNNIDest = nodeParSib;
        }
    }
    
    // construct current tree
    CLT_ASSERT_INFO(nodeNNI >= 0 && nodeNNIDest >= 0, "Fail to find NNI" );
    MarginalTree mTreeCurr = this->mtree;
    mTreeCurr.PerformSPR(nodeNNI, nodeNNIDest);
    strNNIBestTree = mTreeCurr.GetNewickNoBrLen();
    
    // add on the overall prob of zero for all genotypes
    double prob0All = this->genosInput.CalcSumLogProbAllele0All();
//cout << "ProbZeroAll: " << prob0All << endl;
    double logProbMaxNNIRes = logProbMaxNNI + prob0All;
//cout << "logProbMaxNNIRes: " << logProbMaxNNIRes << ", nodeNNI:" << nodeNNI << ", nodeNNIDest:" << nodeNNIDest << endl;
//cout << "CalcCurrMaxProbMT: \n";
    return logProbMaxNNIRes;
}

int CltFastNNILocalSearch :: GetNumSites() const
{
    return genosInput.GetNumSites();
}
int CltFastNNILocalSearch :: GetNumCells() const
{
    return genosInput.GetNumHaps();
}
int CltFastNNILocalSearch :: GetNumNodesInTree() const
{
    return 2*GetNumCells()-1;
}

// **************************************************************
// Fast re-rooting local search

CltFastRerootLocalSearch :: CltFastRerootLocalSearch(const CltGenGenotypeMat &genosInputIn, const string &strTreeInitIn, int nt) : genosInput(genosInputIn),
    strTreeInit(strTreeInitIn), numThreads(nt)
{
    Init();
}

double CltFastRerootLocalSearch :: CalcCurrMaxProb() const
{
    double probMaxAll = 0.0;
    for(int site=0; site<GetNumSites(); ++site)
    {
        double val = this->tblM0[site][this->mtree.GetRoot()];
        if( val < 0.0 )
        {
            // if no best cut, then we just choose to not to cut
            val = 0.0;
        }
        probMaxAll += val;
    }
    return probMaxAll;
}

void CltFastRerootLocalSearch :: GetCurrTree(MarginalTree &treeOut) const
{
    treeOut = mtree;
}


double CltFastRerootLocalSearch :: GetOptSubtreeReroot( int &nodeSTRootNew, int &nodeST )
{
    // collect candidates
    CollectRerootCands();
    
    if( this->numThreads > 1 && GetNumNodesInTree() > this->numThreads  )
    {
        //
        return GetOptSubtreeRerootMT(nodeSTRootNew, nodeST);
    }
//cout << "GetOptSubtreeReroot: sum of prob 0: " << this->sumLogprobAllele0 << endl;
//cout << "tree: ";
//mtree.Dump();

    // nodeST: the subtree; nodeSTRootNew: a descedant node of nodeST which is the new root
    // best way of rotating the subtree at nodeST so that the resulting Q is max
    vector<pair<int,int> > listRerootCands = this->listCandsReroot;

    vector<double> listProbs( listRerootCands.size() );
    for(unsigned int i=0; i< listRerootCands.size(); ++i)
    {
        //
        int nodeSub = listRerootCands[i].first, node = listRerootCands[i].second;
        int rootIndex = GetAncesIndex(node, mtree.GetRoot());
        int rootSubIndex = GetAncesIndex(nodeSub, mtree.GetRoot());
        int childRootOtherSide = -1;
        if( node != mtree.GetRoot() )
        {
            childRootOtherSide = mtree.GetLeftDescendant(mtree.GetRoot());
            if( this->mapListAnces[node].find(childRootOtherSide) != this->mapListAnces[node].end() )
            {
                childRootOtherSide = mtree.GetRightDescendant(mtree.GetRoot());
            }
        }
        int nodeSubNodeIndex = GetAncesIndex(nodeSub, node);
        
        //
        double probMaxStep = this->sumLogprobAllele0;
        for(int site=0; site<GetNumSites(); ++site)
        {
            double probs = CalcMaxQForReroot(site, node, nodeSub, rootIndex, rootSubIndex, childRootOtherSide, nodeSubNodeIndex);
//cout << "Max Q value for reroot: site:" << site << ", node:" << node << ", nodeSub:" << nodeSub << " is " << probs << endl;
            probMaxStep += probs;
        }
//cout << "noder: " << noder << ", nodeu: " << nodeu << ", nodew: " << nodew << ", probMaxStep: " << probMaxStep << endl;
        listProbs[i] = probMaxStep;
//cout << "Reroot: node:" << node << ", nodeSub:" << nodeSub << " --- max Q value over ALL sites: " << probMaxStep << endl;
    }
    
    // consider all rSPR move
    double probMax = MAX_NEG_DOUBLE_VAL;
    double THRES_MIN_INC = 0.0000001;
    nodeSTRootNew = -1;
    nodeST = -1;
    // find the best move
    for(unsigned int i=0; i<listRerootCands.size(); ++i)
    {
        double probMaxStep = listProbs[i];
        int nodeu = listRerootCands[i].first;
        int noder = listRerootCands[i].second;
        if( probMaxStep > probMax + THRES_MIN_INC )
        {
            probMax = probMaxStep;
            nodeSTRootNew = nodeu;
            nodeST = noder;
        }
    }
//cout << "GetOptSubtreeReroot: listProbs: \n";
//DumpDoubleVec(listProbs);
    // if fail to find SPR, just return the smallest
    if( nodeSTRootNew < 0 || nodeST < 0 )
    {
        cout << "Warning: fail to find re-rootiing move. \n";
        return MAX_NEG_DOUBLE_VAL;
    }
    
//cout << "^^^^^^ Max prob of one rerooting move: " << probMax << ", subtree rooted at:" << nodeST << ", to a new node (within the subtree):" << nodeSTRootNew << endl;
    //
    return probMax;
}
    
static void UtilFastRerootSearch2( CltFastRerootLocalSearch *pthis, int tindex, const std::vector<std::pair<int, int> > *plistRerootCand, unsigned int posStart, unsigned int posEnd, vector<double> *pListProb, vector<int> *pListNodes, vector<int> *pListNodeSTs, double sumLogprobAllele0, MarginalTree *ptree )
{
    //double probMax = MAX_NEG_DOUBLE_VAL;
    //int nodeBest = -1;
    //int nodeSTBest = -1;
    
    for(unsigned int i=posStart; i<= posEnd; ++i)
    {
        //
        double probMaxStep = sumLogprobAllele0;
        int nodeSubStep = (*plistRerootCand)[i].first, nodeStep = (*plistRerootCand)[i].second;
        int rootIndex = pthis->GetAncesIndex(nodeStep, ptree->GetRoot());
        int rootSubIndex = pthis->GetAncesIndex(nodeSubStep, ptree->GetRoot());
        int childRootOtherSide = -1;
        if( nodeStep != ptree->GetRoot() )
        {
            childRootOtherSide = ptree->GetLeftDescendant(ptree->GetRoot());
            //if( pthis->mapListAnces[node].find(childRootOtherSide) != this->mapListAnces[node].end() )
            if( pthis->IsNodeAncestralTo( childRootOtherSide, nodeStep ) )
            {
                childRootOtherSide = ptree->GetRightDescendant(ptree->GetRoot());
            }
        }
        int nodeSubNodeIndex = pthis->GetAncesIndex(nodeSubStep, nodeStep);
        for(int site=0; site<pthis->GetNumSites(); ++site)
        {
            double probs = pthis->CalcMaxQForReroot(site, nodeStep, nodeSubStep, rootIndex, rootSubIndex, childRootOtherSide, nodeSubNodeIndex );
//cout << "Max Q value for SPR: site:" << site << ", noder:" << noder << ", nodeu:" << nodeu << ", nodew:" << nodew << " is " << probs << endl;
            probMaxStep += probs;
        }
        (*pListProb)[i] = probMaxStep;
    }
}

double CltFastRerootLocalSearch :: GetOptSubtreeRerootMT( int &nodeSTRootNew, int &nodeST )
{
    // do multi-threading
//cout << "Start multi-threading...\n";
    
    // nodeST: the subtree; nodeSTRootNew: a descedant node of nodeST which is the new root
    // best way of rotating the subtree at nodeST so that the resulting Q is max
    vector<pair<int,int> > listRerootCands = this->listCandsReroot;

    int numThreadsUse = numThreads;
    if( (int)listRerootCands.size() < numThreadsUse )
    {
        numThreadsUse = (int)listRerootCands.size();
    }
    
//cout << "Number of re-rooting candidates: " << listRerootCands.size() << endl;
    
    vector<double> listProbs(listRerootCands.size());
    //vector<double> listProbs(numThreadsUse);
    vector<int> listNodes(numThreadsUse);
    vector<int> listNodeSTs(numThreadsUse);
    int numItems = listRerootCands.size();
    int blkSize = numItems/numThreadsUse;
    int blkStart = 0;
    vector<thread *> listPtrThreads;
    for(int t=0; t<numThreadsUse; ++t)
    {
        int blkEnd = blkStart + blkSize - 1;
        if( blkEnd >= numItems  || t == numThreadsUse-1)
        {
            blkEnd = numItems-1;
        }
        CLT_ASSERT_INFO(blkEnd >= blkStart, "WRONG345");
        // start thread
        thread *pthr = new thread(UtilFastRerootSearch2, this, t, &listRerootCands, blkStart, blkEnd, &listProbs, &listNodes, &listNodeSTs, this->sumLogprobAllele0, &mtree );
        listPtrThreads.push_back(pthr);
        blkStart += blkSize;
    }
    
    // wait to join
    for(unsigned int j=0; j<listPtrThreads.size(); ++j)
    {
      listPtrThreads[j]->join();
    }
    for(unsigned int j=0; j<listPtrThreads.size(); ++j)
    {
      delete listPtrThreads[j];
    }
    listPtrThreads.clear();
    
    // consider all rSPR move
    double probMax = MAX_NEG_DOUBLE_VAL;
    double THRES_MIN_INC = 0.0000001;
    nodeSTRootNew = -1;
    nodeST = -1;
    // find the best move
    for(unsigned int i=0; i<listProbs.size(); ++i)
    {
        double probMaxStep = listProbs[i];
        int node = listRerootCands[i].second;
        int nodes = listRerootCands[i].first;
        //int node = listNodes[i];
        //int nodes = listNodeSTs[i];
        if( probMaxStep > probMax + THRES_MIN_INC )
        {
            probMax = probMaxStep;
            nodeSTRootNew = nodes;
            nodeST = node;
        }
    }
//cout << "GetOptSubtreeRerootMT: listProbs: \n";
//DumpDoubleVec(listProbs);
    
    // if fail to find SPR, just return the smallest
    if( nodeSTRootNew < 0 || nodeST < 0 )
    {
        cout << "Warning: fail to find re-rootiing move. \n";
        return MAX_NEG_DOUBLE_VAL;
    }
    
//cout << "^^^^^^ Max prob of one rerooting move: " << probMax << ", subtree rooted at:" << nodeST << ", to a new node (within the subtree):" << nodeSTRootNew << endl;
    //
    return probMax;
}


// initialization code
void CltFastRerootLocalSearch :: Init()
{
//cout << "CltFastSPRLocalSearch :: Init()\n";
    string strTree = this->strTreeInit;
//cout << "Initial tree: " << strTree << endl;
    ReadinMarginalTreesNewickWLenString(strTree, GetNumCells(), mtree);
    //cout << "Marginal tree: ";
    //mtree.Dump();
    
    SetInitTree(mtree);
}

void CltFastRerootLocalSearch :: SetInitTree(const MarginalTree &mtreeInit)
{
    this->mtree = mtreeInit;
    // initialize ancestral relations
    mapListAnces.clear();
    mapListAncesLookup.clear();
    mapListAnces.resize( mtree.GetTotNodesNum() );
    mapListAncesLookup.resize( mtree.GetTotNodesNum() );
    for(int node=0; node<mtree.GetTotNodesNum(); ++node)
    {
     int nodeAnces = node;
     set<int> ss;
     int ancesIndex = 0;
     while(true)
     {
         ss.insert(nodeAnces);
         mapListAncesLookup[node][ nodeAnces ] = ancesIndex++;
         if( mtree.GetRoot() == nodeAnces)
         {
             break;
         }
         else
         {
             nodeAnces = mtree.GetParent(nodeAnces);
         }
     }
     mapListAnces[node] = ss;
    }

//cout << "Now initialize tables\n";
    InitQTbl();
    InitM0Tbl();
    InitM1Tbl();
    InitM2Tbl();
    // Init tblM4 first
    InitM4Tbl();
    
    // init prob
    this->sumLogprobAllele0 = this->genosInput.CalcSumLogProbAllele0All();
    this->logProbCurr = CalcCurrMaxProb();
    this->logProbCurr += this->sumLogprobAllele0;
//cout << "Done CltFastRerootLocalSearch: SetInitTree\n";
}
void CltFastRerootLocalSearch :: InitQTbl()
{
    this->tblQ.clear();
    this->tblQ.resize( GetNumSites() );
    for(int s=0; s<GetNumSites(); ++s)
    {
        this->tblQ[s].resize( mtree.GetTotNodesNum() );
    }
    //
    for(int site=0; site<GetNumSites(); ++site)
    {
//cout << "InitQTbl: site:" << site << endl;
        // do a bottom up
        vector<double> listNodeSplitProb;
        // init to be bad
        for(int node=0; node<mtree.GetTotNodesNum(); ++node)
        {
            listNodeSplitProb.push_back( -1.0*HAP_MAX_INT );
        }
        
    //cout << "CalcProbMaxForSiteHap: mtree: " << mtree.GetNewickSorted(false) << endl;
    //mtree.Dump();
        
        for(int node=0; node<mtree.GetTotNodesNum(); ++node)
        {
            //cout << "node " << node << endl;
            double logpStep = 0.0;
            if( mtree.IsLeaf(node) )
            {
                // a single leaf in the split
                int lvlbl = mtree.GetLabel(node)-1;
                //cout << "Leaf: " << lvlbl << endl;
                double p0 = this->genosInput.GetGenotypeProbAllele0At(lvlbl, site);
                if( p0 < CLT_VERY_SMALL_FRACTION)
                {
                    p0 = CLT_VERY_SMALL_FRACTION;
                }
                else if( p0 > 1.0-CLT_VERY_SMALL_FRACTION)
                {
                    p0 = 1.0-CLT_VERY_SMALL_FRACTION;
                }
                logpStep = log((1-p0)/p0);
    //cout << "Set leaf " << node << " log prob to: " << logpStep << ", p0=" << p0 << endl;
            }
            else
            {
                // get the two children and add them up
                int childLeft = mtree.GetLeftDescendant(node);
                int childRight = mtree.GetRightDescendant(node);
    //cout << "node: " << node << ", childLeft: " << childLeft << ", childRight: " << childRight << endl;
                //cout << "childLeft: " << childLeft << ", right: " << childRight << endl;
                
                CLT_ASSERT_INFO( listNodeSplitProb[childLeft] > -1.0*HAP_MAX_INT, "Bad left-a" );
                CLT_ASSERT_INFO( listNodeSplitProb[childRight] > -1.0*HAP_MAX_INT, "Bad right1-a" );
                logpStep = listNodeSplitProb[childLeft] + listNodeSplitProb[childRight];
            }
//cout << "log prob: " << logpStep << " for node: " << node << endl;
            listNodeSplitProb[node] = logpStep;
        }
        
        // save the probs
        this->tblQ[site] = listNodeSplitProb;
    }
}

void CltFastRerootLocalSearch :: InitM0Tbl()
{
//cout << "InitM0Tbl: " << endl;
    // collect the maximum Q values of each subtree
    this->tblM0.clear();
    this->tblM0.resize( GetNumSites() );
    for(int s=0; s<GetNumSites(); ++s)
    {
        this->tblM0[s].resize( mtree.GetTotNodesNum() );
    }
    for(int site=0; site<GetNumSites(); ++site)
    {
//cout << "site: " << site << endl;
        for(int node=0; node<mtree.GetTotNodesNum(); ++node)
        {
            if( mtree.IsLeaf(node) )
            {
                // a single leaf in the split
                tblM0[site][node] = tblQ[site][node];
            }
            else
            {
                // get the two children and add them up
                int childLeft = mtree.GetLeftDescendant(node);
                int childRight = mtree.GetRightDescendant(node);
    //cout << "node: " << node << ", childLeft: " << childLeft << ", childRight: " << childRight << endl;
                //cout << "childLeft: " << childLeft << ", right: " << childRight << endl;
                
                CLT_ASSERT_INFO( tblM0[site][childLeft] > -1.0*HAP_MAX_INT, "Bad left-b" );
                CLT_ASSERT_INFO( tblM0[site][childRight] > -1.0*HAP_MAX_INT, "Bad right1-b" );
                double probM0 = std::max(tblM0[site][childLeft], tblM0[site][childRight]);
                tblM0[site][node] = std::max(probM0, tblQ[site][node]);
            }
//cout << "Set tblM0: site:" << site << ", node:" << node << ", to: " << tblM0[site][node] << endl;
        }
    }
}
void CltFastRerootLocalSearch :: InitM1Tbl()
{
    //if( this->numThreads > 1 && GetNumSites() > this->numThreads )
    if( this->numThreads > 1 )
    {
        InitM1TblMT();
        return;
    }
    this->tblM1.clear();
    this->tblM1.resize( GetNumSites() );
//cout << "InitM1Tbl: " << endl;
    // first iterate over sites
    for(int site=0; site<GetNumSites(); ++site)
    {
//cout << "site: " << site << endl;
        // do iteration over each node from bottom up
        this->tblM1[site].resize(mtree.GetTotNodesNum());
        for(int node=0; node<mtree.GetTotNodesNum(); ++node)
        {
            this->tblM1[site][node].resize( GetNumAncesForNode(node) );
            // trace up until reaching the root
            int nodeAnces = node;
            int nodeAncesInd = 0;
            double probMaxPath = MAX_NEG_DOUBLE_VAL;
            while(nodeAnces >= 0)
            {
                //
                this->tblM1[site][node][nodeAncesInd++] = probMaxPath;
//cout << "Set tblM1: site:" << site << ", node:" << node << ", nodeAnces: " << nodeAnces << ", to: " << tblM1[site][node][nodeAnces] << endl;
                double prob2 = this->tblQ[site][nodeAnces];
                if( prob2 > probMaxPath )
                {
                    probMaxPath = prob2;
                }
                
                if( nodeAnces == mtree.GetRoot() )
                {
                    break;
                }
                else
                {
                    nodeAnces = mtree.GetParent(nodeAnces);
                }
            }
        }
    }
}

// muliti-threading
static void UtilsInitM1Tbl2( CltFastRerootLocalSearch *pthis, MarginalTree *ptree, int posStart, int posEnd, std::vector<std::vector< std::vector<double> > > *pTblM1 )
{
    // first iterate over sites
    for(int site=posStart; site<=posEnd; ++site)
    {
        // do iteration over each node from bottom up
        for(int node=0; node<ptree->GetTotNodesNum(); ++node)
        {
            // trace up until reaching the root
            int nodeAnces = node;
            int nodeAncesIndex = 0;
            double probMaxPath = MAX_NEG_DOUBLE_VAL;
            while(nodeAnces >= 0)
            {
                //
                (*pTblM1)[site][node][nodeAncesIndex++] = probMaxPath;
//cout << "Set tblM1: site:" << site << ", node:" << node << ", nodeAnces: " << nodeAnces << ", to: " << tblM1[site][node][nodeAnces] << endl;
                double prob2 = pthis->GetQVal(site, nodeAnces);
                if( prob2 > probMaxPath )
                {
                    probMaxPath = prob2;
                }
                if( nodeAnces == ptree->GetRoot() )
                {
                    break;
                }
                else
                {
                    nodeAnces = ptree->GetParent(nodeAnces);
                }
            }
        }
    }
}
void CltFastRerootLocalSearch :: InitM1TblMT()
{
//cout << "InitM1TblMT:\n";
    this->tblM1.clear();
    this->tblM1.resize( GetNumSites() );
    for(int s=0; s<GetNumSites(); ++s)
    {
        this->tblM1[s].resize(  GetNumNodesInTree() );
        for(int node=0; node<GetNumNodesInTree(); ++node)
        {
            this->tblM1[s][node].resize( GetNumAncesForNode(node) );
        }
    }

    int numItems = GetNumSites();
    int blkStart = 0;
    int numThreadsUse = this->numThreads;
    if( this->numThreads > GetNumSites() )
    {
        numThreadsUse = GetNumSites();
    }
    int blkSize = numItems/numThreadsUse;
    vector<thread *> listPtrThreads;
    for(int t=0; t<numThreadsUse; ++t)
    {
        int blkEnd = blkStart + blkSize - 1;
        if( blkEnd >= numItems  || t == numThreadsUse-1)
        {
            blkEnd = numItems-1;
        }
        CLT_ASSERT_INFO(blkEnd >= blkStart, "WRONG345");
        // start thread
        thread *pthr = new thread(UtilsInitM1Tbl2, this, &mtree, blkStart, blkEnd, &tblM1);
        listPtrThreads.push_back(pthr);
        blkStart += blkSize;
    }
    
    // wait to join
    for(unsigned int j=0; j<listPtrThreads.size(); ++j)
    {
      listPtrThreads[j]->join();
    }
    for(unsigned int j=0; j<listPtrThreads.size(); ++j)
    {
      delete listPtrThreads[j];
    }
    listPtrThreads.clear();
//cout << "InitM1TblMT: multithreading done\n";
}

void CltFastRerootLocalSearch :: InitM2Tbl()
{
    if( this->numThreads > 1 )
    {
        InitM2TblMT();
        return;
    }
//cout << "^^^^^^^Init M2:\n";
    this->tblM2.clear();
    this->tblM2.resize( GetNumSites() );

    // first iterate over sites
    for(int site=0; site<GetNumSites(); ++site)
    {
        this->tblM2[site].resize(mtree.GetTotNodesNum());
//cout << "site: " << site << endl;
        // do iteration over each node from bottom up
        for(int node=0; node<mtree.GetTotNodesNum(); ++node)
        {
            this->tblM2[site][node].resize( GetNumAncesForNode(node) );
            this->tblM2[site][node][0] = MAX_NEG_DOUBLE_VAL;
            
            if( node == mtree.GetRoot() )
            {
                continue;
            }
            
            // trace up until reaching the root
            int nodeAnces = mtree.GetParent( node );
            int nodeAncesInd = 1;
            int nodeAncesBelow = node;
            double probMaxPath = MAX_NEG_DOUBLE_VAL;
            while(nodeAnces >= 0)
            {
                //
                this->tblM2[site][node][nodeAncesInd++] = probMaxPath;
//cout << "set M2: node:" << node << ", nodeAnces: " << nodeAnces << " to : " << probMaxPath << endl;
                if( nodeAnces == mtree.GetRoot() )
                {
                    break;
                }
                else
                {
                    nodeAncesBelow = nodeAnces;
                    nodeAnces = mtree.GetParent(nodeAnces);
                }
                // get the side chain at nodeAnces
                int nodeSide = mtree.GetLeftDescendant(nodeAncesBelow);
                if( IsNodeAncestralTo( nodeSide, node) )
                {
                    nodeSide = mtree.GetRightDescendant(nodeAncesBelow);
                }
                //CLT_ASSERT_INFO(nodeSide != nodeAncesBelow, "Fail to find side chain node");
//cout << "nodeside:" << nodeSide << ", node: " << node << ", M0: at side node: " << this->tblM0[site][nodeSide] << endl;
                
                double prob2 = this->tblM0[site][nodeSide];
                if( prob2 > probMaxPath )
                {
                    probMaxPath = prob2;
                }
            }
        }
    }
}

// multi-threading
static void UtilsInitM2Tbl2(CltFastRerootLocalSearch *pthis, MarginalTree *ptree, int posStart, int posEnd, std::vector<std::vector< std::vector<double> > > *pTblM2)
{
    // first iterate over sites
    for(int site=posStart; site<=posEnd; ++site)
    {
//cout << "site: " << site << endl;
        // do iteration over each node from bottom up
        for(int node=0; node<ptree->GetTotNodesNum(); ++node)
        {
            (*pTblM2)[site][node][0] = MAX_NEG_DOUBLE_VAL;
            if( node == ptree->GetRoot() )
            {
                continue;
            }
            
            // trace up until reaching the root
            int nodeAnces = ptree->GetParent( node );
            int nodeAncesInd = 1;
            int nodeAncesBelow = node;
            double probMaxPath = MAX_NEG_DOUBLE_VAL;
            while(nodeAnces >= 0)
            {
                //
                (*pTblM2)[site][node][nodeAncesInd++] = probMaxPath;
//cout << "set M2: node:" << node << ", nodeAnces: " << nodeAnces << " to : " << probMaxPath << endl;
                if( nodeAnces == ptree->GetRoot() )
                {
                    break;
                }
                else
                {
                    nodeAncesBelow = nodeAnces;
                    nodeAnces = ptree->GetParent(nodeAnces);
                }
                // get the side chain at nodeAnces
                int nodeSide = ptree->GetLeftDescendant(nodeAncesBelow);
                if( pthis->IsNodeAncestralTo( nodeSide, node) )
                {
                    nodeSide = ptree->GetRightDescendant(nodeAncesBelow);
                }
                //CLT_ASSERT_INFO(nodeSide != nodeAncesBelow, "Fail to find side chain node");
//cout << "nodeside:" << nodeSide << ", node: " << node << ", M0: at side node: " << this->tblM0[site][nodeSide] << endl;
                
                double prob2 = pthis->GetM0Val(site, nodeSide);
                if( prob2 > probMaxPath )
                {
                    probMaxPath = prob2;
                }
            }
        }
    }
}

void CltFastRerootLocalSearch :: InitM2TblMT()
{
//cout << "^^^^^^^Init M2:\n";
    this->tblM2.clear();
    this->tblM2.resize( GetNumSites() );
    for(int s=0; s<GetNumSites(); ++s)
    {
        this->tblM2[s].resize( GetNumNodesInTree() );
        for(int node=0; node<GetNumNodesInTree(); ++node)
        {
            this->tblM2[s][node].resize( GetNumAncesForNode(node) );
        }
    }

    int numItems = GetNumSites();
    int numThreadsUse = this->numThreads;
    if( numThreadsUse > numItems )
    {
        numThreadsUse = numItems;
    }
    int blkSize = numItems/numThreadsUse;
    int blkStart = 0;
    vector<thread *> listPtrThreads;
    for(int t=0; t<numThreadsUse; ++t)
    {
        int blkEnd = blkStart + blkSize - 1;
        if( blkEnd >= numItems  || t == numThreadsUse-1)
        {
            blkEnd = numItems-1;
        }
        CLT_ASSERT_INFO(blkEnd >= blkStart, "WRONG345");
        // start thread
        thread *pthr = new thread(UtilsInitM2Tbl2, this, &mtree, blkStart, blkEnd, &tblM2);
        listPtrThreads.push_back(pthr);
        blkStart += blkSize;
    }
    
    // wait to join
    for(unsigned int j=0; j<listPtrThreads.size(); ++j)
    {
      listPtrThreads[j]->join();
    }
    for(unsigned int j=0; j<listPtrThreads.size(); ++j)
    {
      delete listPtrThreads[j];
    }
    listPtrThreads.clear();
//cout << "InitM2TblMT: multithreading done\n";
}

void CltFastRerootLocalSearch :: InitM4Tbl()
{
    tblM4.clear();
    this->tblM4.resize( GetNumSites() );
    for(int s=0; s<GetNumSites(); ++s)
    {
        this->tblM4[s].resize( GetNumNodesInTree() );
        for(int node=0; node<GetNumNodesInTree(); ++node)
        {
            this->tblM4[s][node].resize(GetNumAncesForNode(node));
        }
    }
//return;
    /*tblM5.clear();
    this->tblM5.resize( GetNumSites() );
    for(int s=0; s<GetNumSites(); ++s)
    {
        this->tblM5[s].resize( GetNumNodesInTree() );
    }*/
    
    if( this->numThreads > 1 )
    {
        InitM4TblMT();
        return;
    }
    
    // collect M4[s][nodeu][noder] = max partial sum of off-path [noder->nodeu] Q values
    // now collect M4
    for(int site=0; site<GetNumSites(); ++site)
    {
//cout << "site: " << site << endl;
        // do iteration over each node from bottom up
        for(int node=0; node<mtree.GetTotNodesNum(); ++node)
        {
            //tblM4[site][node][0] = 0;
            // trace up until reaching the root
            int nodeCurr = node;
            int nodeAnces = mtree.GetParent(node);
            
            if( nodeAnces < 0 )
            {
                continue;
            }
            int nodeAncesInd = 1;
            tblM4[site][node][nodeAncesInd] = 0;
            while(nodeAnces >= 0)
            {
                //
                int nodeAncesAnces = mtree.GetParent(nodeAnces);
                int nodeAncesAncesInd = nodeAncesInd;
                ++nodeAncesAncesInd;
                if( nodeAncesAnces >= 0 )
                {
                    int nodeSib = mtree.GetSibling(nodeCurr);
                    //tblM4[site][node][nodeAncesAnces] = std::max( tblM4[site][node][nodeAnces] + this->tblQ[site][nodeSib], this->tblQ[site][nodeSib]);
                    tblM4[site][node][nodeAncesAncesInd] = std::max( tblM4[site][node][nodeAncesInd] + this->tblQ[site][nodeSib], this->tblQ[site][nodeSib]);
//cout << "Set tblM4: site:" << site << ", node:" << node << ", nodeAncesAnces: " << nodeAncesAnces << ", to: " << tblM4[site][node][nodeAncesAnces] << "      tblQ[sib] = " << this->tblQ[site][nodeSib] << endl;
                }
                if( nodeAnces == mtree.GetRoot() )
                {
                    break;
                }
                else
                {
                    nodeCurr = nodeAnces;
                    nodeAnces = mtree.GetParent(nodeAnces);
                    ++nodeAncesInd;
                }
            }
        }
    }
    //cout << "Done with tblM4 init.\n";
}

// multi-threading
static void UtilsInitM4Tbl2(CltFastRerootLocalSearch *pthis, MarginalTree *ptree, int posStart, int posEnd, std::vector<std::vector< std::vector<double> > > *pTblM4)
{
    // first iterate over sites
    for(int site=posStart; site<=posEnd; ++site)
    {
//cout << "site: " << site << endl;
        // do iteration over each node from bottom up
        for(int node=0; node<ptree->GetTotNodesNum(); ++node)
        {
            //(*pTblM4)[site][node][node] = 0;
            // trace up until reaching the root
            int nodeCurr = node;
            int nodeAnces = ptree->GetParent(node);
            if( nodeAnces < 0 )
            {
                continue;
            }
            int nodeAncesIndex = 1;
            (*pTblM4)[site][node][nodeAncesIndex] = 0;
            while(nodeAnces >= 0)
            {
                //
                int nodeAncesAnces = ptree->GetParent(nodeAnces);
                int nodeAncesAncesIndex = nodeAncesIndex+1;
                if( nodeAncesAnces >= 0 )
                {
                    int nodeSib = ptree->GetSibling(nodeCurr);
                    double prob2 = pthis->GetQVal(site, nodeSib);
                    //(*pTblM4)[site][node][nodeAncesAnces] = std::max( (*pTblM4)[site][node][nodeAnces] + prob2, prob2 );
                    (*pTblM4)[site][node][nodeAncesAncesIndex++] = std::max( (*pTblM4)[site][node][nodeAncesIndex] + prob2, prob2 );
                    //cout << "Set tblM4: site:" << site << ", node:" << node << ", nodeAncesAnces: " << nodeAncesAnces << ", to: " << tblM4[site][node][nodeAncesAnces] << "      tblQ[sib] = " << this->tblQ[site][nodeSib] << endl;
                }
                if( nodeAnces == ptree->GetRoot() )
                {
                    break;
                }
                else
                {
                    nodeCurr = nodeAnces;
                    nodeAnces = ptree->GetParent(nodeAnces);
                    ++ nodeAncesIndex;
                }
            }
        }
    }
}


void CltFastRerootLocalSearch :: InitM4TblMT()
{
    int numItems = GetNumSites();
    int numThreadsUse = this->numThreads;
    if( numThreadsUse > numItems )
    {
        numThreadsUse = numItems;
    }
    int blkSize = numItems/numThreadsUse;
    int blkStart = 0;
//cout << "InitM4TblMT : numThresuse: " << numThreadsUse << ", blk size: " << blkSize << endl;
    vector<thread *> listPtrThreads;
    for(int t=0; t<numThreadsUse; ++t)
    {
        int blkEnd = blkStart + blkSize - 1;
        if( blkEnd >= numItems  || t == numThreadsUse-1)
        {
            blkEnd = numItems-1;
        }
        CLT_ASSERT_INFO(blkEnd >= blkStart, "WRONG345");
        // start thread
        thread *pthr = new thread(UtilsInitM4Tbl2, this, &mtree, blkStart, blkEnd, &tblM4);
        listPtrThreads.push_back(pthr);
        blkStart += blkSize;
    }
    
    // wait to join
    for(unsigned int j=0; j<listPtrThreads.size(); ++j)
    {
      listPtrThreads[j]->join();
    }
    for(unsigned int j=0; j<listPtrThreads.size(); ++j)
    {
      delete listPtrThreads[j];
    }
    listPtrThreads.clear();
//cout << "Done with InitM4TblMT\n";
}

//*************************************************************
bool CltFastRerootLocalSearch :: IsNodeAncestralTo(int node1, int node2) const
{
    // is node1 ancestral to node2?
    //map<int, set<int> > :: const_iterator it1 = mapListAnces.find(node2);
    //return it1->second.find(node1) != it1->second.end();
    return mapListAnces[node2].find(node1) != mapListAnces[node2].end();
}

int CltFastRerootLocalSearch :: GetNumSites() const
{
    return genosInput.GetNumSites();
}
int CltFastRerootLocalSearch :: GetNumCells() const
{
    return genosInput.GetNumHaps();
}
int CltFastRerootLocalSearch :: GetNumNodesInTree() const
{
    return 2*GetNumCells()-1;
}
std::string CltFastRerootLocalSearch :: ConsTreeFromSetClusters( const std::set<CltPerfPhyCluster> &setClusters ) const
{
    //
    // now construct tree
    CltInfPerfPhyUtils treeBuild;
    map<int, CltPerfPhyCluster> mapPickedClus;
    int s = 0;
    for(set<CltPerfPhyCluster>:: iterator it = setClusters.begin(); it != setClusters.end(); ++it)
    {
        mapPickedClus[s] = *it;
        ++s;
    }
    string strTree = treeBuild.ConsTreeWCombDistClus( this->genosInput, mapPickedClus );
    return strTree;
}

double CltFastRerootLocalSearch :: CalcMaxQForReroot(int site, int node, int nodeSub, int rootIndex, int rootSubIndex, int childRootOtherSide, int nodeSubNodeIndex) const
{
//cout << "CalcMaxQForReroot: site:" << site << ", node:" << node << ", nodeSub:" << nodeSub << ", rootIndex:" << rootIndex << ", rootSubIndex:" << rootSubIndex << ", childRootOtherSide=" << childRootOtherSide << ", nodeSubNodeIndex: " << nodeSubNodeIndex << endl;

    // get the child of node that is not ancestral nodeSub (i.e., on the other side)
    int nodeChildOther = mtree.GetLeftDescendant(node);
    if( IsNodeAncestralTo(nodeChildOther, nodeSub) )
    {
        nodeChildOther = mtree.GetRightDescendant(node);
    }
    
    // prob1: max within subtree nodeSub
    double prob1 = this->tblM0[site][nodeSub];
    // prob2: max within subtree nodeOtherChild
    double prob2 = this->tblM0[site][nodeChildOther];
    // prob3: the original Q at node
    double prob3 = this->tblQ[site][node];
    // prob5: max along path from node to root
    double prob5 = MAX_NEG_DOUBLE_VAL;
    if( node != mtree.GetRoot() )
    {
        prob5 = this->tblM1[site][node][rootIndex];
    }
    // prob6: max along nodes from
    double prob6 = MAX_NEG_DOUBLE_VAL;
    //it2 = this->tblM2[site][nodeSub].find(mtree.GetRoot());
    //CLT_ASSERT_INFO(it2 != this->tblM2[site][nodeSub].end(), "Fail112-5");
    //prob6 = it2->second;
    prob6 = this->tblM2[site][nodeSub][rootSubIndex];
    //}
    // prob7: max over the other side of subtree
    double prob7 = MAX_NEG_DOUBLE_VAL;
    if( node != mtree.GetRoot() )
    {
        prob7 = this->tblM0[site][childRootOtherSide];
    }
    double prob8 = MAX_NEG_DOUBLE_VAL;
    int nodev1 = mtree.GetParent(nodeSub);
    if( nodev1 != node )
    {
        prob8 = this->tblM4[site][nodeSub][nodeSubNodeIndex] + this->tblQ[site][nodeChildOther];
    }
    
    // finally allow the root Q value to be included
    double prob9 = this->tblQ[site][mtree.GetRoot()];
//cout << "CalcMaxQReroot: p1:" << prob1 << ", p2:" << prob2 << ", p3:" << prob3 << ", p5:" << prob5 << ", p6:" << prob6 << ", p7:" << prob7 << ", p8:" << prob8 << ", p9:" << prob9 << endl;
    double res = std::max(prob1, std::max(prob2, std::max(prob3, std::max(prob5, std::max(prob6, std::max(prob7, std::max(prob8, prob9 )))))));
    if( res < 0.0 )
    {
        res = 0.0;
    }
//cout << "maxQ: " << res << endl;
    return res;
}

void CltFastRerootLocalSearch :: CollectRerootCands( )
{
    //
    listCandsReroot.clear();
    //int numExc = 0;
    for(unsigned int i=0; i<mapListAnces.size(); ++i)
    {
        int nodeSub = i;
        for(set<int> :: iterator it = mapListAnces[i].begin(); it != mapListAnces[i].end(); ++it)
        {
            int node = *it;
            
            if( this->setSTExcluded.find(node) != this->setSTExcluded.end() )
            {
                //++numExc;
                continue;
            }
            
            // skip if nodeSub is direct desendant of node
            if( node == nodeSub || mtree.GetParent(nodeSub) == node )
            {
                continue;
            }
            pair<int,int> pp(nodeSub, node);
            listCandsReroot.push_back(pp);
        }
    }
//cout << "Number of excluded rooting: " << numExc << endl;
}

int CltFastRerootLocalSearch :: GetAncesIndex(int nodeDesc, int nodeAnces) const
{
    std::map<int,int> :: const_iterator it = mapListAncesLookup[nodeDesc].find(nodeAnces);
    CLT_ASSERT_INFO( it != mapListAncesLookup[nodeDesc].end(), "Fail to find ancestor" );
    return it->second;
}

EOF_LS_CPP

# 2. Patch CltGenotype.cpp (missing-data-normalized expected Hamming & zero-root distance) and CltPerfPhyImp.cpp (SPR<->Reroot alternation)
python3 - << 'EOF_PATCH_CPP'
with open("/workspace/src/CltGenotype.cpp", "r", encoding="utf-8") as f:
    txt = f.read()

old_ham = '''double CltGenGenotypeMat :: CalcHammingDistBetwHaps2(int h1, int h2) const
{
    // use probabilistic way of measuring difference
    double numDiffs = 0.0;
    //int numSkipped = 0;
    for(int c=0; c<GetNumSites(); ++c)
    {
        if( IsProbAtCellPosSignificant( h1, c, GetSignificanceThres()  )
           &&  IsProbAtCellPosSignificant( h2, c, GetSignificanceThres() ) )
        {
            double prob10 = GetGenotypeProbAllele0At(h1, c);
            double prob20 = GetGenotypeProbAllele0At(h2, c);
            numDiffs += prob10*(1-prob20) + (1-prob10)*prob20;
        }
        else
        {
        //    ++numSkipped;
        }
    }
    //return numDiffs/GetNumSites();
    //const double PSUEDO_CNT = 0.001;
    //int numSitesAdj = GetNumSites()-numSkipped + PSUEDO_CNT;
    //CLT_ASSERT_INFO( numSitesAdj > 0, "Cannot be negative"  );
    //return (1.0*numDiffs)/numSitesAdj;
    return (1.0*numDiffs)/GetNumSites();
}'''

new_ham = '''double CltGenGenotypeMat :: CalcHammingDistBetwHaps2(int h1, int h2) const
{
    double numDiffs = 0.0;
    double numValid = 0.0;
    for(int c=0; c<GetNumSites(); ++c)
    {
        if( IsProbAtCellPosSignificant( h1, c, GetSignificanceThres() )
           && IsProbAtCellPosSignificant( h2, c, GetSignificanceThres() ) )
        {
            double prob10 = GetGenotypeProbAllele0At(h1, c);
            double prob20 = GetGenotypeProbAllele0At(h2, c);
            if( std::fabs(prob10 - 0.5) < 1e-4 || std::fabs(prob20 - 0.5) < 1e-4 )
            {
                continue;
            }
            numDiffs += prob10*(1.0-prob20) + (1.0-prob10)*prob20;
            numValid += 1.0;
        }
    }
    if( numValid < 1.0 )
    {
        return 0.5;
    }
    return numDiffs / numValid;
}'''

assert old_ham in txt, "CalcHammingDistBetwHaps2 not found"
txt = txt.replace(old_ham, new_ham, 1)

old_zr = '''    // add one more hap: all-0
    for(int i=0; i<GetNumHaps(); ++i)
    {
        //
        double d = 0.0;
        for( int s=0; s<GetNumSites(); ++s )
        {
            if(GetGenotypeAt(i, s) != 0 )
            {
                d += 1.0;
            }
        }
        d = d/GetNumSites();
        dist.SetDistance(i, GetNumHaps(), d);
    }'''

new_zr = '''    // add one more hap: all-0 (missing-normalized expected distance)
    for(int i=0; i<GetNumHaps(); ++i)
    {
        double d = 0.0;
        double nv = 0.0;
        for( int s=0; s<GetNumSites(); ++s )
        {
            double p0 = GetGenotypeProbAllele0At(i, s);
            if( std::fabs(p0 - 0.5) < 1e-4 ) continue;
            d += (1.0 - p0);
            nv += 1.0;
        }
        d = (nv >= 1.0) ? (d / nv) : 0.5;
        dist.SetDistance(i, GetNumHaps(), d);
    }'''

assert txt.count(old_zr) == 2, f"Expected 2 zero-root blocks, got {txt.count(old_zr)}"
txt = txt.replace(old_zr, new_zr)
with open("/workspace/src/CltGenotype.cpp", "w", encoding="utf-8") as f:
    f.write(txt)

with open("/workspace/src/CltPerfPhyImp.cpp", "r", encoding="utf-8") as f:
    itxt = f.read()

old_rr = '''        // run reroot if turned on
        if( fReroot )
        {
            string treeInit = strOptNNITree;
            //vector<string> listTrees;
            //listTrees.push_back(*pstrTreeNW);
            loglikeliBestStep = InferReroot(treeInit, &listChangedPlacesStep, &strOptNNITree);
            if( fVerbose )
            {
                //cout << "Best tree afer re-rooting: " << strOptNNITree << " with log likelihood:" << loglikeliBestStep << endl;
            }
            //exit(1);
        }'''

new_rr = '''        if( fReroot )
        {
            for(int rrRound = 0; rrRound < 3; ++rrRound)
            {
                double prevLL = loglikeliBestStep;
                std::set< std::pair<std::pair<int,int>, int> > rrChanges;
                string treeAfterRR;
                double llRR = InferReroot(strOptNNITree, &rrChanges, &treeAfterRR);
                if( llRR > loglikeliBestStep + 1e-4 )
                {
                    loglikeliBestStep = llRR;
                    strOptNNITree = treeAfterRR;
                    listChangedPlacesStep = rrChanges;
                }
                if( fSPR && loglikeliBestStep > prevLL + 1e-4 )
                {
                    std::set< std::pair<std::pair<int,int>, int> > sprChanges;
                    string treeAfterSPR;
                    double llSPR = InferFastSPR(strOptNNITree, &sprChanges, &treeAfterSPR, &mapChangedPosHistory);
                    if( llSPR > loglikeliBestStep + 1e-4 )
                    {
                        loglikeliBestStep = llSPR;
                        strOptNNITree = treeAfterSPR;
                        listChangedPlacesStep = sprChanges;
                    }
                }
                if( loglikeliBestStep <= prevLL + 1e-4 )
                {
                    break;
                }
            }
        }'''

assert old_rr in itxt, "fReroot block not found in CltPerfPhyImp.cpp"
itxt = itxt.replace(old_rr, new_rr, 1)
with open("/workspace/src/CltPerfPhyImp.cpp", "w", encoding="utf-8") as f:
    f.write(itxt)
EOF_PATCH_CPP

# 3. Rebuild native C++ engine
# Keep full optimization on the search kernels. Reduce build cost for auxiliary code.
echo "Utils.o Utils2.o Utils3.o Utils4.o UtilsNumerical.o UnWeightedGraph.o BioSequenceMatrix.o BinaryMatrix.o GenotypeMatrix.o PhylogenyTreeBasic.o PhylogenyTree.o RBT.o CltDoublet.o CltErrRateInf.o: CFLAGS += -O1" >> /workspace/src/Makefile
make -C /workspace/src clean && make -C /workspace/src -j2

# 4. Implement coupled Beta-Binomial / per-cell ADO / per-site FP & artifact LRT / tree-doublet EM pipeline
cat << 'EOF_PROB_PY' > /workspace/clt_infer/probability.py
import math
import numpy as np
from scipy.special import betaln, logsumexp


class GenotypeProbability:
    def __init__(self, probs, cell_names=None, site_names=None):
        self.probs = probs
        self.nsite, self.ncell = probs.shape
        self.shape = (self.nsite, self.ncell)
        self.cell_names = list(cell_names) if cell_names else [f"c{i}" for i in range(1, self.ncell + 1)]
        self.site_names = list(site_names) if site_names else [f"s{i}" for i in range(1, self.nsite + 1)]

    def copy(self):
        return GenotypeProbability(self.probs.copy(), self.cell_names[:], self.site_names[:])

    def save(self, out_name="probs.csv"):
        import pandas as pd
        df = pd.DataFrame(data=np.round(self.probs, 5), columns=self.cell_names, index=self.site_names)
        df.to_csv(out_name)


def from_probs(probs, cell_names=None, site_names=None, margin=1e-5):
    probs = np.clip(probs, a_min=margin, a_max=1.0 - margin)
    return GenotypeProbability(probs, cell_names=cell_names, site_names=site_names)


def log_binom_pmf_nocomb(r, a, p):
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    return r * np.log(1.0 - p) + a * np.log(p)


def log_bb_pmf_nocomb(r, a, mu, rho):
    mu = np.clip(mu, 1e-6, 1.0 - 1e-6)
    rho = np.clip(rho, 0.4, 5000.0)
    alpha = rho * mu
    beta = rho * (1.0 - mu)
    return betaln(a + alpha, r + beta) - betaln(alpha, beta)


def singlet_logliks(ref, alt, ado_c, rho_c, eps_s, alt_f_c=None):
    """Exact log-space singlet read-count observation log-likelihoods (ll0, ll1)."""
    N = ref + alt
    mask0 = (N == 0)
    r = ref.astype(np.float64)
    a = alt.astype(np.float64)

    eps = np.clip(eps_s[:, None], 1e-4, 0.35)
    ado = np.clip(ado_c[None, :], 1e-3, 0.92)
    rho = np.clip(rho_c[None, :], 0.5, 2000.0)
    if alt_f_c is None:
        f = np.full((1, ref.shape[1]), 0.5, dtype=np.float64)
    else:
        f = np.clip(alt_f_c[None, :], 0.15, 0.85)

    ll0 = log_binom_pmf_nocomb(r, a, eps)
    mu_het = f * (1.0 - eps) + (1.0 - f) * eps
    ll_no_do = log_bb_pmf_nocomb(r, a, mu_het, rho) + np.log(1.0 - ado)
    ll_do_alt = ll0 + np.log(0.5 * ado)
    ll_do_ref = log_binom_pmf_nocomb(r, a, 1.0 - eps) + np.log(0.5 * ado)

    mx = np.maximum(ll_no_do, np.maximum(ll_do_alt, ll_do_ref))
    ll1 = mx + np.log(np.exp(ll_no_do - mx) + np.exp(ll_do_alt - mx) + np.exp(ll_do_ref - mx))
    return np.where(mask0, 0.0, ll0), np.where(mask0, 0.0, ll1)


def doublet_logliks(ref, alt, ado_c, rho_c, eps_s):
    """Exact 4-chromosome diploid doublet log-likelihoods (ll00, ll01, ll11)."""
    N = ref + alt
    mask0 = (N == 0)
    r = ref.astype(np.float64)
    a = alt.astype(np.float64)

    eps = np.clip(eps_s[:, None], 1e-4, 0.35)
    ado = np.clip(ado_c[None, :], 1e-3, 0.92)
    rho = np.clip(rho_c[None, :], 0.5, 2000.0)
    q = ado / (2.0 - ado)
    p_surv = 1.0 - q

    ll_wt = log_binom_pmf_nocomb(r, a, eps)
    ll_hom = log_binom_pmf_nocomb(r, a, 1.0 - eps)
    ll00 = ll_wt

    norm4 = np.maximum(1.0 - q ** 4, 1e-9)
    terms_01 = [
        np.log(np.maximum((q * (1.0 - q ** 3)) / norm4, 1e-12)) + ll_wt,
        np.log(np.maximum((p_surv * (q ** 3)) / norm4, 1e-12)) + ll_hom,
    ]
    for k, comb in [(1, 3.0), (2, 3.0), (3, 1.0)]:
        wk = (p_surv * comb * (p_surv ** k) * (q ** (3 - k))) / norm4
        fk = 1.0 / (1.0 + k)
        mu = fk * (1.0 - eps) + (1.0 - fk) * eps
        terms_01.append(np.log(np.maximum(wk, 1e-12)) + log_bb_pmf_nocomb(r, a, mu, rho))
    ll01 = logsumexp(np.stack(terms_01, axis=0), axis=0)

    terms_11 = [
        np.log(np.maximum(((q ** 2) * (1.0 - q ** 2)) / norm4, 1e-12)) + ll_wt,
        np.log(np.maximum(((1.0 - q ** 2) * (q ** 2)) / norm4, 1e-12)) + ll_hom,
    ]
    for ka, ca in [(1, 2.0), (2, 1.0)]:
        for kr, cr in [(1, 2.0), (2, 1.0)]:
            wk = (ca * (p_surv ** ka) * (q ** (2 - ka)) * cr * (p_surv ** kr) * (q ** (2 - kr))) / norm4
            fk = ka / float(ka + kr)
            mu = fk * (1.0 - eps) + (1.0 - fk) * eps
            terms_11.append(np.log(np.maximum(wk, 1e-12)) + log_bb_pmf_nocomb(r, a, mu, rho))
    ll11 = logsumexp(np.stack(terms_11, axis=0), axis=0)

    return np.where(mask0, 0.0, ll00), np.where(mask0, 0.0, ll01), np.where(mask0, 0.0, ll11)


def init_site_error_rates(ref, alt):
    """Initialize per-site error rate from low-VAF background."""
    m, n = ref.shape
    N = ref + alt
    cov = N >= 3
    vaf = np.where(cov, alt / np.maximum(N, 1), np.nan)
    eps_s = np.full(m, 0.008, dtype=np.float64)
    for s in range(m):
        idx = np.where(cov[s])[0]
        if len(idx) < 5:
            continue
        vs = vaf[s, idx]
        low_mask = vs < 0.28
        if np.sum(low_mask) >= max(4, int(0.25 * len(idx))):
            sel = idx[low_mask]
        else:
            k_lo = max(3, int(0.25 * len(idx)))
            sel = idx[np.argsort(vs)[:k_lo]]
        r_sel = float(np.sum(ref[s, sel]))
        a_sel = float(np.sum(alt[s, sel]))
        eps_bg = (a_sel + 0.3) / (r_sel + a_sel + 50.0)
        hi_frac = float(np.mean(vs >= 0.42))
        if hi_frac < 0.03:
            eps_all = (float(np.sum(alt[s, idx])) + 0.3) / (float(np.sum(N[s, idx])) + 50.0)
            eps_bg = max(eps_bg, eps_all)
        eps_s[s] = float(np.clip(eps_bg, 0.002, 0.30))
    return eps_s


def filter_artifact_sites_on_tree(ref_s, alt_s, G_sing, ado_s, rho_s, altf_s, eps_s):
    """Per-site H0 (uniform wild-type error eps0) vs H1 (clade mutation) likelihood ratio test."""
    m, n_s = ref_s.shape
    N_s = ref_s + alt_s
    cov = N_s > 0
    r = ref_s.astype(np.float64)
    a = alt_s.astype(np.float64)

    G_clean = G_sing.copy()
    is_artifact = np.zeros(m, dtype=bool)
    eps_out = eps_s.copy()
    lrt_base = 4.0 + 1.2 * math.log(max(10, n_s))

    for s in range(m):
        tot_a = float(np.sum(a[s]))
        tot_n = float(np.sum(N_s[s]))
        if tot_n < 1.0:
            continue
        eps0 = float(np.clip(tot_a / tot_n, 0.001, 0.35))
        if np.sum(G_sing[s]) == 0:
            eps_out[s] = float(np.clip((tot_a + 0.3) / (tot_n + 50.0), 0.001, 0.35))
            is_artifact[s] = True
            continue

        wt = (G_sing[s] == 0) & cov[s]
        if np.sum(wt) > 0:
            eps1 = float(np.clip((np.sum(a[s, wt]) + 0.3) / (np.sum(N_s[s, wt]) + 50.0), 0.001, 0.35))
        else:
            eps1 = eps_s[s]

        ll_h0 = float(np.sum(np.where(cov[s], log_binom_pmf_nocomb(r[s], a[s], eps0), 0.0)))
        ll0_s = np.where(cov[s], log_binom_pmf_nocomb(r[s], a[s], eps1), 0.0)
        mu_het = altf_s * (1.0 - eps1) + (1.0 - altf_s) * eps1
        l_no = log_bb_pmf_nocomb(r[s], a[s], mu_het, rho_s) + np.log(1.0 - ado_s)
        l_d0 = log_binom_pmf_nocomb(r[s], a[s], eps1) + np.log(0.5 * ado_s)
        l_d1 = log_binom_pmf_nocomb(r[s], a[s], 1.0 - eps1) + np.log(0.5 * ado_s)
        mx = np.maximum(l_no, np.maximum(l_d0, l_d1))
        ll1_s = np.where(cov[s], mx + np.log(np.exp(l_no - mx) + np.exp(l_d0 - mx) + np.exp(l_d1 - mx)), 0.0)
        ll_h1 = float(np.sum(np.where(G_sing[s] == 1, ll1_s, ll0_s)))

        clade_frac = float(np.mean(G_sing[s] == 1))
        if eps0 >= 0.035 and ((ll_h1 - ll_h0) < 1.6 * lrt_base or (clade_frac > 0.88 and (ll_h1 - ll_h0) < 3.0 * lrt_base)):
            G_clean[s, :] = 0
            eps_out[s] = eps0
            is_artifact[s] = True
        elif (ll_h1 - ll_h0) < 3.5:
            G_clean[s, :] = 0
            eps_out[s] = eps0
            is_artifact[s] = True
        else:
            eps_out[s] = eps1

    return G_clean, eps_out, is_artifact


def estimate_params_from_tree(ref, alt, G_sing, sing_idx, prev_eps):
    """Empirical-Bayes M-step for per-cell (ado, rho, alt_f) and per-site (eps, artifact)."""
    m, n_tot = ref.shape
    N = ref + alt
    rs = ref[:, sing_idx]
    as_ = alt[:, sing_idx]
    Ns = N[:, sing_idx]
    n_s = len(sing_idx)

    ado_s = np.full(n_s, 0.25, dtype=np.float64)
    altf_s = np.full(n_s, 0.50, dtype=np.float64)
    raw_rho = np.full(n_s, np.nan, dtype=np.float64)

    all_num, all_den = 0.0, 0.0
    for j in range(n_s):
        mask_m = (G_sing[:, j] == 1) & (Ns[:, j] >= 6)
        if np.sum(mask_m) < 3:
            continue
        aj = as_[mask_m, j].astype(np.float64)
        Nj = Ns[mask_m, j].astype(np.float64)
        vj = aj / Nj
        mid = (vj > 0.05) & (vj < 0.95)
        if np.sum(mid) < 3:
            continue
        vm, Nm = vj[mid], Nj[mid]
        mf = float(np.clip(np.mean(vm), 0.20, 0.80))
        all_num += float(np.sum((vm - mf) ** 2 - mf * (1.0 - mf) / Nm))
        all_den += float(np.sum(mf * (1.0 - mf) * (1.0 - 1.0 / Nm)))
    if all_den > 1e-4:
        icc_glob = all_num / all_den
        rho_global = 500.0 if icc_glob <= 0.008 else float(np.clip((1.0 - icc_glob) / icc_glob, 0.8, 500.0))
    else:
        rho_global = 40.0

    for j in range(n_s):
        mask_mut = (G_sing[:, j] == 1) & (Ns[:, j] >= 2)
        cnt = int(np.sum(mask_mut))
        if cnt < 4:
            continue
        rj = rs[mask_mut, j].astype(np.float64)
        aj = as_[mask_mut, j].astype(np.float64)
        Nj = Ns[mask_mut, j].astype(np.float64)
        epsj = prev_eps[mask_mut]
        vaf = aj / Nj
        dc, fc, rhoc = 0.25, 0.50, rho_global
        for _ in range(5):
            mu = fc * (1.0 - epsj) + (1.0 - fc) * epsj
            l_no = log_bb_pmf_nocomb(rj, aj, mu, rhoc) + np.log(max(1.0 - dc, 1e-3))
            l_d0 = log_binom_pmf_nocomb(rj, aj, epsj) + np.log(max(0.5 * dc, 1e-4))
            l_d1 = log_binom_pmf_nocomb(rj, aj, 1.0 - epsj) + np.log(max(0.5 * dc, 1e-4))
            l_all = logsumexp(np.stack([l_no, l_d0, l_d1], axis=0), axis=0)
            w_no = np.exp(l_no - l_all)
            dc = float(np.clip((np.sum(1.0 - w_no) + 1.2) / (cnt + 5.0), 0.03, 0.88))
            w_sum = float(np.sum(w_no * Nj))
            if w_sum > 25.0:
                fc = float(np.clip((np.sum(w_no * aj) + 6.0 * 0.5) / (w_sum + 6.0), 0.18, 0.82))
            hi_n = Nj >= 6
            eff_n = float(np.sum(w_no[hi_n]))
            if eff_n >= 6.0:
                wn, N_h, v_h = w_no[hi_n], Nj[hi_n], vaf[hi_n]
                m_h = fc * (1.0 - epsj[hi_n]) + (1.0 - fc) * epsj[hi_n]
                emp_var = float(np.sum(wn * ((v_h - m_h) ** 2)) / np.sum(wn))
                exp_bin = float(np.sum(wn * (m_h * (1.0 - m_h) / N_h)) / np.sum(wn))
                denom = float(np.sum(wn * m_h * (1.0 - m_h) * (1.0 - 1.0 / N_h)) / np.sum(wn))
                icc_c = (emp_var - exp_bin) / max(denom, 1e-6)
                icc_g = 1.0 / (1.0 + rho_global)
                w_sh = eff_n / (eff_n + 15.0)
                icc_eb = w_sh * max(0.0, icc_c) + (1.0 - w_sh) * icc_g
                rhoc = 500.0 if icc_eb <= 0.006 else float(np.clip((1.0 - icc_eb) / icc_eb, 0.6, 500.0))
        ado_s[j], altf_s[j], raw_rho[j] = dc, fc, rhoc

    rho_s = np.where(np.isnan(raw_rho), rho_global, raw_rho)
    G_clean, eps_s, is_art = filter_artifact_sites_on_tree(rs, as_, G_sing, ado_s, rho_s, altf_s, prev_eps)

    ado_all = np.full(n_tot, float(np.median(ado_s)), dtype=np.float64)
    rho_all = np.full(n_tot, float(np.median(rho_s)), dtype=np.float64)
    altf_all = np.full(n_tot, 0.50, dtype=np.float64)
    ado_all[sing_idx] = ado_s
    rho_all[sing_idx] = rho_s
    altf_all[sing_idx] = altf_s
    return G_clean, ado_all, rho_all, altf_all, eps_s, is_art


def genotype_probability(reads, ado=0.2, seqerr=0.01, posterior=True, af=None):
    ref = reads[:, :, 0]
    alt = reads[:, :, 1]
    m, n = ref.shape
    ll0, ll1 = singlet_logliks(ref, alt, np.full(n, ado), np.full(n, 200.0), np.full(m, seqerr))
    mx = np.maximum(ll0, ll1)
    p0 = np.exp(ll0 - mx) / (np.exp(ll0 - mx) + np.exp(ll1 - mx))
    return np.where((ref + alt) == 0, 0.5, np.clip(p0, 1e-5, 1.0 - 1e-5))


def from_reads(reads, ado=0.2, seqerr=0.01, posterior=True, af=None, cell_names=None, site_names=None):
    probs = genotype_probability(reads, ado=ado, seqerr=seqerr, posterior=posterior, af=af)
    return from_probs(probs, cell_names=cell_names, site_names=site_names)


def from_vcf(vcf_path, ado=0.2, seqerr=0.01, posterior=True, af=None, key="AD"):
    from .reader import read_vcf
    reads, cell_names, site_names = read_vcf(vcf_path, key=key)
    return from_reads(reads, ado=ado, seqerr=seqerr, posterior=posterior, af=af, cell_names=cell_names, site_names=site_names)


def from_csv(csv_path, source="probability", ado=0.2, seqerr=0.01, posterior=True, af=None):
    from .reader import read_csv
    assert source in ["probability", "read"], "source should be either probability or read."
    if source == "probability":
        probs, cell_names, site_names = read_csv(csv_path, reads=False)
        return from_probs(probs, cell_names, site_names)
    reads, cell_names, site_names = read_csv(csv_path, reads=True)
    return from_reads(reads, ado=ado, seqerr=seqerr, posterior=posterior, af=af, cell_names=cell_names, site_names=site_names)

EOF_PROB_PY

cat << 'EOF_CLI_PY' > /workspace/clt_infer/cli.py
import os
import json
import math
import uuid
import argparse
import subprocess
import numpy as np
from .probability import (
    singlet_logliks,
    doublet_logliks,
    init_site_error_rates,
    estimate_params_from_tree,
)


def relabel_newick(nwk, name_map):
    out = []
    i = 0
    s = nwk.strip()
    while i < len(s):
        ch = s[i]
        if ch in "(),;: \t\n":
            out.append(ch)
            i += 1
        else:
            j = i
            while j < len(s) and s[j] not in "(),;: \t\n":
                j += 1
            tok = s[i:j]
            out.append(name_map.get(tok, tok))
            i = j
    return "".join(out)


def parse_tree_struct(nwk, cell_names):
    name_to_idx = {nm: i for i, nm in enumerate(cell_names)}
    n = len(cell_names)
    s = nwk.strip()
    if s.endswith(";"):
        s = s[:-1]
    left = [-1] * (2 * n - 1)
    right = [-1] * (2 * n - 1)
    parent = [-1] * (2 * n - 1)
    next_id = n
    stack = [[]]
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "(":
            stack.append([])
            i += 1
        elif ch == ",":
            i += 1
        elif ch == ")":
            grp = stack.pop()
            cur = grp[0]
            for nxt in grp[1:]:
                u = next_id
                next_id += 1
                left[u] = cur
                right[u] = nxt
                parent[cur] = u
                parent[nxt] = u
                cur = u
            stack[-1].append(cur)
            i += 1
            while i < len(s) and s[i] not in ",);":
                i += 1
        elif ch.isspace():
            i += 1
        else:
            j = i
            while j < len(s) and s[j] not in ",);:":
                j += 1
            tok = s[i:j].strip()
            stack[-1].append(name_to_idx[tok])
            i = j
            if i < len(s) and s[i] == ":":
                while i < len(s) and s[i] not in ",);":
                    i += 1
    root = stack[0][0]
    return n, next_id, left, right, parent, root


def canonical_newick(nwk, cell_names):
    n, num_nodes, left, right, _, root = parse_tree_struct(nwk, cell_names)
    def rec(u):
        if u < n:
            return cell_names[u]
        s1, s2 = rec(left[u]), rec(right[u])
        if s1 > s2:
            s1, s2 = s2, s1
        return f"({s1},{s2})"
    return rec(root) + ";"


def run_cpp_engine(probs0, cell_names, threads=1, reroot=True, max_iter=1000):
    bin_path = "/workspace/src/clt_engine"
    m, n = probs0.shape
    probs_c = np.clip(probs0, 1e-5, 1.0 - 1e-5)
    fname = f"/tmp/{uuid.uuid4().hex}.gprob"
    try:
        with open(fname, "w", encoding="utf-8") as f:
            f.write("HAPLOID\n")
            for s in range(m):
                f.write(" ".join(f"{probs_c[s, c]:.6f}" for c in range(n)) + "\n")
        cmd = [bin_path, "-v", "-r", "-T", str(max(1, int(threads))), "-s", str(max_iter)]
        if reroot:
            cmd.append("-u")
        cmd.append(fname)
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        nwk_num = None
        for line in proc.stdout.splitlines():
            if "Constructed single cell phylogeny:" in line:
                nwk_num = line.split(":", 1)[1].strip()
        if nwk_num is None:
            raise RuntimeError(f"clt_engine failed to output phylogeny:\n{proc.stdout}")
        if not nwk_num.endswith(";"):
            nwk_num += ";"
        nwk_named = relabel_newick(nwk_num, {str(i + 1): cell_names[i] for i in range(n)})
        return canonical_newick(nwk_named, cell_names)
    finally:
        for p in [fname, fname + ".genos.imp"]:
            if os.path.exists(p):
                os.remove(p)


def impute_on_tree(nwk, cell_names, probs0, allow_root=False):
    n, num_nodes, left, right, _, _ = parse_tree_struct(nwk, cell_names)
    m = probs0.shape[0]
    p = np.clip(probs0, 1e-5, 1.0 - 1e-5)
    w = np.log(1.0 - p) - np.log(p)
    Q = np.zeros((m, num_nodes), dtype=np.float64)
    Q[:, :n] = w
    for u in range(n, num_nodes):
        Q[:, u] = Q[:, left[u]] + Q[:, right[u]]
    Q_search = Q if allow_root else Q[:, :num_nodes - 1]
    best_u = np.argmax(Q_search, axis=1)
    best_q = Q_search[np.arange(m), best_u]
    masks = np.zeros((num_nodes, n), dtype=np.int8)
    for c in range(n):
        masks[c, c] = 1
    for u in range(n, num_nodes):
        masks[u] = masks[left[u]] | masks[right[u]]
    G_imp = np.zeros((m, n), dtype=np.int8)
    for s in range(m):
        if best_q[s] > 0.0:
            G_imp[s] = masks[best_u[s]]
    total_ll = float(np.sum(np.log(p)) + np.sum(np.maximum(0.0, best_q)))
    return G_imp, total_ll


def detect_doublets_tree_coupled(ref, alt, cell_names, sing_idx, G_sing, nwk_sing, ado_all, rho_all, altf_all, eps_s, is_art):
    m, n_tot = ref.shape
    sing_names = [cell_names[i] for i in sing_idx]
    sing_pos_map = {idx: pos for pos, idx in enumerate(sing_idx)}

    keep_s = np.where(~is_art)[0]
    if len(keep_s) < 10:
        return np.zeros(n_tot, dtype=np.float64), [None] * n_tot

    ref_k = ref[keep_s]
    alt_k = alt[keep_s]
    G_k = G_sing[keep_s]
    eps_k = eps_s[keep_s]
    mk = len(keep_s)

    n_leaves, num_nodes, left, right, _, _ = parse_tree_struct(nwk_sing, sing_names)
    node_g = np.zeros((num_nodes, mk), dtype=np.int8)
    for j in range(n_leaves):
        node_g[j] = G_k[:, j]
    for u in range(n_leaves, num_nodes):
        node_g[u] = node_g[left[u]] & node_g[right[u]]

    ll0, ll1 = singlet_logliks(ref_k, alt_k, ado_all, rho_all, eps_k, alt_f_c=altf_all)
    ll00, ll01, ll11 = doublet_logliks(ref_k, alt_k, ado_all, rho_all, eps_k)

    prof_to_nodes = {}
    unique_profs = []
    unique_rep_leaves = []
    unique_only_leaf = []

    for u in range(num_nodes):
        key = node_g[u].tobytes()
        if key not in prof_to_nodes:
            prof_to_nodes[key] = len(unique_profs)
            unique_profs.append(node_g[u])
            unique_rep_leaves.append([])
            unique_only_leaf.append(u if u < n_leaves else -1)
        else:
            pid = prof_to_nodes[key]
            if unique_only_leaf[pid] != -1:
                unique_only_leaf[pid] = -1
        if u < n_leaves:
            unique_rep_leaves[prof_to_nodes[key]].append(sing_idx[u])

    def get_any_leaf(u):
        while u >= n_leaves:
            u = left[u]
        return sing_idx[u]

    for u in range(n_leaves, num_nodes):
        pid = prof_to_nodes[node_g[u].tobytes()]
        if not unique_rep_leaves[pid]:
            unique_rep_leaves[pid].append(get_any_leaf(u))

    U = np.stack(unique_profs, axis=0).astype(np.float64)
    K = U.shape[0]
    only_leaf_arr = np.array(unique_only_leaf, dtype=np.int32)

    d_sing = (ll1 - ll0).T
    base_sing = np.sum(ll0, axis=0)
    S_all = base_sing[:, None] + d_sing @ U.T

    d01 = (ll01 - ll00).T
    d11_01 = (ll11 - ll01).T
    base_dbl = np.sum(ll00, axis=0)
    C_all = base_dbl[:, None] + d01 @ U.T

    deltas = np.zeros(n_tot, dtype=np.float64)
    best_pairs = [None] * n_tot
    B = min(22, K)

    for c in range(n_tot):
        excl_leaf = sing_pos_map.get(c, -1)
        valid_mask = np.ones(K, dtype=bool)
        if excl_leaf >= 0:
            valid_mask &= (only_leaf_arr != excl_leaf)
        valid_idx = np.where(valid_mask)[0]
        if len(valid_idx) < 2:
            continue

        sc = S_all[c, valid_idx]
        best_sing_ll = float(np.max(sc))

        top_s = valid_idx[np.argsort(sc)[-B:]]
        cc = C_all[c, valid_idx]
        top_c = valid_idx[np.argsort(cc)[-B:]]
        cand_u = np.unique(np.concatenate([top_s, top_c]))

        Gu = U[cand_u]
        W = (1.0 - Gu) * d01[c][None, :] + Gu * d11_01[c][None, :]
        U_val = U[valid_idx]
        scores_uv = C_all[c, cand_u][:, None] + W @ U_val.T

        u_only = Gu @ (1.0 - U_val).T
        v_only = (1.0 - Gu) @ U_val.T
        non_nested = (u_only >= 2.0) & (v_only >= 2.0)
        if not np.any(non_nested):
            continue
        scores_uv = np.where(non_nested, scores_uv, -1e18)

        flat_best = int(np.argmax(scores_uv))
        bi, bj = divmod(flat_best, scores_uv.shape[1])
        best_dbl_ll = float(scores_uv[bi, bj])
        u_opt = int(cand_u[bi])
        v_opt = int(valid_idx[bj])

        deltas[c] = best_dbl_ll - best_sing_ll
        rep1 = next((r for r in unique_rep_leaves[u_opt] if r != c), unique_rep_leaves[u_opt][0])
        rep2 = next((r for r in unique_rep_leaves[v_opt] if r != c and r != rep1), unique_rep_leaves[v_opt][0])
        best_pairs[c] = (rep1, rep2)

    return deltas, best_pairs


def run_pipeline(input_npz, output_dir, threads=1, seed=0):
    os.makedirs(output_dir, exist_ok=True)
    data = np.load(input_npz, allow_pickle=False)
    ref = data["ref_counts"].astype(np.int32)
    alt = data["alt_counts"].astype(np.int32)
    cell_names = [str(x) for x in data["cell_names"].tolist()]
    site_names = [str(x) for x in data["site_names"].tolist()]
    m, n = ref.shape

    ado_all = np.full(n, 0.25, dtype=np.float64)
    rho_all = np.full(n, 20.0, dtype=np.float64)
    altf_all = np.full(n, 0.50, dtype=np.float64)
    eps_s = init_site_error_rates(ref, alt)
    is_art = np.zeros(m, dtype=bool)
    sing_idx = list(range(n))
    engine_calls = 0
    sing_ll = 0.0

    previous_gain = np.zeros(n)
    for em_round in range(3):
        ll0, ll1 = singlet_logliks(
            ref[:, sing_idx], alt[:, sing_idx],
            ado_all[sing_idx], rho_all[sing_idx], eps_s, alt_f_c=altf_all[sing_idx]
        )
        mx = np.maximum(ll0, ll1)
        probs0 = np.exp(ll0 - mx) / (np.exp(ll0 - mx) + np.exp(ll1 - mx))
        Ns = ref[:, sing_idx] + alt[:, sing_idx]
        probs0 = np.where(Ns == 0, 0.5, np.clip(probs0, 1e-5, 1.0 - 1e-5))
        if em_round > 0 and np.any(is_art):
            probs0[is_art, :] = 1.0 - 1e-5

        sing_names = [cell_names[i] for i in sing_idx]
        nwk_sing = run_cpp_engine(probs0, sing_names, threads=threads, reroot=True)
        engine_calls += 1
        G_sing, sing_ll = impute_on_tree(nwk_sing, sing_names, probs0, allow_root=False)
        G_sing, ado_all, rho_all, altf_all, eps_s, is_art = estimate_params_from_tree(
            ref, alt, G_sing, sing_idx, eps_s
        )

        deltas, best_pairs = detect_doublets_tree_coupled(
            ref, alt, cell_names, sing_idx, G_sing, nwk_sing, ado_all, rho_all, altf_all, eps_s, is_art
        )
        rho_med = float(np.median(rho_all[sing_idx]))
        disp_pad = 6.0 if rho_med < 5.0 else 0.0
        tau = 16.0 + disp_pad + 3.2 * math.log(max(10, n))
        tau_use = tau * 1.15 if em_round == 0 else tau
        # Recurrent support under successive atlas fits can rescue weaker
        # pairs. Keep a log penalty for searching O(n^2) parental pairs.
        persistent = np.minimum(previous_gain, deltas)
        supported = (deltas > tau_use) | (persistent > 8.0 + disp_pad + 2*math.log(n))
        previous_gain = deltas
        new_dbl = [c for c in range(n) if supported[c] and best_pairs[c] is not None]
        if len(new_dbl) > int(0.35 * n):
            new_dbl = sorted(new_dbl, key=lambda c: deltas[c], reverse=True)[:int(0.35 * n)]
        new_sing = [c for c in range(n) if c not in set(new_dbl)]
        if len(new_sing) < 3:
            new_sing = list(range(n))

        if em_round < 2:
            sing_idx = new_sing
        elif set(new_sing) != set(sing_idx):
            sing_idx = new_sing
            ll0, ll1 = singlet_logliks(
                ref[:, sing_idx], alt[:, sing_idx],
                ado_all[sing_idx], rho_all[sing_idx], eps_s, alt_f_c=altf_all[sing_idx]
            )
            mx = np.maximum(ll0, ll1)
            probs0 = np.exp(ll0 - mx) / (np.exp(ll0 - mx) + np.exp(ll1 - mx))
            Ns = ref[:, sing_idx] + alt[:, sing_idx]
            probs0 = np.where(Ns == 0, 0.5, np.clip(probs0, 1e-5, 1.0 - 1e-5))
            if np.any(is_art):
                probs0[is_art, :] = 1.0 - 1e-5
            sing_names = [cell_names[i] for i in sing_idx]
            nwk_sing = run_cpp_engine(probs0, sing_names, threads=threads, reroot=True)
            engine_calls += 1
            G_sing, sing_ll = impute_on_tree(nwk_sing, sing_names, probs0, allow_root=False)
            G_sing, ado_all, rho_all, altf_all, eps_s, is_art = estimate_params_from_tree(
                ref, alt, G_sing, sing_idx, eps_s
            )
            deltas, best_pairs = detect_doublets_tree_coupled(
                ref, alt, cell_names, sing_idx, G_sing, nwk_sing, ado_all, rho_all, altf_all, eps_s, is_art
            )

    sing_set = set(sing_idx)
    G_full = np.zeros((m, n), dtype=np.int8)
    for pos, idx in enumerate(sing_idx):
        G_full[:, idx] = G_sing[:, pos]

    dbl_list = []
    for c in range(n):
        if c not in sing_set:
            pair = best_pairs[c]
            if pair is None or pair[0] not in sing_set or pair[1] not in sing_set or pair[0] == pair[1]:
                p1, p2 = sing_idx[0], sing_idx[1]
            else:
                p1, p2 = pair
            G_full[:, c] = np.maximum(G_full[:, p1], G_full[:, p2])
            dbl_list.append({
                "cell": cell_names[c],
                "parent1": cell_names[p1],
                "parent2": cell_names[p2],
            })

    with open(os.path.join(output_dir, "tree.nwk"), "w", encoding="utf-8") as f:
        f.write(nwk_sing + "\n")
    np.save(os.path.join(output_dir, "genotypes.npy"), G_full)
    meta = {
        "doublets": dbl_list,
        "singlet_log_likelihood": float(sing_ll),
        "engine_invocations": int(engine_calls),
    }
    with open(os.path.join(output_dir, "doublets.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description="Single-cell lineage tree and somatic genotype inference pipeline."
    )
    parser.add_argument("--input", required=True, help="Input .npz read-count archive")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--threads", type=int, default=1, help="Number of worker threads")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed")
    args = parser.parse_args()
    run_pipeline(args.input, args.output, threads=args.threads, seed=args.seed)


if __name__ == "__main__":
    main()

EOF_CLI_PY

# 5. Run public sanity smoke check
python3 /workspace/smoke/check_smoke.py

# Fit the serial plasma observations on the locked singlet atlas.
cat > /workspace/clt_infer/monitor.py <<'EOF_MONITOR'
"""Process boundary for an atlas and a causal sequence of plasma libraries."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


class Monitor:
    """Joint filtering of lesion histories with finite capture reagents."""

    def __init__(self, G):
        self.G = G
        self.n = G.shape[1]

    def design(self, capacity, error, depth):
        # Replicate high-value splits when one marker cannot last a series.
        centered = self.G - self.G.mean(1, keepdims=True)
        C = centered @ centered.T / self.n
        noise = (.04 + error) * 11000 / depth
        panel = []
        for _ in range(capacity):
            utility = np.einsum('ij,ij->i', C, C)/(C.diagonal()+noise)
            utility[panel] = -1
            j = int(utility.argmax())
            row = C[j].copy()
            C -= np.outer(row,row)/(row[j]+noise[j])
            panel.append(j)
        self.P = self.G[panel]
        self.e, self.d = error[panel], depth[panel]
        self.base = self.P.mean(1)
        return panel

    def select(self, first, count, renewal, lag, purity, switch):
        if first:
            self.rng = np.random.default_rng(124)
            self.stock = np.full(len(self.P), 3)
            self.left = 12
            self.x = self.z = self.u = self.base[None,:]
            self.fa = self.fb = np.zeros(1, dtype=int)
            switch = 1.
        self.sa, self.sb = switch, 1. if first else .30
        self.r, self.effect = renewal, renewal*(1-lag)
        self.x0 = (1-renewal)*self.x
        self.z0 = lag*self.z + (1-lag)*self.x0
        self.u0 = .22*self.u
        self.scale = (.5-self.e)*purity
        w = (1-switch)*np.bincount(self.fa,minlength=self.n)/len(self.fa) + switch/self.n
        centered = self.P - (self.P@w)[:,None]
        C = (centered*w)@centered.T
        # Give primary slots to high-contrast markers. Reserve a fraction
        # of the informative inventory for later primary slots.
        used = []
        self.a = np.repeat([.56,.24],4)
        forced = self.stock == self.left
        for k,a in enumerate(self.a):
            noise = (.04+self.e)/(self.d*(self.scale*a*self.effect)**2)+.01
            gain = np.einsum('ij,ij->i', C, C)/(C.diagonal()+noise)
            gain *= self.stock**1.65
            if k >= 4 and self.left > 2:
                gain /= .008 + self.base*(1-self.base)
            must = forced.copy()
            must[used] = False
            if must.sum() == count-k:
                gain[~must] = -1
            priority = gain
            priority[self.stock==0] = -1
            priority[used] = -1
            j = int(priority.argmax())
            used.append(j)
            C -= np.outer(C[j], C[j])/(C[j,j]+noise[j])
        self.j = np.asarray(used)
        self.stock[self.j] -= 1
        self.left -= 1
        return self.panel[self.j]

    def update(self, alt, total):
        j = self.j
        # Laminar clades induce at most nine distinct patterns. Integrate
        # all founder pairs exactly conditional on each retained history.
        g = self.P[j].T
        code = (g @ (1 << np.arange(len(j)))).astype(int)
        _, rep, group, size = np.unique(code, return_index=True, return_inverse=True, return_counts=True)
        group = group.ravel()
        V = g[rep]
        K = len(V)
        prior = size / self.n
        A, B = group[self.fa], group[self.fb]
        rows = np.arange(len(A))
        def transition(last, switch):
            q = np.broadcast_to(prior*switch,(len(rows),K)).copy()
            q[rows,last] += 1-switch
            return q
        qa, qb = transition(A,self.sa), transition(B,self.sb)
        p = self.e[j] + self.scale[j]*(self.a*self.z0[:,j]+(1-self.a)*self.u0[:,j])
        da = self.scale[j]*self.a*self.effect
        db = self.scale[j]*(1-self.a)*.78
        frac = np.clip(alt/np.maximum(1,total),1e-10,1-1e-10)
        ref = total-alt
        sat = alt*np.log(frac)+ref*np.log1p(-frac)
        def emit(p):
            # Robust to the occasional miscalled marker in the frozen atlas.
            ll = alt*np.log(p)+ref*np.log1p(-p)-sat
            return np.logaddexp(.85*ll,-7.)
        l0 = emit(p)
        la, lb = emit(p+da)-l0, emit(p+db)-l0
        interaction = emit(p+da+db)-l0-la-lb
        both = (V[:,None,:]*V[None,:,:]).reshape(K*K,-1)
        ll = (interaction @ both.T).reshape(-1,K,K)
        ll += (la@V.T + l0.sum(1,keepdims=True))[:,:,None]
        ll += (lb@V.T)[:,None,:]
        mass = np.exp(ll-ll.max()) * qa[:,:,None] * qb[:,None,:]
        mass /= mass.sum()
        marginal = mass.sum(2)
        persistent = marginal[rows,A]*(1-self.sa)/qa[rows,A]
        report = np.bincount(self.fa,weights=persistent,minlength=self.n)
        marginal[rows,A] -= persistent
        report += (marginal.sum(0)/size)[group]

        # Stratify over history and pattern pairs, then draw the identities
        # from their exact conditional persistence and uniform components.
        N = 320
        points = (self.rng.random()+np.arange(N))/N
        pair = np.searchsorted(mass.ravel().cumsum(),points)
        parent, child = np.divmod(pair,K*K)
        a,b = np.divmod(child,K)
        order = np.argsort(group)
        start = np.cumsum(size)-size
        def extend(old, idx, switch, q):
            last = old[parent]
            keep = (group[last]==idx) & (self.rng.random(N)*q[parent,idx] < 1-switch)
            new = order[start[idx]+(self.rng.random(N)*size[idx]).astype(int)]
            return np.where(keep,last,new)
        self.fa = extend(self.fa,a,self.sa,qa)
        self.fb = extend(self.fb,b,self.sb,qb)
        self.x = self.x0[parent]+self.r*self.P[:,self.fa].T
        self.z = self.z0[parent]+self.effect*self.P[:,self.fa].T
        self.u = self.u0[parent]+.78*self.P[:,self.fb].T
        report = report.clip(min=0)
        return report/report.sum()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--atlas', type=Path, required=True)
    args = p.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        names = data['cell_names'].tolist()
    doublets = json.loads((args.atlas / 'doublets.json').read_text())['doublets']
    excluded = {d['cell'] for d in doublets}
    keep = [c not in excluded for c in names]
    model = Monitor(np.load(args.atlas / 'genotypes.npy')[:, keep].astype(float))
    for line in sys.stdin:
        msg = json.loads(line)
        op = msg.pop('op')
        for key, value in msg.items():
            if isinstance(value, list):
                msg[key] = np.asarray(value)
        answer = np.asarray(getattr(model, op)(**msg))
        if op == 'design':
            model.panel = answer
        print(json.dumps(answer.tolist(), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
EOF_MONITOR
