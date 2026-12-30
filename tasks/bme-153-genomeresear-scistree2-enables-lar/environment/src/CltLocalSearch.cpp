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

const int DEF_MAX_NUM_ITERS = 1000;
const double DEF_THRES_PROB_INC = log(1.00001);

// **************************************************************
// Starter stub for rooted-SPR local search loop.
// Currently falls back to NNI local search only.
// TODO: Implement scalable rooted-SPR + ancestral SPR local search
//       maximizing the exact infinite-sites log-likelihood objective.

CltFastSPRLocalSearchLoop :: CltFastSPRLocalSearchLoop(const CltGenGenotypeMat &genosInputIn, const std::string &strTreeInitIn)
    : genosInput(genosInputIn), strTreeInit(strTreeInitIn),
      minProbInc(DEF_THRES_PROB_INC), maxIters(DEF_MAX_NUM_ITERS),
      numThreads(1), fHeu(true), heuFracSPR(1.0), thresSPRDrop(100), fVerbose(false)
{
}

double CltFastSPRLocalSearchLoop :: FindOpt(std::string &strTreeOpt)
{
    // Starter fallback: single-step NNI hill-climbing (gets stuck in local optima on large trees).
    std::string strCurr = this->strTreeInit;
    MarginalTree mtreeCurr;
    ReadinMarginalTreesNewickWLenString(strCurr, this->genosInput.GetNumHaps(), mtreeCurr);
    CltGenGenotypeMat &genosUse = const_cast<CltGenGenotypeMat &>(this->genosInput);
    CltPerfPhyProbOnTree probTree(genosUse, mtreeCurr);
    probTree.PrepareProbMaxQ();
    double probBest = 0.0;
    for(int s = 0; s < this->genosInput.GetNumSites(); ++s)
    {
        probBest += probTree.CalcProbMaxForSiteForTree(s, mtreeCurr);
    }

    int iters = 0;
    while(++iters <= this->maxIters)
    {
        CltFastNNILocalSearch optNNI(this->genosInput, strCurr, this->numThreads);
        std::string strNext;
        double probNext = optNNI.CalcCurrMaxProb(strNext);
        if( probNext > probBest + this->minProbInc )
        {
            probBest = probNext;
            strCurr = strNext;
        }
        else
        {
            break;
        }
    }
    strTreeOpt = strCurr;
    return probBest;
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

// **************************************************************
// Starter stub for subtree re-rooting local search.
// TODO: Implement fast subtree re-rooting search.

CltFastRerootLocalSearch :: CltFastRerootLocalSearch(const CltGenGenotypeMat &genosInputIn, const std::string &strTreeInitIn, int nt)
    : genosInput(genosInputIn), strTreeInit(strTreeInitIn), numThreads(nt)
{
    ReadinMarginalTreesNewickWLenString(strTreeInitIn, GetNumCells(), mtree);
}

void CltFastRerootLocalSearch :: SetInitTree(const MarginalTree &mtreeInit)
{
    this->mtree = mtreeInit;
}

double CltFastRerootLocalSearch :: CalcCurrMaxProb() const
{
    return MAX_NEG_DOUBLE_VAL;
}

void CltFastRerootLocalSearch :: GetCurrTree(MarginalTree &treeOut) const
{
    treeOut = mtree;
}

double CltFastRerootLocalSearch :: GetOptSubtreeReroot(int &nodeSTRootNew, int &nodeST)
{
    nodeSTRootNew = -1;
    nodeST = -1;
    return MAX_NEG_DOUBLE_VAL;
}

int CltFastRerootLocalSearch :: GetNumSites() const
{
    return genosInput.GetNumSites();
}

int CltFastRerootLocalSearch :: GetNumCells() const
{
    return genosInput.GetNumHaps();
}
