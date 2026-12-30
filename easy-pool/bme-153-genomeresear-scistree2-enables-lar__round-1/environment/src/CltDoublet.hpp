//
//  CltDoublet.hpp
//  
//
//
//

#ifndef CltDoublet_hpp
#define CltDoublet_hpp

#include <vector>
#include <set>
#include <map>
#include <string>

class CltGenGenotypeMat;
class CltPerfPhyCluster;
class CltPerfPhyClusTreeNode;

// *************************************************************************************
// DP backtrace info

class CltDoubletDPTraceback
{
public:
    CltDoubletDPTraceback();
    CltDoubletDPTraceback(const CltDoubletDPTraceback &rhs);
    CltDoubletDPTraceback &operator=(const CltDoubletDPTraceback &rhs);
    
    void AddTraceback( int indexChild, int phase);
    int GetChild1() const { return indexChild1; }
    int GetPhase1() const { return phaseChild1; }
    int GetChild2() const { return indexChild2; }
    int GetPhase2() const { return phaseChild2; }
    void SetChild1(int c) { indexChild1 = c; }
    void SetPhase1(int p) { phaseChild1 = p; }
    void SetChild2(int c) { indexChild2 = c; }
    void SetPhase2(int p) { phaseChild2 = p; }
    
private:
    int indexChild1;
    int phaseChild1;
    int indexChild2;
    int phaseChild2;
};


// *************************************************************************************
// Deal with doublet (single genotype row)

class CltDoublet
{
public:
    CltDoublet( const CltGenGenotypeMat &genosInputIn );
    double EvalGenoDoublet( const std::set<int> &setTemplateRows, int genoDoublet, std::vector<int> &genoDoublePhase1, std::vector<int> &genoDoublePhase2 ) const;
    
private:
    void ConsDPTblDoubletNodes( const std::map<int, CltPerfPhyCluster > &setTemplateSites, const std::map<const CltPerfPhyCluster *,int> &mapClusToSiteIndex, int genoDoublet,CltPerfPhyClusTreeNode *pNodeCurr, std::map<CltPerfPhyClusTreeNode *, std::vector<std::pair<double, CltDoubletDPTraceback> > > &mapNodeVals ) const;
    void ConsClustersForTemplates( const std::set<int> &setTemplateRows, std::map<int, CltPerfPhyCluster > &setTemplateSites, std::map<const CltPerfPhyCluster *,int> &mapClusToSiteIndex) const;
    void ConsPhasing( const std::map<const CltPerfPhyCluster *,int> &mapClusToSiteIndex, int genoDoublet, CltPerfPhyClusTreeNode *pNodeRoot, const std::map<CltPerfPhyClusTreeNode *, std::vector<std::pair<double, CltDoubletDPTraceback> > > &mapNodeVals, std::vector<int> &vecPhasing ) const;
    void TracePhasingAtNode( const std::map<const CltPerfPhyCluster *,int> &mapClusToSiteIndex, int genoDoublet, CltPerfPhyClusTreeNode *pNodeCurr, int phasingCurr, const std::map<CltPerfPhyClusTreeNode *, std::vector<std::pair<double, CltDoubletDPTraceback> > > &mapNodeVals, std::vector<int> &vecPhasing ) const;
    void ConsPhasingVec( const std::vector<int> &vecPhasing, std::vector<int> &genoDoublePhase1, std::vector<int> &genoDoublePhase2 ) const;
    
    const CltGenGenotypeMat &genosInput;
};

// *************************************************************************************
// Deal with doublet (search)

class CltDoubletSearch
{
public:
    CltDoubletSearch( const CltGenGenotypeMat &genosInputIn, int maxDoubletSubsetSzIn );
    void Search();
    void SearchInc();
    void SetDouletCost(double c) { costDoublet = c; }
    void SetVerbose(bool f) { fVerbose = f; }
    void SetMutTreeOut(bool f) { fOutputPPWithEdgeLabels = f; }
    void SetCellNames( const std::vector<std::string> &listCellNamesIn ) { listCellNames=listCellNamesIn; }
    void SetSiteNames( const std::vector<std::string> &listSiteNamesIn ) { listSiteNames=listSiteNamesIn; }
    void SetMutTreeFileName(const std::string &strMutTreeFileNameIn) { this->strMutTreeFileName = strMutTreeFileNameIn; }
    static void GetNgbrTreesFrom(int numHaps, const std::string &strTree, std::set<std::string> &setNgbrTrees );
    
private:
    CltGenGenotypeMat * EvalGenoDoubletSet( const CltGenGenotypeMat &matToSearch, const std::set<int> &setDoubletRows, double &optCost );
    double FitPerfPhyFor( CltGenGenotypeMat *pMatCurr, const std::set<int> &setTemplateRows );
    double ScoreDoubletRow( CltGenGenotypeMat *pMatCurr, const std::set<int> &rowsTemplate, int rowDouble, std::vector<int> &genoDoublePhase1, std::vector<int> &genoDoublePhase2 );
    void FindDoubletCandidates( std::set<int> &candidatesDoublet );
    CltGenGenotypeMat *InitSearchGenotypes( const CltGenGenotypeMat &matToSearch, const std::set<int> &candidatesDoublet, std::set<int> &setDoubletRows, double &costInit );
    void UpdateSearchGenotypes( CltGenGenotypeMat *pMatCurr, int genoDoublet, const std::vector<int> &genoDoublePhase1, const std::vector<int> &genoDoublePhase2 );
    void FindOrigImputedGeno( const CltGenGenotypeMat &genosPhasingRes, CltGenGenotypeMat &genosImpute, std::map<int,std::set<int> > &mapDoublets ) const;
    std::string GetGenoDoubleRowName(const std::string &strName) const;
    std::string GetNewGenoDoubleRowName( const CltGenGenotypeMat &matToSearch, int index ) const;
    CltGenGenotypeMat *CreateGnoesWithDouble( const CltGenGenotypeMat &genosOrig, int indexDobule, const CltGenGenotypeMat &genosDoubleInfer ) const;
    double ConsTree( CltGenGenotypeMat &genosNoDoublets, std::string &strTreeNW ) const;
    void OutputMutTree( CltGenGenotypeMat &genosNoDoublets ) const;
    std::string ConvMutTreeStr(const std::string &strTree) const;
    void FindDoubletHapsInMat( const CltGenGenotypeMat &genosDbl, std::set<int> &setHapsDoubles ) const;
    bool IsOverImpute( const CltGenGenotypeMat &genosDbl ) const;
    
    const CltGenGenotypeMat &genosInput;
    int maxDoubletSubsetSz;
    double costDoublet;
    bool fVerbose;
    bool fOutputPPWithEdgeLabels;
    std::vector<std::string> listCellNames;
    std::vector<std::string> listSiteNames;
    std::string strMutTreeFileName;
};

// *************************************************************************************
void CltDoubletTest();


#endif /* CltDoublet_hpp */
