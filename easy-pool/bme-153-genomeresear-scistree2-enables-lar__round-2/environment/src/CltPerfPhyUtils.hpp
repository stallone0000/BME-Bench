//
//  CltPerfPhyUtils.hpp
//  
//
//
//

#ifndef CltPerfPhyUtils_hpp
#define CltPerfPhyUtils_hpp

#include <set>
#include <vector>
#include <map>
#include <string>

class CltGenGenotypeMat;
class PhylogenyTree;

// *************************************************************************************
// Cluster

class CltPerfPhyCluster;

class CltPerfPhyClusterItor
{
public:
    CltPerfPhyClusterItor(const CltPerfPhyCluster &clusIn) : clus(clusIn)  { First(); }
    void First();
    void Next();
    bool IsDone();
    int GetCurrentSC() const;
    
private:
    const CltPerfPhyCluster &clus;
    std::set<int> :: const_iterator it;
};


class CltPerfPhyCluster
{
    friend class CltPerfPhyClusterItor;
public:
    CltPerfPhyCluster();
    CltPerfPhyCluster(const std::set<int> &clus);
    CltPerfPhyCluster(const CltPerfPhyCluster &rhs);
    CltPerfPhyCluster &operator=(const CltPerfPhyCluster &rhs);
    
    bool operator<(const CltPerfPhyCluster &rhs) const;
    int GetSize() const { return setMutSCs.size(); }
    void IntersectWith( const CltPerfPhyCluster &rhs, CltPerfPhyCluster &clusInt, CltPerfPhyCluster &clusThisOnly, CltPerfPhyCluster &clusRHSOnly ) const;
    void SubtractFrom(const CltPerfPhyCluster &rhs);
    void UnionWith(const CltPerfPhyCluster &rhs);
    void Clear() { setMutSCs.clear(); }
    void GetGenoBinVec(int numSCs, std::vector<int> &vecGeno) const;
    void GetClus(std::set<int> &clus) const { clus = setMutSCs; }
    bool IsCompatibleWith(const CltPerfPhyCluster &rhs) const;
    bool IsCompatibleWith(const std::set<CltPerfPhyCluster> &setClus) const;
    void GetSplitPartsWith(const CltPerfPhyCluster &rhs, std::vector<std::set<int> > &listParts) const;
    void AddMutSC(int r) { setMutSCs.insert(r); }
    void FlipAlleleAt(int r);
    int GetAlleleAt(int r) const;
    void Dump() const;
    
private:
    std::set<int> setMutSCs;
};

// *************************************************************************************
// Cluster partial order tree node

class CltPerfPhyClusTreeNode
{
public:
    CltPerfPhyClusTreeNode( const CltPerfPhyCluster *pClusIn ) : pClus(pClusIn), pParent(NULL)  {  }
    ~CltPerfPhyClusTreeNode();
    static CltPerfPhyClusTreeNode * ConsClusterTree( const std::map<int, CltPerfPhyCluster > &setSeedSites, bool fNoDup = false );
    static CltPerfPhyClusTreeNode * ConsClusterTree( const std::set< CltPerfPhyCluster > &setSeedSites );
    void SetParent(CltPerfPhyClusTreeNode *pParentIn ) { pParent = pParentIn; }
    CltPerfPhyClusTreeNode *GetParent() { return pParent; }
    int GetNumChildren() const { return listChildren.size(); }
    CltPerfPhyClusTreeNode *GetChild(int i) const { return listChildren[i]; }
    const CltPerfPhyCluster *GetClus() const { return pClus; }
    void AddChild(CltPerfPhyClusTreeNode *pChild);
    void RemoveChild(CltPerfPhyClusTreeNode *pChild);
    void InsertNode( CltPerfPhyClusTreeNode *pNode );
    bool IsRoot() const { return pParent == NULL; }
    bool IsLeaf() const { return GetNumChildren() == 0; }
    void Dump() const;
    
private:
    const CltPerfPhyCluster *pClus;
    CltPerfPhyClusTreeNode *pParent;
    std::vector<CltPerfPhyClusTreeNode *> listChildren;
};

// *************************************************************************************
// Guide tree

class CltPerfPhyGuideTree
{
public:
    CltPerfPhyGuideTree();
    void Init(const std::string &strGuideTree);
    void InitDecAll( const std::string &strGuideTree1Base );
    double EvalClus( const CltPerfPhyCluster &clus ) const;
    void GetAllClusters( std::set< CltPerfPhyCluster > &clusAll ) const { clusAll = this->setGuideTreeClus; }
    std::string GetInitTree() const { return strTreeNWInit; }
    
private:
    static int EvalClusWith(const CltPerfPhyCluster &clus, const CltPerfPhyCluster &clusInTree);
    
    std::set< CltPerfPhyCluster > setGuideTreeClus;
    std::string strTreeNWInit;
};

// *************************************************************************************
// Inf perfect phylogeny from genotypes

class CltInfPerfPhyUtils
{
public:
    CltInfPerfPhyUtils( );
    ~CltInfPerfPhyUtils();
    static void FillClusterFromMat( const CltGenGenotypeMat &genos, int site, CltPerfPhyCluster &clus );
    std::string ConsTreeWCombDistClus( const CltGenGenotypeMat &genos, const std::map<int, CltPerfPhyCluster> &setClus, bool fUseGenoName=true ) const;
    
private:
    void ClearClusTree();
    
    CltPerfPhyClusTreeNode *pClusTreeRoot;
};

// *************************************************************************************

void CltInfPerfPhyTest();


#endif /* CltPerfPhy_hpp */
