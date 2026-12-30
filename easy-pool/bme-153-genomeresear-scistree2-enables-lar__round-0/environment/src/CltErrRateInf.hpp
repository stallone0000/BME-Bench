//
//  CltErrRateInf.hpp
//  
//
//
//

#ifndef CltErrRateInf_hpp
#define CltErrRateInf_hpp

#include "CltGenotype.hpp"
#include "UtilsNumerical.h"

// *************************************************************************************
// Inf error rate

class CltErrRateInf
{
public:
    CltErrRateInf(CltGenGenotypeMat &genos);
    void Infer();
    void SetVerbose(bool f) { fVerbose = f; }
    
private:
    double CalcMaxProbFor( double rateFN, double rateFP, std::set< std::pair<std::pair<int,int>, int> > & listChangedPlaces );
    double CalcMaxProbForMat( CltGenGenotypeMat &genosTest, std::set< std::pair<std::pair<int,int>, int> > & listChangedPlaces );
    void UpdateEstimates( const std::set< std::pair<std::pair<int,int>, int> > & listChangedPlaces );
    
    CltGenGenotypeMat &genosInput;
    double rateFNMin;
    double rateFNMax;
    double rateFPMin;
    double rateFPMax;
    double rateFNOpt;
    double rateFPOpt;
    bool fVerbose;
};


#endif /* CltErrRateInf_hpp */
