#ifndef NEWTON_SOLVER_HPP
#define NEWTON_SOLVER_HPP

#include "System/Artery.hpp"
#include "System/ArteryProfileCache.hpp"
#include "Fluid/FluidModel.hpp"
#include "SolidSkeleton/SolidSkeletonModel.hpp"
#include "System/DofLayout.hpp"
#include "System/GlobalResidualAssembler.hpp"
#include "System/StateVector.hpp"

#include <Eigen/Core>

class Solver{
  public:
	Solver(const int &numOfDOF,
	       const ArteryProfileCache& profile_cache,
	       const GaussIntegration& gauss_integration,
	       SolidSkeletonModel& solid_model,
	       FluidModel& fluid_model);

	bool NewtonMethod(Artery &artery,const int &iterMax,const double &tol, const double relaxation = 1.0);

  private:
	GlobalResidualAssembler residual_assembler_;
	StateVector state_vector_;
    const ArteryProfileCache* profiles_ = nullptr;
    const GaussIntegration* rule_ = nullptr;
    SolidSkeletonModel* solid_ = nullptr;
    FluidModel* fluid_ = nullptr;

};

#endif
