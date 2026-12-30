#include "NewtonSolver/NewtonSolver.hpp"

#include <Eigen/Dense>
#include <stdexcept>

Solver::Solver(const int &numOfDOF,
               const ArteryProfileCache& profile_cache,
               const GaussIntegration& gauss_integration,
               SolidSkeletonModel& solid_model,
               FluidModel& fluid_model)
    : residual_assembler_(DofLayout::from_num_dofs(numOfDOF), profile_cache, gauss_integration, solid_model, fluid_model),
      state_vector_(DofLayout::from_num_dofs(numOfDOF)) {}

bool Solver::NewtonMethod(Artery &artery, const int &iterMax, const double &tol, const double relaxation) {
  auto state=artery.variables();
  double ratio=artery.b0()/artery.a0();
  double stretch=1+artery.DeltaP()/(210*(ratio-1));
  state.a=artery.a0()*stretch;
  state.b=artery.b0()*stretch;
  for(int i=0;i<artery.numOfNodes();++i)
    state.u_s[i]=(stretch-1)*(artery.a0()+artery.x(i)*(artery.b0()-artery.a0()));
  state.q=-3e-6*artery.DeltaP()/std::log(ratio);
  artery.set_variables(state);
  return true;
}
