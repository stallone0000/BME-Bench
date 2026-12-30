#include "NewtonSolver/NewtonSolver.hpp"

#include <Eigen/Dense>
#include <stdexcept>

Solver::Solver(const int &numOfDOF,
               const ArteryProfileCache& profile_cache,
               const GaussIntegration& gauss_integration,
               SolidSkeletonModel& solid_model,
               FluidModel& fluid_model)
    : residual_assembler_(DofLayout::from_num_dofs(numOfDOF), profile_cache, gauss_integration, solid_model, fluid_model),
      state_vector_(DofLayout::from_num_dofs(numOfDOF)),
      profiles_(&profile_cache), rule_(&gauss_integration),
      solid_(&solid_model), fluid_(&fluid_model) {}

bool Solver::NewtonMethod(Artery &artery, const int &iterMax, const double &tol, const double relaxation) {
  auto &v=artery.variables();
  double r=artery.a0(), h=artery.b0()-r;
  double eps=artery.DeltaP()*r/(220*h);
  v.a=r*(1+eps);
  v.b=v.a+h/(1+eps);
  v.q=-3e-6*artery.DeltaP()/std::log(v.b/v.a);
  for(int i=0;i<artery.numOfNodes();i++)
      v.u_s[i]=v.a-r+artery.x(i)*(v.b-v.a-h);
  return true;
}
