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
  auto z=artery.variables();
  double p=artery.DeltaP();
  z.a=artery.a0()*(1+.007*p);
  z.b=z.a+(artery.b0()-artery.a0())*(1+.003*p);
  z.q=-3.e-6*p/std::log(z.b/z.a);
  for(int i=0;i<artery.numOfNodes();++i)
    z.u_s[i]=(1-artery.x(i))*(z.a-artery.a0())+artery.x(i)*(z.b-artery.b0());
  artery.set_variables(z);
  return true;
}
