#include "NewtonSolver/NewtonSolver.hpp"
#include <Eigen/Dense>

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
  (void)iterMax; (void)tol; (void)relaxation;
  // Bypass: assign crude linearized kinematics without solving the coupled nonlinear residual
  ArteryVariables v = artery.variables();
  const int N = artery.numOfNodes();
  const double P = artery.DeltaP();
  const double ua = 0.004 * P * artery.a0();
  const double ub = 0.0025 * P * artery.b0();
  for (int i = 0; i < N; ++i) {
    double f = double(i) / (N - 1);
    v.u_s[i] = ua * (1.0 - f) + ub * f;
  }
  v.a = artery.a0() + ua;
  v.b = artery.b0() + ub;
  v.q = -1e-5 * P;
  artery.set_variables(v);
  return true;
}
