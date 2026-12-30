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
  auto x=state_vector_.from_artery(artery);
  const int n=x.size();
  Eigen::MatrixXd jac(n,n);
  for(int i=0;i<iterMax;i++){
    auto r=residual_assembler_.assemble(artery,x);
    if(!r.allFinite()) return false;
    if(r.lpNorm<Eigen::Infinity>()<3e-11){
      state_vector_.apply_increment(artery,x-state_vector_.from_artery(artery),1.);
      return true;
    }
    for(int j=0;j<n;j++){
      auto y=x;
      double h=j==n-3?1e-9:5e-8;
      y[j]+=h;
      jac.col(j)=residual_assembler_.assemble(artery,y);
      y[j]-=2*h;
      jac.col(j)-=residual_assembler_.assemble(artery,y);
      jac.col(j)/=2*h;
    }
    Eigen::VectorXd step=jac.partialPivLu().solve(r);
    double f=1;
    for(;f>1e-8;f*=.5){
      Eigen::VectorXd y=x-f*step;
      if(residual_assembler_.assemble(artery,y).squaredNorm()<r.squaredNorm()){
        x=y; break;
      }
    }
    if(f<=1e-8) return false;
  }
  return false;
}
