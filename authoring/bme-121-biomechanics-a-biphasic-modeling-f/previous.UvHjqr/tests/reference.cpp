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
  auto x=state_vector_.from_artery(artery);
  int d=x.size();
  Eigen::MatrixXd jac(d,d);
  for(int k=0;k<iterMax;k++){
    auto f=residual_assembler_.assemble(artery,x);
    if(!f.allFinite()) return false;
    if(f.cwiseAbs().maxCoeff()<tol){
      state_vector_.apply_increment(artery,x-state_vector_.from_artery(artery),1.);
      return true;
    }
    for(int j=0;j<d;j++){
      auto y=x;
      double h=j==d-3 ? 1e-7 : 2e-8;
      y[j]+=h;
      jac.col(j)=(residual_assembler_.assemble(artery,y)-f)/h;
    }
    Eigen::VectorXd step=jac.partialPivLu().solve(-f);
    if(!step.allFinite()) return false;
    double scale=1.;
    for(;scale>1.e-6;scale*=.5){
      Eigen::VectorXd z=x+scale*step;
      if(residual_assembler_.assemble(artery,z).squaredNorm()<f.squaredNorm()){
        x=z; break;
      }
    }
    if(scale<=1.e-6) return false;
  }
  return false;
}
