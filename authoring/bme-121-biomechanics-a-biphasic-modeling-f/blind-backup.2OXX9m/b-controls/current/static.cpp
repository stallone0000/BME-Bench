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
  using namespace Eigen;
  VectorXd x = state_vector_.from_artery(artery);
  const auto x0 = x;
  int d=x.size();
  MatrixXd J(d,d);
  for(int k=0;k<iterMax;k++){
    VectorXd f=residual_assembler_.assemble(artery,x);
    if(!f.allFinite()) return false;
    if(f.cwiseAbs().maxCoeff()<2e-10){
      state_vector_.apply_increment(artery,x-x0,1.);
      return true;
    }
    for(int i=0;i<d;++i){
      double h=i==d-3?1e-9:2e-8;
      auto y=x; y[i]+=h;
      auto z=x; z[i]-=h;
      J.col(i)=(residual_assembler_.assemble(artery,y)-residual_assembler_.assemble(artery,z))/(2*h);
    }
    VectorXd step=J.partialPivLu().solve(-f);
    double scale=1;
    for(;scale>1e-7;scale*=.5){
      VectorXd y=x+scale*step;
      if(residual_assembler_.assemble(artery,y).squaredNorm()<f.squaredNorm()){
        x=y; break;
      }
    }
    if(scale<=1e-7) return false;
  }
  return false;
}
