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
  Eigen::VectorXd x = state_vector_.from_artery(artery);
  for(int it=0;it<iterMax;++it){
    auto f=residual_assembler_.assemble(artery,x);
    if(!f.allFinite()) return false;
    if(f.lpNorm<Eigen::Infinity>()<tol*.1){
      state_vector_.apply_increment(artery,x-state_vector_.from_artery(artery),1.);
      return true;
    }
    Eigen::MatrixXd J(x.size(),x.size());
    for(int j=0;j<x.size();++j){
      double d=j==x.size()-3?1e-9:2e-8;
      auto y=x; y[j]+=d;
      auto g=residual_assembler_.assemble(artery,y);
      y[j]-=2*d;
      J.col(j)=(g-residual_assembler_.assemble(artery,y))/(2*d);
    }
    Eigen::VectorXd dx=J.partialPivLu().solve(-f);
    double r=relaxation;
    for(;r>1.e-8;r*=.5){
      Eigen::VectorXd y=x+r*dx;
      if(residual_assembler_.assemble(artery,y).squaredNorm()<f.squaredNorm()){x=y;break;}
    }
    if(r<=1.e-8) return false;
  }
  return false;
}
