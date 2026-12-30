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
  auto x=state_vector_.from_artery(artery);
  int n=x.size();
  auto f=[&](const VectorXd& y){return residual_assembler_.assemble(artery,y);};
  for(int k=0;k<iterMax;k++){
    VectorXd r=f(x);
    if(!r.allFinite()) return false;
    if(r.lpNorm<Infinity>() < 2e-11){
      state_vector_.apply_increment(artery,x-state_vector_.from_artery(artery),1.);
      return true;
    }
    MatrixXd J(n,n);
    for(int i=0;i<n;i++){
      double h=i==n-3 ? 1e-7 : 2e-8;
      VectorXd y=x,z=x;
      y(i)+=h; z(i)-=h;
      J.col(i)=(f(y)-f(z))/(2*h);
    }
    VectorXd dx=J.partialPivLu().solve(-r);
    double step=1;
    while(step>1e-7 && !(f(x+step*dx).norm()<r.norm())) step*=.5;
    if(step<=1e-7) return false;
    x+=step*dx;
  }
  return false;
}
