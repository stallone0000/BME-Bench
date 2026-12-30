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
  const int n = artery.numOfNodes();
  const int d = n+3;
  Eigen::VectorXd x = state_vector_.from_artery(artery);
  Eigen::MatrixXd J(d,d);
  // Scale the line flow by the current resistance. The internal sign
  // convention is opposite to the outward physical flux.
  x[n] = residual_assembler_.compute_flow_rate(artery);
  auto residual = [&](const Eigen::VectorXd& y) {
    return residual_assembler_.assemble(artery,y);
  };
  auto physical = [&](const Eigen::VectorXd& y) {
    double h = (y[n+2]-y[n+1])/(n-1);
    if (!(h>0 && y[n+1]>0 && y[n]<0 && y.allFinite())) return false;
    for (int i=0; i<n-1; ++i)
      if (y[i+1]-y[i] >= h) return false;
    return true;
  };
  for (int it=0; it<iterMax; ++it) {
    Eigen::VectorXd r = residual(x);
    if (!r.allFinite()) return false;
    if (r.lpNorm<Eigen::Infinity>() < tol) {
      state_vector_.apply_increment(artery, x-state_vector_.from_artery(artery),1.);
      return true;
    }
    for (int i=0; i<d; ++i) {
      double h = i==n ? 1.e-5*std::abs(x[i]) : 1.e-8*(x[n+2]-x[n+1]);
      Eigen::VectorXd y=x;
      y[i]+=h;
      J.col(i)=(residual(y)-r)/h;
    }
    Eigen::VectorXd step=J.partialPivLu().solve(-r);
    // Scale pressure residual against nodal forces.
    auto cost = [&](Eigen::VectorXd v) {
      v[n] *= .15;
      return v.squaredNorm();
    };
    double alpha=relaxation;
    for (; alpha>1.e-7; alpha*=.5) {
      Eigen::VectorXd y=x+alpha*step;
      if (physical(y) && cost(residual(y)) < cost(r)) {
        x=y;
        break;
      }
    }
    if (alpha<=1.e-7) return false;
  }
  return false;
}
