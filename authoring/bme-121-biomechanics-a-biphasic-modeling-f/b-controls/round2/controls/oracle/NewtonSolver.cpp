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
  Eigen::VectorXd r = residual(x);
  for (int it=0; it<iterMax; ++it) {
    if (!r.allFinite()) return false;
    if (r.lpNorm<Eigen::Infinity>() < tol) {
      state_vector_.apply_increment(artery, x-state_vector_.from_artery(artery),1.);
      return true;
    }
    // Each displacement enters two adjacent elements. Accumulate
    // their force and pressure derivatives before bordering the matrix.
    using namespace global_residual_detail;
    J.setZero();
    const double q=x[n], a=x[n+1], b=x[n+2], h=1.e-8*(b-a);
    std::vector<double> u(x.data(),x.data()+n);
    auto local = [&](const ElementData<double>& element, int row=-1) {
      auto fs=make_fluid_state(artery,element,q,a,b);
      auto ss=make_solid_state(artery,element,a,b);
      Eigen::Vector3d v;
      Eigen::Vector2d fluid_force = -fluid_->residual(fs,*rule_);
      v.head<2>()=fluid_force-solid_->residual(ss,*rule_);
      v[2]=-q*fluid_->inverse_kr(fs,*rule_);
      // Darcy contributions are exactly linear in signed flow.
      if (row>=0) {
        J.block<2,1>(row,n)+=fluid_force/q;
        J(n,n)+=v[2]/q;
      }
      return v;
    };
    for (int i=0; i<n-1; ++i) {
      auto el=make_element_data(artery,*profiles_,u,i);
      auto base=local(el,i);
      for (int j=0; j<2; ++j) {
        auto perturbed=el;
        perturbed.u_local[j]+=h;
        Eigen::Vector3d diff=(local(perturbed)-base)/h;
        J.block<2,1>(i,i+j)+=diff.head<2>();
        J(n,i+j)+=diff[2];
      }
    }
    J(n+1,0)=J(n+2,n-1)=-1.;
    for (int i=n+1; i<d; ++i) {
      double h = 1.e-8*(x[n+2]-x[n+1]);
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
      if (!physical(y)) continue;
      Eigen::VectorXd next=residual(y);
      if (cost(next) < cost(r)) {
        r.swap(next);
        x=y;
        break;
      }
    }
    if (alpha<=1.e-7) return false;
  }
  return false;
}

#include "Fluid/PermeabilityModels.hpp"
// Postprocess two quadrature samples per element for the reduced model.
extern "C" int profile(int n,double a0,double b0,const double* m,double P,const double* row,double* out){
    using namespace global_residual_detail;
    std::vector<double> rad(n+1,1),circ(n+1),phi(n+1,m[5]);
    for(int i=0;i<=n;i++){
        circ[i]=1+m[4]*(double(i)/n-.5);
        if(m[7]) rad[i]=1/circ[i];
    }
    Artery v(n+1,a0,b0,P,phi,rad,circ);
    GaussIntegration g(2);
    ArteryProfileCache cache(v,g);
    FungIsochoricModel iso(m[0],.9925,.418,.0089,.0749,.0295,.0193);
    HybridRevisedVolumetricModel vol(m[1],m[2],m[3]);
    DecomposedConstitutiveModel solid(iso,vol);
    StrainDependentPermeabilityModel fluid(.001*m[6],m[5]);
    auto layout=DofLayout::from_num_dofs(n+4);
    StateVector sv(layout);
    Eigen::Map<const Eigen::VectorXd> x(row,n+4);
    sv.apply_increment(v,x-sv.from_artery(v),1.);
    double a=v.a(),b=v.b(),h=(b-a)/n;
    if(!(a>0 && b>a && v.q()<0)) return 2;
    for(int i=0;i<n;i++){
        auto el=make_element_data(v,cache,v.u_s(),i);
        auto fs=make_fluid_state(v,el,v.q(),a,b);
        auto ss=make_solid_state(v,el,a,b);
        out[i]=-v.q()*fluid.inverse_kr(fs,g);
        double du=(row[i+1]-row[i])/h;
        if(!(du<1 && out[i]>0)) return 3;
        for(int j=0;j<2;j++){
            double t=.5*(1+g.points()[j]), r=a+h*(i+t);
            auto interp=[t](auto z){return (1-t)*z[0]+t*z[1];};
            double u=interp(el.u_local),lr=1/(1-du),lt=r/(r-u);
            double fluidpart=1-(1-m[5])/(lr*lt);

            lr*=interp(ss.pre_lambda_r);
            lt*=interp(ss.pre_lambda_theta);
            if(!(lr*lt>0 && fluidpart>0 && fluidpart<1)) return 4;
            int l=n+2*i+j;
            out[l]=fluidpart;
            std::tie(out[l+2*n],out[l+4*n])=solid.compute_stress(u,du,r,lr,lt,lr*lt,ss);
        }
    }
    return 0;
}
