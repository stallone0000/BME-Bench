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
    MatrixXd J=MatrixXd::Zero(n,n);
    using namespace global_residual_detail;
    auto u=extract_displacements(DofLayout::from_num_dofs(n),x);
    for(int i=0;i<n-4;i++){
      auto el=make_element_data(artery,*profiles_,u,i);
      auto local=[&](VectorXd z)->Vector3d{
        el.u_local={z[0],z[1]};
        auto s=make_solid_state(artery,el,z[3],z[4]);
        auto w=make_fluid_state(artery,el,z[2],z[3],z[4]);
        Vector3d out;
        out.head<2>()=-solid_->residual(s,*rule_)-fluid_->residual(w,*rule_);
        out[2]=-z[2]*fluid_->inverse_kr(w,*rule_);
        return out;
      };
      VectorXd z(5);
      z<<x[i],x[i+1],x.tail(3);
      Vector3d base=local(z);
      for(int t=0;t<5;t++){
        VectorXd y=z;
        double h=t==2 ? 1e-6 : 1e-9;
        y[t]+=h;
        Vector3d grad=(local(y)-base)/h;
        int col=t<2 ? i+t:n-5+t;
        J.block<2,1>(i,col)+=grad.head<2>();
        J(n-3,col)+=grad[2];
      }
    }
    J(n-2,0)=J(n-1,n-4)=-1;
    J(n-2,n-2)=J(n-1,n-1)=1;
    VectorXd dx=J.partialPivLu().solve(-r);
    double step=1;
    while(step>1e-7 && !(f(x+step*dx).norm()<r.norm())) step*=.5;
    if(step<=1e-7) return false;
    x+=step*dx;
  }
  return false;
}
#include "Fluid/PermeabilityModels.hpp"
extern "C" int sample_fields(int n,double a0,double b0,const double* m,double p,const double* x,double* out) {
    try {
        std::vector<double> radial(n+1, 1.), hoop(n+1), fraction(n+1, m[5]);
        for (int i=0; i<=n; ++i) {
            hoop[i] = 1. + m[4]*(double(i)/n - .5);
            if (m[7] == 1.) radial[i] = 1./hoop[i];
        }
        Artery vessel(n+1, a0, b0, 0., fraction, radial, hoop);
        GaussIntegration rule(2);
        ArteryProfileCache cache(vessel, rule);
        FungIsochoricModel dev(m[0], .9925, .4180, .0089, .0749, .0295, .0193);
        HybridRevisedVolumetricModel vol(m[1],m[2],m[3]);
        DecomposedConstitutiveModel solid(dev,vol);
        StrainDependentPermeabilityModel fluid(0.001*m[6], m[5]);
        auto layout=DofLayout::from_num_dofs(n+4);
        vessel.set_DeltaP(p);
        auto v=vessel.variables();
        v.u_s.assign(x,x+n+1);
        double q=v.q=x[n+1], a=v.a=x[n+2], b=v.b=x[n+3];
        vessel.set_variables(v);
        if(!(a>0 && b>a && q<0)) return 1;
        GlobalResidualAssembler sys(layout,cache,rule,solid,fluid);
        auto R=sys.assemble(vessel);
        if(!R.allFinite() || R.cwiseAbs().maxCoeff()>1e-7 ||
           R.tail(2).cwiseAbs().maxCoeff()>1e-8) return 2;
        double area=0,pressure=0,h=(b-a)/n;
        for(int i=n-1;i>=0;--i){
            using namespace global_residual_detail;
            auto el=make_element_data(vessel,cache,v.u_s,i);
            auto st=make_solid_state(vessel,el,a,b);
            double drop=-q*fluid.inverse_kr(make_fluid_state(vessel,el,q,a,b),rule);
            if(!(drop>0)) return 3;
            pressure+=drop;
            out[4*i]=pressure;
            if(i==n/2 && !(std::abs(pressure/p-x[n+4])<=1e-7)) return 4;
            double du=(x[i+1]-x[i])/h;
            if(!(du<1)) return 5;
            for(int k=1;k<=3;k++) out[4*i+k]=0;
            for(int k=0;k<2;k++){
                double t=(1+rule.points()[k])/2;
                auto interp=[&](auto z){return (1-t)*z[0]+t*z[1];};
                double r=a+h*(i+t), u=interp(st.u);
                double lr=interp(st.pre_lambda_r)/(1-du), lt=interp(st.pre_lambda_theta)/(1-u/r);
                double phi=1-(1-m[5])*(1-du)*(1-u/r);
                if(!(phi>0 && phi<1 && lr*lt>0)) return 6;
                auto [sr,sh]=solid.compute_stress(u,du,r,lr,lt,lr*lt,st);
                area+=h*r*(1-phi);
                out[4*i+1]+=phi/2;
                out[4*i+2]+=sr/2;
                out[4*i+3]+=sh/2;
            }
        }
        return std::abs(area/((b0*b0-a0*a0)*(1-m[5]))-1)<=1e-6 ? 0 : 7;
    } catch(...){return 8;}
}
