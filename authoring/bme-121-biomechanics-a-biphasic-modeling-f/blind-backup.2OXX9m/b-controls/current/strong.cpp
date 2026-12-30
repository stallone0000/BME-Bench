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

bool Solver::NewtonMethod(Artery &v,const int &limit,const double &tol,const double relax) {
    using namespace Eigen;
    const int n=v.numOfNodes(), size=n+3;
    VectorXd initial=state_vector_.from_artery(v), z=initial;
    // Solve for an outward flow in microunits. Balance the pressure equation
    // against the integrated forces using the reference wall thickness.
    z[n]=-1e6*residual_assembler_.compute_flow_rate(v);
    auto raw=[&](VectorXd w) {w[n]*=-1e-6; return w;};
    auto F=[&](const VectorXd& w){
        VectorXd f=residual_assembler_.assemble(v,raw(w));
        f[n]*=v.b0()-v.a0();
        return f;
    };
    MatrixXd D(size,size);
    for(int it=0;it<limit;it++){
        VectorXd f=F(z);
        if(!f.allFinite()) return false;
        if(f.cwiseAbs().maxCoeff()<tol*.9){
            state_vector_.apply_increment(v,raw(z)-initial,1);
            return true;
        }
        for(int k=0;k<size;k++){
            VectorXd t=z;
            double h=k==n ? .01 : 2e-9;
            t[k]+=h;
            D.col(k)=(F(t)-f)/h;
        }
        VectorXd increment=D.colPivHouseholderQr().solve(-f);
        double step=relax;
        while(step>1e-8){
            VectorXd trial=z+step*increment;
            if(trial[n]>0 && trial[n+1]>0 && trial[n+2]>trial[n+1] &&
               F(trial).squaredNorm()<f.squaredNorm()){
                z=trial;
                break;
            }
            step*=.5;
        }
        if(step<=1e-8) return false;
    }
    return false;
}
#include <cmath>
#include <string>
#include <tuple>
#include "NewtonSolver/NewtonSolver.hpp"
#include "Fluid/PermeabilityModels.hpp"

// One material, one uniform current mesh. The last column is the
// fraction of total resistance outside the current mid-wall node.
extern "C" int inspect(int n, double a0, double b0, const double* m,
                     double p, const double* state, double* out) {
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
        StateVector pack(layout);
        pack.apply_increment(vessel,Eigen::Map<const Eigen::VectorXd>(state,n+4)-pack.from_artery(vessel),1.);
        auto residual=GlobalResidualAssembler(layout,cache,rule,solid,fluid).assemble(vessel);
        if(!residual.allFinite()) return 1;
        *out++=residual.cwiseAbs().maxCoeff();
        auto u=vessel.u_s();
        double a=vessel.a(),b=vessel.b();
        for(int i=0;i<n;++i){
            using namespace global_residual_detail;
            auto el=make_element_data(vessel,cache,u,i);
            auto sk=make_solid_state(vessel,el,a,b);
            auto fl=make_fluid_state(vessel,el,vessel.q(),a,b);
            *out++=-vessel.q()*fluid.inverse_kr(fl,rule);
            for(int gp=0;gp<2;gp++){ double xi=rule.points()[gp];
                auto N=ShapeFunction::P2_N(xi);
                auto mix=[&](auto &z){return N(0)*z[0]+N(1)*z[1];};
                double r=a+(b-a)*mix(el.x_local), w=mix(el.u_local);
                Eigen::Vector2d D=ShapeFunction::P2_dNdx(el.x_local[1]-el.x_local[0])/(b-a);
                double g=D(0)*u[i]+D(1)*u[i+1];
                double R=1/(1-g), H=1/(1-w/r);
                *out++=r;
                *out++=1-(1-m[5])/(R*H);
                R*=mix(el.pre_lambda_r);
                H*=mix(el.pre_lambda_theta);
                *out++=R*H;
                auto stress=solid.compute_stress(w,g,r,R,H,R*H,sk);
                *out++=std::get<0>(stress);
                *out++=std::get<1>(stress);
            }
        }
        return 0;
    }catch(...){return 1;}
}
