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
