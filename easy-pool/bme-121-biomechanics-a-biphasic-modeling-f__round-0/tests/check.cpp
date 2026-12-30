#include <cmath>
#include <string>
#include <tuple>
#include "NewtonSolver/NewtonSolver.hpp"
#include "Fluid/PermeabilityModels.hpp"

// One material, one uniform current mesh. The last column is the
// fraction of total resistance outside the current mid-wall node.
extern "C" int check(int n,double a0,double b0,const double* m,double p,const double* x,double* out) {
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
