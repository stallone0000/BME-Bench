#include <cmath>
#include <string>
#include <tuple>
#include "NewtonSolver/NewtonSolver.hpp"
#include "Fluid/PermeabilityModels.hpp"

// One material, one uniform current mesh. The last column is the
// fraction of total resistance outside the current mid-wall node.
extern "C" int sweep(int n, double a0, double b0, const double* m,
                     int count, const double* load, double* out) {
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
        Solver solver(n+4, cache, rule, solid, fluid);
        auto layout = DofLayout::from_num_dofs(n+4);
        GlobalResidualAssembler check(layout,cache,rule,solid,fluid);
        for (int j=0; j<count; ++j) {
            vessel.set_DeltaP(load[j]);
            if (!solver.NewtonMethod(vessel,60,1.e-10)) return j+1;
            Eigen::VectorXd r = check.assemble(vessel);
            if (!r.allFinite() || r.cwiseAbs().maxCoeff()>1.e-7) return j+1;
            Eigen::Map<Eigen::VectorXd> x(out, n+4);
            x = StateVector(layout).from_artery(vessel);
            double outer = 0;
            const auto u = vessel.u_s();
            for (int i=n/2; i<n; ++i) {
                using namespace global_residual_detail;
                auto element = make_element_data(vessel,cache,u,i);
                auto f = make_fluid_state(vessel,element,vessel.q(),vessel.a(),vessel.b());
                outer += fluid.inverse_kr(f,rule);
            }
            out[n+4] = -vessel.q()*outer/load[j];
            out += n+5;
        }
        return 0;
    } catch (...) {return -1;}
}
