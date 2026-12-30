#include <cmath>
#include <vector>
#include <algorithm>
#include <limits>
#include "System/Artery.hpp"
#include "System/ArteryProfileCache.hpp"
#include "System/DofLayout.hpp"
#include "System/GlobalResidualAssembler.hpp"
#include "Fluid/PermeabilityModels.hpp"
#include "SolidSkeleton/SolidSkeletonModel.hpp"
#include "base/Gauss.hpp"
#include "base/shapeFunction.hpp"

// Independent C++ state auditor compiled strictly against pristine supplied headers.
// Computes exact assembled residual, pore pressure profile, cell-mean radial/hoop stresses,
// Gauss-point stresses, J_min, phi_min/max, elemental pressure drops, and solid area conservation.
extern "C" int audit_state(
    int n, double a0, double b0, const double* m8, double P,
    const double* state,        // length n+5: u[0..n], q, a, b, mid_p_frac
    double* out_metrics,        // length 10: res_max, ep_err, mid_p_err, solid_rel_err, J_min, phi_min, phi_max, dp_min, R_mono_ok, all_finite_ok
    double* out_p_pore,         // length n+1
    double* out_sig_r_gp,       // length 2*n
    double* out_sig_t_gp        // length 2*n
) {
    try {
        for (int i = 0; i < n + 5; ++i) {
            if (!std::isfinite(state[i])) {
                out_metrics[9] = 0.0;
                return 1;
            }
        }
        const double q = state[n + 1];
        const double a = state[n + 2];
        const double b = state[n + 3];
        const double mid_p_rep = state[n + 4];
        if (!(a > 0.0 && b > a && q < 0.0)) {
            out_metrics[9] = 0.0;
            return 2;
        }

        std::vector<double> radial(n + 1, 1.0), hoop(n + 1), fraction(n + 1, m8[5]);
        for (int i = 0; i <= n; ++i) {
            hoop[i] = 1.0 + m8[4] * (double(i) / n - 0.5);
            if (m8[7] == 1.0) radial[i] = 1.0 / hoop[i];
        }
        Artery vessel(n + 1, a0, b0, P, fraction, radial, hoop);
        ArteryVariables vars;
        vars.u_s.assign(state, state + (n + 1));
        vars.q = q;
        vars.a = a;
        vars.b = b;
        vessel.set_variables(vars);

        // Strictly increasing R[i] = r[i] - u[i]
        double R_mono = 1.0;
        double prev_R = -std::numeric_limits<double>::infinity();
        const double h = (b - a) / n;
        for (int i = 0; i <= n; ++i) {
            double r_i = a + i * h;
            double R_i = r_i - vars.u_s[i];
            if (!(std::isfinite(R_i) && R_i > prev_R)) {
                R_mono = 0.0;
            }
            prev_R = R_i;
        }

        GaussIntegration rule(2);
        ArteryProfileCache cache(vessel, rule);
        FungIsochoricModel dev(m8[0], 0.9925, 0.4180, 0.0089, 0.0749, 0.0295, 0.0193);
        HybridRevisedVolumetricModel vol(m8[1], m8[2], m8[3]);
        DecomposedConstitutiveModel solid(dev, vol);
        StrainDependentPermeabilityModel fluid(0.001 * m8[6], m8[5]);
        auto layout = DofLayout::from_num_dofs(n + 4);
        GlobalResidualAssembler assembler(layout, cache, rule, solid, fluid);

        Eigen::VectorXd res = assembler.assemble(vessel);
        if (!res.allFinite()) {
            out_metrics[9] = 0.0;
            return 3;
        }
        const double res_max = res.cwiseAbs().maxCoeff();
        const double ep_err = std::max(std::abs(a - a0 - vars.u_s[0]), std::abs(b - b0 - vars.u_s[n]));

        const auto& pts = rule.points();
        const auto& wts = rule.weights();
        const double detJ = h * 0.5;
        const double pi = std::acos(-1.0);
        const double A_ref = pi * (b0 * b0 - a0 * a0);
        const double solid_ref = A_ref * (1.0 - m8[5]);

        double solid_curr = 0.0;
        double J_min = std::numeric_limits<double>::infinity();
        double phi_min = std::numeric_limits<double>::infinity();
        double phi_max = -std::numeric_limits<double>::infinity();
        double dp_min = std::numeric_limits<double>::infinity();

        std::vector<double> dp_elem(n, 0.0);
        for (int e = 0; e < n; ++e) {
            using namespace global_residual_detail;
            auto elem = make_element_data(vessel, cache, vars.u_s, e);
            auto fs = make_fluid_state(vessel, elem, q, a, b);
            auto ks = make_solid_state(vessel, elem, a, b);

            double inv_kr = fluid.inverse_kr(fs, rule);
            double dp = -q * inv_kr;
            dp_elem[e] = dp;
            if (dp < dp_min) dp_min = dp;

            const double dx = elem.x_local[1] - elem.x_local[0];
            Eigen::Vector2d dNdr = ShapeFunction::P2_dNdx(dx) / (b - a);
            for (int gp = 0; gp < 2; ++gp) {
                Eigen::Vector2d N = ShapeFunction::P2_N(pts[gp]);
                double xi_pos = elem.x_local[0] * N(0) + elem.x_local[1] * N(1);
                double r = a + xi_pos * (b - a);
                double u_gp = elem.u_local[0] * N(0) + elem.u_local[1] * N(1);
                double dudr = elem.u_local[0] * dNdr(0) + elem.u_local[1] * dNdr(1);
                double lr = 1.0 / (1.0 - dudr);
                double lt = 1.0 / (1.0 - u_gp / r);
                double J_eff = lr * lt;
                double phi0_gp = elem.phi_f0[0] * N(0) + elem.phi_f0[1] * N(1);
                double phi = 1.0 - (1.0 - phi0_gp) / J_eff;
                double pr = elem.pre_lambda_r[0] * N(0) + elem.pre_lambda_r[1] * N(1);
                double pt = elem.pre_lambda_theta[0] * N(0) + elem.pre_lambda_theta[1] * N(1);
                double lam_r = pr * lr;
                double lam_t = pt * lt;
                double J = lam_r * lam_t;

                if (J < J_min) J_min = J;
                if (phi < phi_min) phi_min = phi;
                if (phi > phi_max) phi_max = phi;

                solid_curr += 2.0 * pi * r * (1.0 - phi) * detJ * wts[gp];

                auto [sr, st] = solid.compute_stress<double>(u_gp, dudr, r, lam_r, lam_t, J, ks);
                if (!std::isfinite(sr) || !std::isfinite(st)) {
                    out_metrics[9] = 0.0;
                    return 4;
                }
                out_sig_r_gp[2 * e + gp] = sr;
                out_sig_t_gp[2 * e + gp] = st;
            }
        }

        out_p_pore[n] = 0.0;
        for (int i = n - 1; i >= 0; --i) {
            out_p_pore[i] = out_p_pore[i + 1] + dp_elem[i];
        }
        const double mid_p_err = std::abs(mid_p_rep - out_p_pore[n / 2] / P);
        const double solid_rel_err = std::abs(solid_curr - solid_ref) / solid_ref;

        out_metrics[0] = res_max;
        out_metrics[1] = ep_err;
        out_metrics[2] = mid_p_err;
        out_metrics[3] = solid_rel_err;
        out_metrics[4] = J_min;
        out_metrics[5] = phi_min;
        out_metrics[6] = phi_max;
        out_metrics[7] = dp_min;
        out_metrics[8] = R_mono;
        out_metrics[9] = (std::isfinite(res_max) && std::isfinite(solid_rel_err) && std::isfinite(J_min) &&
                          std::isfinite(phi_min) && std::isfinite(phi_max) && std::isfinite(dp_min)) ? 1.0 : 0.0;
        return 0;
    } catch (...) {
        out_metrics[9] = 0.0;
        return -1;
    }
}
