#include "NewtonSolver/NewtonSolver.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

namespace {
using namespace global_residual_detail;

struct ElementResponse {
  Eigen::Vector2d force;
  Eigen::Vector2d drag;
  double resistance;
};

// Evaluate the local contributions used by the global assembly. Drag is
// evaluated at unit flux so the pressure constraint can eliminate the flux.
ElementResponse element_response(const Artery& artery, const ElementData<double>& element,
                                 double a, double b, const GaussIntegration& rule,
                                 const SolidSkeletonModel& solid, const FluidModel& fluid) {
  const auto state = make_fluid_state(artery, element, 1.0, a, b);
  return {solid.residual(make_solid_state(artery, element, a, b), rule),
          fluid.residual(state, rule), fluid.inverse_kr(state, rule)};
}

bool admissible(const Artery& artery, const Eigen::Ref<const Eigen::VectorXd>& u,
                const ArteryProfileCache& profiles, const GaussIntegration& rule) {
  const int n = artery.numOfElements();
  const double a = artery.a0() + u(0);
  const double b = artery.b0() + u(n);
  if (!u.allFinite() || !(a > 0.0 && b > a)) return false;
  const double h = (b - a) / n;
  for (int i = 0; i < n; ++i) {
    const double reference_ratio = 1.0 - (u(i + 1) - u(i)) / h;
    if (!(reference_ratio > 0.0)) return false;
    const auto& phi_profile = profiles.phi_f0_gp(i);
    for (int gp = 0; gp < rule.num_points(); ++gp) {
      const Eigen::Vector2d shape = ShapeFunction::P2_N(rule.points()[gp]);
      const double r = a + (i + shape(1)) * h;
      const double ref = r - shape.dot(u.segment<2>(i));
      const double phi0 = shape(0) * phi_profile[0] + shape(1) * phi_profile[1];
      const double solid_fraction = (1.0 - phi0) * reference_ratio * ref / r;
      if (!(solid_fraction > 0.0 && solid_fraction < 1.0)) return false;
    }
  }
  return true;
}
}  // namespace

Solver::Solver(const int &numOfDOF,
               const ArteryProfileCache& profile_cache,
               const GaussIntegration& gauss_integration,
               SolidSkeletonModel& solid_model,
               FluidModel& fluid_model)
    : residual_assembler_(DofLayout::from_num_dofs(numOfDOF), profile_cache, gauss_integration, solid_model, fluid_model),
      state_vector_(DofLayout::from_num_dofs(numOfDOF)),
      profiles_(&profile_cache), rule_(&gauss_integration),
      solid_(&solid_model), fluid_(&fluid_model) {}

bool Solver::NewtonMethod(Artery& artery, const int& iterMax, const double& tol,
                          const double relaxation) {
  const int n = artery.numOfElements();
  const auto layout = DofLayout::from_num_dofs(n + 4);
  const double target = artery.DeltaP();
  if (!std::isfinite(target) || !std::isfinite(tol) || tol <= 0.0 ||
      !std::isfinite(relaxation) || relaxation <= 0.0 || iterMax < 0) return false;

  Eigen::VectorXd state = state_vector_.from_artery(artery);
  const Eigen::VectorXd initial = state;
  Artery trial = artery;
  const global_residual_detail::FlowRateEvaluator flow(layout, *profiles_, *rule_, *fluid_);

  auto evaluate = [&](Eigen::VectorXd& x) -> Eigen::VectorXd {
    x(layout.a) = artery.a0() + x(0);
    x(layout.b) = artery.b0() + x(n);
    const auto u = global_residual_detail::extract_displacements(layout, x);
    const double resistance = flow.inverse_kr_sum(trial, u, 0.0, x(layout.a), x(layout.b));
    x(layout.flow_rate) = -trial.DeltaP() / resistance;
    return residual_assembler_.assemble(trial, x);
  };

  auto solve = [&](double pressure, int budget, int& steps) {
    trial.set_DeltaP(pressure);
    if (!admissible(trial, state.head(n + 1), *profiles_, *rule_)) return false;
    Eigen::VectorXd residual = evaluate(state);
    for (int iteration = 0; ; ++iteration) {
      if (!residual.allFinite()) return false;
      if (residual.cwiseAbs().maxCoeff() <= tol) return true;
      if (iteration == budget) return false;
      ++steps;

      const double a = state(layout.a);
      const double b = state(layout.b);
      const double q = state(layout.flow_rate);
      const auto u = global_residual_detail::extract_displacements(layout, state);
      Eigen::MatrixXd jac = Eigen::MatrixXd::Zero(n + 1, n + 1);
      Eigen::VectorXd drag = Eigen::VectorXd::Zero(n + 1);
      Eigen::RowVectorXd resistance_gradient = Eigen::RowVectorXd::Zero(n + 1);
      double resistance = 0.0;
      for (int i = 0; i < n; ++i) {
        auto element = global_residual_detail::make_element_data(trial, *profiles_, u, i);
        const auto base = element_response(trial, element, a, b, *rule_, *solid_, *fluid_);
        drag.segment<2>(i) += base.drag;
        resistance += base.resistance;

        // Two local displacement derivatives and the two current radii,
        // whose derivatives enter the first and last displacement columns.
        constexpr double h = 5e-9;
        const int columns[] = {i, i + 1, 0, n};
        for (int k = 0; k < 4; ++k) {
          auto shifted = element;
          if (k < 2) shifted.u_local[k] += h;
          const auto perturbed = element_response(trial, shifted, a + (k == 2 ? h : 0.0),
                                                   b + (k == 3 ? h : 0.0), *rule_, *solid_, *fluid_);
          jac.block<2, 1>(i, columns[k]) -=
              ((perturbed.force - base.force) + q * (perturbed.drag - base.drag)) / h;
          resistance_gradient(columns[k]) += (perturbed.resistance - base.resistance) / h;
        }
      }
      jac.noalias() += (q / resistance) * drag * resistance_gradient;
      if (!jac.allFinite()) return false;
      const auto factorization = jac.partialPivLu();
      const Eigen::VectorXd update = factorization.solve(-residual.head(n + 1));
      if (!update.allFinite()) return false;

      // Measure the residual in displacement units using the same tangent
      // throughout the line search. Nodal forces span very different stiffnesses.
      const double norm = update.squaredNorm();
      bool accepted = false;
      for (double scale = std::min(1.0, relaxation); scale >= 1.0 / 4096; scale *= 0.5) {
        Eigen::VectorXd candidate = state;
        candidate.head(n + 1) += scale * update;
        if (!admissible(trial, candidate.head(n + 1), *profiles_, *rule_)) continue;
        Eigen::VectorXd next = evaluate(candidate);
        if (next.allFinite() &&
            (next.cwiseAbs().maxCoeff() <= tol ||
             factorization.solve(next.head(n + 1)).squaredNorm() < norm)) {
          state.swap(candidate);
          residual.swap(next);
          accepted = true;
          break;
        }
      }
      if (!accepted) return false;
    }
  };

  // Recover the preceding load from the committed state. Limit the pressure
  // jump for large reversals and bisect it if a corrector cannot converge.
  if (!admissible(artery, state.head(n + 1), *profiles_, *rule_)) return false;
  double reached = -state(layout.flow_rate) * flow.inverse_kr_sum(artery);
  if (!std::isfinite(reached)) return false;
  int steps = 0;
  double increment = 3.5;
  while (true) {
    const double remaining = target - reached;
    const double next = std::abs(remaining) <= increment
        ? target : reached + std::copysign(increment, remaining);
    const Eigen::VectorXd checkpoint = state;
    const int budget = std::min(next == target && std::abs(remaining) < 1.0 ? 16 : 10,
                                iterMax - steps);
    if (solve(next, budget, steps)) {
      if (next == target) break;
      reached = next;
      increment = std::min(3.5, 1.5 * increment);
    } else {
      state = checkpoint;
      increment = 0.5 * std::min(increment, std::abs(remaining));
      if (steps >= iterMax || increment < 1e-4) return false;
    }
  }
  state_vector_.apply_increment(artery, state - initial, 1.0);
  return true;
}
