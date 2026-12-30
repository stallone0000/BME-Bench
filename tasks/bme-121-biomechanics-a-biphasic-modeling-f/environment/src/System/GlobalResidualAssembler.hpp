#ifndef SOLVER_GLOBAL_RESIDUAL_ASSEMBLER_HPP
#define SOLVER_GLOBAL_RESIDUAL_ASSEMBLER_HPP

#include "Fluid/FluidModel.hpp"
#include "System/ArteryProfileCache.hpp"
#include "System/DofLayout.hpp"
#include "SolidSkeleton/SolidSkeletonModel.hpp"
#include "System/StateVector.hpp"
#include "System/Artery.hpp"
#include "base/Gauss.hpp"

#include <Eigen/Core>
#include <type_traits>
#include <vector>

namespace global_residual_detail {

template <typename Scalar>
struct ElementData {
  std::array<Scalar, 2> u_local{};
  std::array<Scalar, 2> x_local{};
  std::array<Scalar, 2> u_pre{};
  std::array<Scalar, 2> pre_lambda_r{};
  std::array<Scalar, 2> pre_lambda_theta{};
  std::array<Scalar, 2> phi_f0{};
};

template <typename Scalar>
std::vector<Scalar> extract_displacements(const DofLayout& layout,
                                          const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& x) {
  std::vector<Scalar> u_s(layout.num_nodes);
  for (int i = 0; i < layout.num_nodes; ++i) {
    u_s[i] = x(i);
  }
  return u_s;
}

inline std::vector<double> extract_displacements(const DofLayout& layout,
                                                 const Artery& artery) {
  std::vector<double> u_s(layout.num_nodes);
  for (int i = 0; i < layout.num_nodes; ++i) {
    u_s[i] = artery.u_s(i);
  }
  return u_s;
}

template <typename Scalar>
ElementData<Scalar> make_element_data(const Artery& artery,
                                      const ArteryProfileCache& profile_cache,
                                      const std::vector<Scalar>& u_s,
                                      int e) {
  const auto& pre_lambda_r_vals = profile_cache.pre_lambda_r_gp(e);
  const auto& pre_lambda_theta_vals = profile_cache.pre_lambda_theta_gp(e);
  const auto& phi_f0_vals = profile_cache.phi_f0_gp(e);
  return ElementData<Scalar>{
      {u_s[e], u_s[e + 1]},
      {Scalar(artery.x(e)), Scalar(artery.x(e + 1))},
      {Scalar(artery.pre_u_s_at_node(e)), Scalar(artery.pre_u_s_at_node(e + 1))},
      {Scalar(pre_lambda_r_vals[0]), Scalar(pre_lambda_r_vals[1])},
      {Scalar(pre_lambda_theta_vals[0]), Scalar(pre_lambda_theta_vals[1])},
      {Scalar(phi_f0_vals[0]), Scalar(phi_f0_vals[1])}};
}

template <typename Scalar>
KinematicStateT<Scalar> make_solid_state(const Artery& artery,
                                         const ElementData<Scalar>& element,
                                         Scalar a,
                                         Scalar b) {
  return KinematicStateT<Scalar>{element.u_local,
                                 element.x_local,
                                 element.u_pre,
                                 element.pre_lambda_r,
                                 element.pre_lambda_theta,
                                 a,
                                 b,
                                 Scalar(artery.a0()),
                                 Scalar(artery.b0())};
}

template <typename Scalar>
FluidKinematicStateT<Scalar> make_fluid_state(const Artery& artery,
                                              const ElementData<Scalar>& element,
                                              Scalar q,
                                              Scalar a,
                                              Scalar b) {
  return FluidKinematicStateT<Scalar>{element.u_local,
                                      element.x_local,
                                      element.u_pre,
                                      element.pre_lambda_r,
                                      element.pre_lambda_theta,
                                      element.phi_f0,
                                      q,
                                      a,
                                      b,
                                      Scalar(artery.a0()),
                                      Scalar(artery.b0())};
}

class FlowRateEvaluator {
public:
  FlowRateEvaluator(const DofLayout& layout,
                    const ArteryProfileCache& profile_cache,
                    const GaussIntegration& gauss_integration,
                    FluidModel& fluid_model)
      : layout_(layout),
        profile_cache_(profile_cache),
        gauss_integration_(gauss_integration),
        fluid_model_(fluid_model) {}

  template <typename Scalar>
  Scalar inverse_kr_sum(const Artery& artery,
                        const std::vector<Scalar>& u_s,
                        Scalar q,
                        Scalar a,
                        Scalar b) const {
    Scalar sum = Scalar(0);
    for (int e = 0; e < artery.numOfElements(); ++e) {
      const ElementData<Scalar> element = make_element_data(artery, profile_cache_, u_s, e);
      const FluidKinematicStateT<Scalar> fluid_state = make_fluid_state(artery, element, q, a, b);
      sum += fluid_model_.inverse_kr(fluid_state, gauss_integration_);
    }
    return sum;
  }

  double inverse_kr_sum(const Artery& artery) const {
    const std::vector<double> u_s = extract_displacements(layout_, artery);
    return inverse_kr_sum(artery, u_s, artery.q(), artery.a(), artery.b());
  }

  double compute_flow_rate(const Artery& artery) const {
    return -artery.DeltaP() / inverse_kr_sum(artery);
  }

  double flow_rate_residual(const Artery& artery) const {
    return artery.DeltaP() + artery.q() * inverse_kr_sum(artery);
  }

private:
  const DofLayout& layout_;
  const ArteryProfileCache& profile_cache_;
  const GaussIntegration& gauss_integration_;
  FluidModel& fluid_model_;
};

class ConstraintResidualAssembler {
public:
  struct ResidualComponents {
    double flow_rate = 0.0;
    double a = 0.0;
    double b = 0.0;
  };

  explicit ConstraintResidualAssembler(const FlowRateEvaluator& flow_rate_evaluator)
      : flow_rate_evaluator_(flow_rate_evaluator) {}

  ResidualComponents assemble(const Artery& artery) const {
    return ResidualComponents{
        flow_rate_evaluator_.flow_rate_residual(artery),
        artery.u_s(0) - artery.a() + artery.a0(),
        artery.u_s(artery.numOfNodes() - 1) - artery.b() + artery.b0()};
  }

private:
  const FlowRateEvaluator& flow_rate_evaluator_;
};

}  // namespace global_residual_detail

class GlobalResidualAssembler {
public:
  using ResidualComponents = global_residual_detail::ConstraintResidualAssembler::ResidualComponents;

  GlobalResidualAssembler(const DofLayout& layout,
                         const ArteryProfileCache& profile_cache,
                         const GaussIntegration& gauss_integration,
                         SolidSkeletonModel& solid_model,
                         FluidModel& fluid_model)
      : layout_(layout),
        state_vector_(layout),
        profile_cache_(profile_cache),
        gauss_integration_(gauss_integration),
        solid_model_(solid_model),
        fluid_model_(fluid_model),
        flow_rate_evaluator_(layout_, profile_cache_, gauss_integration_, fluid_model_),
        constraint_assembler_(flow_rate_evaluator_) {}

  Eigen::VectorXd assemble(const Artery& artery) const {
    return assemble(artery, state_vector_.from_artery(artery));
  }

  ResidualComponents constraint_residuals(const Artery& artery) const {
    return constraint_assembler_.assemble(artery);
  }

  double compute_flow_rate(const Artery& artery) const {
    return flow_rate_evaluator_.compute_flow_rate(artery);
  }

  template <typename Scalar>
  Eigen::Matrix<Scalar, Eigen::Dynamic, 1> assemble(
      const Artery& artery,
      const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& x) const {
    Eigen::Matrix<Scalar, Eigen::Dynamic, 1> residual =
        Eigen::Matrix<Scalar, Eigen::Dynamic, 1>::Zero(layout_.num_dofs);

    const std::vector<Scalar> u_s = global_residual_detail::extract_displacements(layout_, x);
    const Scalar q = x(layout_.flow_rate);
    const Scalar a = x(layout_.a);
    const Scalar b = x(layout_.b);

    const Scalar inverse_kr_sum = flow_rate_evaluator_.inverse_kr_sum(artery, u_s, q, a, b);

    for (int e = 0; e < artery.numOfElements(); ++e) {
      const auto element = global_residual_detail::make_element_data(artery, profile_cache_, u_s, e);
      const KinematicStateT<Scalar> kinematic_state =
          global_residual_detail::make_solid_state(artery, element, a, b);

      Eigen::Matrix<Scalar, 2, 1> residual_solid;
      residual_solid = solid_model_.residual(kinematic_state, gauss_integration_);

      const FluidKinematicStateT<Scalar> fluid_state =
          global_residual_detail::make_fluid_state(artery, element, q, a, b);

      Eigen::Matrix<Scalar, 2, 1> residual_fluid;
      residual_fluid = fluid_model_.residual(fluid_state, gauss_integration_);

      for (int p = 0; p < 2; ++p) {
        residual(e + p) -= residual_solid(p) + residual_fluid(p);
      }
    }

    residual(layout_.flow_rate) -= Scalar(artery.DeltaP()) + q * inverse_kr_sum;
    residual(layout_.a) -= (u_s.front() - a + Scalar(artery.a0()));
    residual(layout_.b) -= (u_s.back() - b + Scalar(artery.b0()));
    return residual;
  }

private:
  DofLayout layout_;
  StateVector state_vector_;
  const ArteryProfileCache& profile_cache_;
  const GaussIntegration& gauss_integration_;
  SolidSkeletonModel& solid_model_;
  FluidModel& fluid_model_;
  global_residual_detail::FlowRateEvaluator flow_rate_evaluator_;
  global_residual_detail::ConstraintResidualAssembler constraint_assembler_;
};

#endif
