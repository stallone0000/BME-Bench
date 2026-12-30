#ifndef SYSTEM_ARTERY_PROFILE_CACHE_HPP
#define SYSTEM_ARTERY_PROFILE_CACHE_HPP

#include <array>
#include <vector>

#include <Eigen/Core>

#include "System/Artery.hpp"
#include "base/Gauss.hpp"
#include "base/shapeFunction.hpp"

class ArteryProfileCache {
public:
  struct ElementProfiles {
    std::array<double, 2> phi_f0_gp{};
    std::array<double, 2> pre_lambda_r_gp{};
    std::array<double, 2> pre_lambda_theta_gp{};
    double phi_f0_center = 0.0;
    double pre_lambda_r_center = 1.0;
    double pre_lambda_theta_center = 1.0;
  };

  ArteryProfileCache(const Artery& artery, const GaussIntegration& gauss_integration) {
    const auto& points = gauss_integration.points();
    profiles_.resize(artery.numOfElements());

    const Eigen::Vector2d center_shape = ShapeFunction::P2_N(0.0);
    for (int e = 0; e < artery.numOfElements(); ++e) {
      const std::array<double, 2> phi_f0 = {artery.phi_f0_at_node(e), artery.phi_f0_at_node(e + 1)};
      const std::array<double, 2> pre_lambda_r = {artery.pre_lambda_r_at_node(e), artery.pre_lambda_r_at_node(e + 1)};
      const std::array<double, 2> pre_lambda_theta = {
          artery.pre_lambda_theta_at_node(e), artery.pre_lambda_theta_at_node(e + 1)};

      ElementProfiles& profiles = profiles_[e];
      for (int i = 0; i < gauss_integration.num_points(); ++i) {
        const Eigen::Vector2d N = ShapeFunction::P2_N(points[i]);
        profiles.phi_f0_gp[i] = phi_f0[0] * N(0) + phi_f0[1] * N(1);
        profiles.pre_lambda_r_gp[i] = pre_lambda_r[0] * N(0) + pre_lambda_r[1] * N(1);
        profiles.pre_lambda_theta_gp[i] = pre_lambda_theta[0] * N(0) + pre_lambda_theta[1] * N(1);
      }

      profiles.phi_f0_center = phi_f0[0] * center_shape(0) + phi_f0[1] * center_shape(1);
      profiles.pre_lambda_r_center =
          pre_lambda_r[0] * center_shape(0) + pre_lambda_r[1] * center_shape(1);
      profiles.pre_lambda_theta_center =
          pre_lambda_theta[0] * center_shape(0) + pre_lambda_theta[1] * center_shape(1);
    }
  }

  const ElementProfiles& element(int e) const { return profiles_[e]; }
  const std::array<double, 2>& phi_f0_gp(int e) const { return profiles_[e].phi_f0_gp; }
  const std::array<double, 2>& pre_lambda_r_gp(int e) const { return profiles_[e].pre_lambda_r_gp; }
  const std::array<double, 2>& pre_lambda_theta_gp(int e) const { return profiles_[e].pre_lambda_theta_gp; }
  double phi_f0_center(int e) const { return profiles_[e].phi_f0_center; }
  double pre_lambda_r_center(int e) const { return profiles_[e].pre_lambda_r_center; }
  double pre_lambda_theta_center(int e) const { return profiles_[e].pre_lambda_theta_center; }

private:
  std::vector<ElementProfiles> profiles_;
};

#endif
