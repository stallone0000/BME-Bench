#ifndef SOLIDSKELETON_HPP
#define SOLIDSKELETON_HPP

#include "base/shapeFunction.hpp"
#include "base/Gauss.hpp"
#include <Eigen/Core>
#include <array>

template <typename Scalar>
struct KinematicStateT {
  std::array<Scalar,2> u;
  std::array<Scalar,2> x;
  std::array<Scalar,2> u_pre;
  std::array<Scalar,2> pre_lambda_r;
  std::array<Scalar,2> pre_lambda_theta;
  Scalar a;
  Scalar b;
  // reference (no-load) inner/outer radii
  Scalar a0;
  Scalar b0;
};

using KinematicState = KinematicStateT<double>;

class SolidSkeletonModel {
public:
  virtual ~SolidSkeletonModel() = default;
  virtual std::tuple<double,double> sigma_center_point(const KinematicState&) const = 0;
  virtual Eigen::Vector2d residual(const KinematicState&, const GaussIntegration&) const = 0;
  virtual std::string model_name() const = 0;  // Return the model name

  };

#include "models/constitutive/DecomposedModel.hpp"

#endif
