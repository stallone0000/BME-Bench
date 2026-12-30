#ifndef SOLVER_STATE_VECTOR_HPP
#define SOLVER_STATE_VECTOR_HPP

#include "System/DofLayout.hpp"
#include "System/Artery.hpp"

#include <Eigen/Core>

class StateVector {
public:
  explicit StateVector(const DofLayout& layout);

  Eigen::VectorXd from_artery(const Artery& artery) const;

  void apply_increment(Artery& artery,
                       const Eigen::VectorXd& dx,
                       double relaxation) const;

private:
  DofLayout layout_;
};

#endif
