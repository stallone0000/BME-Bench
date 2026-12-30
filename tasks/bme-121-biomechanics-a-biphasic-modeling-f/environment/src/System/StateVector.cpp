#include "System/StateVector.hpp"

StateVector::StateVector(const DofLayout& layout) : layout_(layout) {}

Eigen::VectorXd StateVector::from_artery(const Artery& artery) const {
  Eigen::VectorXd x(layout_.num_dofs);
  const ArteryVariables& variables = artery.variables();
  for (int i = 0; i < layout_.num_nodes; ++i) {
    x(i) = variables.u_s[i];
  }
  x(layout_.flow_rate) = variables.q;
  x(layout_.a) = variables.a;
  x(layout_.b) = variables.b;
  return x;
}

void StateVector::apply_increment(Artery& artery,
                                  const Eigen::VectorXd& dx,
                                  double relaxation) const {
  ArteryVariables updated = artery.variables();
  for (int i = 0; i < layout_.num_nodes; ++i) {
    updated.u_s[i] += relaxation * dx(i);
  }
  updated.q += relaxation * dx(layout_.flow_rate);
  updated.a += relaxation * dx(layout_.a);
  updated.b += relaxation * dx(layout_.b);
  artery.set_variables(updated);
}
