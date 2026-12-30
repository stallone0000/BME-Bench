#ifndef SYSTEM_ARTERY_HPP
#define SYSTEM_ARTERY_HPP

#include <vector>

#include "System/ArteryState.hpp"

class Artery {
public:
  Artery(const int& numOfNodes, const double& a, const double& b, const double& DeltaP,
         const std::vector<double>& phi_f0, const std::vector<double>& pre_lambda_r,
         const std::vector<double>& pre_lambda_theta)
      : numOfNodes_(numOfNodes),
        a0_(a),
        b0_(b),
        DeltaP_(DeltaP),
        phi_f0_at_nodes_(phi_f0),
        pre_lambda_r_at_nodes_(pre_lambda_r),
        pre_lambda_theta_at_nodes_(pre_lambda_theta) {
    numOfElements_ = numOfNodes_ - 1;
    x_.resize(numOfNodes_);

    for (int i = 0; i < numOfNodes_; i++) {
      x_[i] = static_cast<double>(i) / static_cast<double>(numOfNodes_ - 1);
    }

    variables_.a = a0_;
    variables_.b = b0_;
    variables_.q = 0e0;
    variables_.u_s.resize(numOfNodes_);
    for (int i = 0; i < numOfNodes_; i++) {
      variables_.u_s[i] = 0e0;
    }
    // initialize pre-displacement to zero
    pre_u_s_at_nodes_.resize(numOfNodes_);
    for (int i = 0; i < numOfNodes_; i++) {
      pre_u_s_at_nodes_[i] = 0e0;
    }

  };

  void set_variables(const ArteryVariables& variables) {
    variables_.u_s = variables.u_s;
    variables_.q = variables.q;
    variables_.a = variables.a;
    variables_.b = variables.b;
  }

  int numOfNodes() const { return numOfNodes_; }
  int numOfElements() const { return numOfElements_; }
  double x(const int& i) const { return x_[i]; }
  double phi_f0_at_node(const int& i) const { return phi_f0_at_nodes_[i]; }
  double pre_lambda_r_at_node(const int& i) const { return pre_lambda_r_at_nodes_[i]; }
  double pre_lambda_theta_at_node(const int& i) const { return pre_lambda_theta_at_nodes_[i]; }
  double pre_u_s_at_node(const int& i) const { return pre_u_s_at_nodes_[i]; }
  void set_pre_u_s_at_nodes(const std::vector<double>& pre_u) { pre_u_s_at_nodes_ = pre_u; }

  std::vector<double> x() const { return x_; }

  ArteryVariables& variables() { return variables_; }
  const ArteryVariables& variables() const { return variables_; }
  double u_s(const int& i) const { return variables_.u_s[i]; }
  std::vector<double> u_s() const { return variables_.u_s; }
  double a() const { return variables_.a; }
  double b() const { return variables_.b; }
  double q() const { return variables_.q; }
  double a0() const { return a0_; }
  double b0() const { return b0_; }
  double DeltaP() const { return DeltaP_; }

  void set_q(const double& q) { variables_.q = q; }
  void set_DeltaP(const double& DeltaP) { DeltaP_ = DeltaP; }

private:
  int numOfNodes_;
  int numOfElements_;
  double a0_, b0_;
  double DeltaP_;
  std::vector<double> x_;
  std::vector<double> phi_f0_at_nodes_;
  std::vector<double> pre_lambda_r_at_nodes_;
  std::vector<double> pre_lambda_theta_at_nodes_;
  std::vector<double> pre_u_s_at_nodes_;
  ArteryVariables variables_;
};

#endif
