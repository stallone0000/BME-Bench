#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
namespace forest {

class Pop_model {
 public:
  virtual ~Pop_model() = default;

  virtual auto pop_at_time(double t) const -> double = 0;

  virtual auto pop_integral(double a, double b) const -> double = 0;

  virtual auto intensity_integral(double a, double b) const -> double = 0;

};
class Skygrid_pop_model : public Pop_model {
 public:
  enum class Type {

    k_staircase = 1,

    k_log_linear = 2
  };

  Skygrid_pop_model(
      std::vector<double> x,
      std::vector<double> gamma,
      Type type);

  auto x() const -> const std::vector<double>& { return x_; }
  auto x_lo() const -> double { return x_.front(); }
  auto x_hi() const -> double { return x_.back(); }
  auto gamma() const -> const std::vector<double>& { return gamma_; }
  auto type() const -> Type { return type_; }

  auto M() const -> int { return std::ssize(x_) - 1; }
  auto T() const -> double { return x_hi(); }
  auto K() const -> double { return x_hi() - x_lo(); }
  auto x(int k) const -> double { return x_.at(k); }
  auto gamma(int k) const -> double { return gamma_.at(k); }
  auto gamma_below_x_lo() const -> double { return gamma_.front(); }
  auto gamma_above_x_hi() const -> double { return gamma_.back(); }

  auto gamma_bar() const -> double {
    auto result = 0.0;
    for (auto k = 0; k <= M(); ++k) {
      result += gamma(k);
    }
    return result / (M() + 1);
  }

  auto N_bar() const -> double { return std::exp(gamma_bar()); }

  auto pop_at_time(double t) const -> double override;
  auto pop_integral(double a, double b) const -> double override;
  auto intensity_integral(double a, double b) const -> double override;

  auto log_N(double t) const -> double;
  auto interval_containing_t(double t) const -> int;
 private:
  std::vector<double> x_, gamma_, minus_gamma_;
  Type type_;
  auto log_int_N_core(double a, double b, const std::vector<double>& gamma_eff) const -> double;
};
}
