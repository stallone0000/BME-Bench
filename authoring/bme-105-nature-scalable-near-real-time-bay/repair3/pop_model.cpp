#include "pop_model.h"
#include <cassert>
#include <limits>
#include <stdexcept>
namespace forest {
Skygrid_pop_model::Skygrid_pop_model(
    std::vector<double> x,
    std::vector<double> gamma,
    Type type)
    : x_{std::move(x)}, gamma_{std::move(gamma)}, type_{type} {

  if (std::ssize(x_) < 2) {
    throw std::invalid_argument("Invalid argument");
  }
  if (std::ssize(x_) != std::ssize(gamma_)) {
    throw std::invalid_argument("Invalid argument");
  }

  auto M = std::ssize(x_) - 1;
  for (auto i = 0; i != M; ++i) {
    if (not (x_[i] < x_[i+1])) {
      throw std::invalid_argument("Invalid argument");
    }
  }

  minus_gamma_.assign(std::ssize(gamma_), 0.0);
  for (auto k = 0; k != std::ssize(gamma_); ++k) {
    minus_gamma_[k] = -gamma_[k];
  }
}

auto Skygrid_pop_model::log_N(double t) const -> double {
  auto k = interval_containing_t(t);
  auto M = this->M();

  switch (type_) {

    case Type::k_staircase:
      if      (k == 0) { return gamma(0); }
      else if (k <= M) { return gamma(k); }
      else             { return gamma(M); }

    case Type::k_log_linear:
      if      (k == 0) { return gamma(0); }
      else if (k <= M) { auto c = (t - x(k-1)) / (x(k) - x(k-1)); return (1-c)*gamma(k-1) + c*gamma(k); }
      else             { return gamma(M); }

    default:
      throw std::invalid_argument("unknown curve");
  }
}

auto Skygrid_pop_model::pop_at_time(double t) const -> double {
  return std::exp(log_N(t));
}

auto Skygrid_pop_model::log_int_N_core(double a, double b, const std::vector<double>& gamma_eff) const -> double {
  assert(a <= b);

  auto M = this->M();
  assert(std::ssize(gamma_eff) == M+1);

  auto ka = interval_containing_t(a);
  auto kb = interval_containing_t(b);

  auto kka = std::max(ka-1, 0);
  auto kkb = std::min(kb,   M);
  assert(kka <= kkb);
  auto bias = -std::numeric_limits<double>::infinity();
  for (auto k = kka; k <= kkb; ++k) {
    bias = std::max(bias, gamma_eff.at(k));
  }

  auto result = 0.0;

  for (auto k = ka; k <= kb; ++k) {

    auto lo = std::max(a, (k > 0 ) ? x(k-1) : -std::numeric_limits<double>::infinity());
    auto hi = std::min(b, (k <= M) ? x(k)   : +std::numeric_limits<double>::infinity());
    assert(lo <= hi);

    if (k == 0) {
      result += std::exp(-bias + gamma_eff[0]) * (hi-lo);

    } else if (k == M+1) {
      result += std::exp(-bias + gamma_eff[M]) * (hi-lo);

    } else {

      switch (type_) {

        case Type::k_staircase:
          result += std::exp(-bias + gamma_eff[k]) * (hi-lo);
          break;

        case Type::k_log_linear:

          if (gamma_eff[k] == gamma_eff[k-1]) {
            result += std::exp(-bias + gamma_eff[k]) * (hi-lo);
          } else {
            auto c_lo = (lo - x(k-1)) / (x(k) - x(k-1));
            auto c_hi = (hi - x(k-1)) / (x(k) - x(k-1));

            auto Gamma_lo = (1-c_lo) * gamma_eff[k-1] + c_lo * gamma_eff[k];
            auto Gamma_hi = (1-c_hi) * gamma_eff[k-1] + c_hi * gamma_eff[k];

            auto Delta = Gamma_hi - Gamma_lo;

            if (Delta == 0.0) {
              result += std::exp(-bias + Gamma_lo) * (hi - lo);
            } else {
              result += std::exp(-bias + Gamma_lo) * (hi - lo) * (std::expm1(Delta) / Delta);
            }
          }
          break;

        default:
          throw std::invalid_argument("unknown curve");
      }
    }
  }

  return std::log(result) + bias;
}

auto Skygrid_pop_model::pop_integral(double a, double b) const -> double {
  return std::exp(log_int_N_core(a, b, gamma_));
}

auto Skygrid_pop_model::intensity_integral(double a, double b) const -> double {
  return std::exp(log_int_N_core(a, b, minus_gamma_));
}

auto Skygrid_pop_model::interval_containing_t(double t) const -> int {
  auto it = std::ranges::lower_bound(x_, t);
  if (it == x_.begin()) {
    return 0;
  } else if (it == x_.end()) {
    return M()+1;
  } else {
    return static_cast<int>(std::ranges::distance(x_.begin(), it));
  }
}

}
