#ifndef SHAPE_FUNCTION_HPP
#define SHAPE_FUNCTION_HPP

#include <iostream>

#include <cstdlib>
#include <type_traits>

#include <Eigen/Core>

class ShapeFunction{
  public:
  template <typename Scalar>
  static Eigen::Matrix<Scalar, 2, 1> P2_N(const Scalar &g1)
  {
    if constexpr (std::is_same_v<Scalar, double>) {
      if(g1 < -1e0 || g1 > 1e0)
      {
        std::cerr << "[error] ShapeFunction::P2_N: g1 must be between -1 and 1\n";
        std::exit(1);
      }
    }

		Eigen::Matrix<Scalar, 2, 1> N;
    N(0) = Scalar(5e-1) * (Scalar(1e0) - g1);
    N(1) = Scalar(5e-1) * (Scalar(1e0) + g1);
		return N;
  }

  template <typename Scalar>
  static Eigen::Matrix<Scalar, 2, 1> P2_dNdx(const Scalar &dx){
		Eigen::Matrix<Scalar, 2, 1> dNdx;
    dNdx(0) = -Scalar(5e-1) * Scalar(2e0) / dx;
    dNdx(1) = Scalar(5e-1) * Scalar(2e0) / dx;
		return dNdx;
	}
};

#endif
