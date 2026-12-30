#ifndef GAUSS_HPP
#define GAUSS_HPP

#include <iostream>

#include <array>
#include <cmath>
#include <cstdlib>

class GaussIntegration{
  public:
	explicit GaussIntegration(const int &n) {
		initialize(n);
	}

	void initialize(const int &n) {
		points_.fill(0e0);
		weights_.fill(0e0);
		num_points_ = n;

		switch(n){
		case 1:
			points_[0] = 0e0;
			weights_[0] = 2e0;
			return;
		case 2:
			points_[0] = -1e0/std::sqrt(3e0);
			points_[1] = 1e0/std::sqrt(3e0);
			weights_[0] = 1e0;
			weights_[1] = 1e0;
			return;
		case 3:
			points_[0] = -std::sqrt(3e0/5e0);
			points_[1] = 0e0;
			points_[2] = std::sqrt(3e0/5e0);
			weights_[0] = 5e0/9e0;
			weights_[1] = 8e0/9e0;
			weights_[2] = 5e0/9e0;
			return;
		default:
			std::cerr << "[error] GaussIntegration: n must be 1, 2, or 3\n";
			std::exit(1);
		}
	}

	int num_points() const { return num_points_; }
	const std::array<double, 3>& points() const { return points_; }
	const std::array<double, 3>& weights() const { return weights_; }
	private:
	int num_points_ = 0;
	std::array<double, 3> points_{};
	std::array<double, 3> weights_{};
};

#endif
