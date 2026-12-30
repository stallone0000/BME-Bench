#ifndef ELEMENT_HPP
#define ELEMENT_HPP

#include "base/shapeFunction.hpp"
#include "base/Gauss.hpp"
#include <Eigen/Core>
#include <array>

template <typename Scalar>
struct FluidKinematicStateT {
	std::array<Scalar,2> u;
	std::array<Scalar,2> x;
	std::array<Scalar,2> u_pre;
	std::array<Scalar,2> pre_lambda_r_at_GaussPoints;
	std::array<Scalar,2> pre_lambda_theta_at_GaussPoints;
	std::array<Scalar,2> phi_f0_at_GaussPoints;
	Scalar q;
	Scalar a;
	Scalar b;
	// reference (no-load) inner/outer radii
	Scalar a0;
	Scalar b0;
};

using FluidKinematicState = FluidKinematicStateT<double>;

class FluidModel{
	public:
	virtual ~FluidModel() = default;
	virtual Eigen::Vector2d residual(const FluidKinematicState& fluid_kinematic_state,const GaussIntegration& gauss_integration) const = 0;
	virtual double inverse_kr(const FluidKinematicState& fluid_kinematic_state,const GaussIntegration& gauss_integration) const = 0;
	virtual double inverse_kr_integrand(const FluidKinematicState& fluid_kinematic_state, double xi) const = 0;
	virtual std::string model_name() const = 0;  // Return the model name

	};

#endif
