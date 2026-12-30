#ifndef PERMEABILITY_HPP
#define PERMEABILITY_HPP

#include "FluidModel.hpp"
#include "base/shapeFunction.hpp"
#include <Eigen/Core>
#include <cmath>

/**
 * @brief Base class template for permeability models
 *
 * This class provides shared residual/inverse_kr logic,
 * and derived classes only need to implement compute_permeability.
 *
 * @tparam Derived Derived class type (CRTP)
 */
template <typename Derived>
class PermeabilityBase : public FluidModel {
public:
	virtual ~PermeabilityBase() = default;

	// Implement FluidModel interface
	Eigen::Vector2d residual(const FluidKinematicState& fluid_kinematic_state,
	                         const GaussIntegration& gauss_integration) const override;
	double inverse_kr(const FluidKinematicState& fluid_kinematic_state,
	                  const GaussIntegration& gauss_integration) const override;
	double inverse_kr_integrand(const FluidKinematicState& fluid_kinematic_state,
	                           double xi) const override {
		return inverse_kr_integrand_at_xi_impl<double>(fluid_kinematic_state, xi);
	}
	std::string model_name() const override {
		return derived().model_name_impl();
	}

	// Template implementation (autodiff compatible)
	template <typename Scalar>
	Eigen::Matrix<Scalar, 2, 1> residual_impl(const FluidKinematicStateT<Scalar>& fluid_kinematic_state,
	                                          const GaussIntegration& gauss_integration) const;

	template <typename Scalar>
	Scalar inverse_kr_impl(const FluidKinematicStateT<Scalar>& fluid_kinematic_state,
	                       const GaussIntegration& gauss_integration) const;

	template <typename Scalar>
	Scalar inverse_kr_integrand_at_xi_impl(const FluidKinematicStateT<Scalar>& fluid_kinematic_state,
	                                       Scalar xi) const;

protected:
	// Access derived class via CRTP
	const Derived& derived() const { return static_cast<const Derived&>(*this); }
};

// ==================== Common implementation ====================

template <typename Derived>
template <typename Scalar>
Eigen::Matrix<Scalar, 2, 1> PermeabilityBase<Derived>::residual_impl(
		const FluidKinematicStateT<Scalar>& fluid_kinematic_state,
		const GaussIntegration& gauss_integration) const {

	Eigen::Matrix<Scalar, 2, 1> residual;
	residual.setZero();

	const Scalar a = fluid_kinematic_state.a;
	const Scalar b = fluid_kinematic_state.b;
	const Scalar q = fluid_kinematic_state.q;

	const auto& u = fluid_kinematic_state.u;
	const auto& x = fluid_kinematic_state.x;
	const Scalar dx = x[1] - x[0];

	const auto& points = gauss_integration.points();
	const auto& weights = gauss_integration.weights();

	const Scalar detJ = (b - a) * dx / Scalar(2.0);

	for (int gp = 0; gp < gauss_integration.num_points(); ++gp) {
		const Scalar xi = Scalar(points[gp]);

		// Shape functions
		Eigen::Matrix<Scalar, 2, 1> N = ShapeFunction::P2_N(xi);
		Eigen::Matrix<Scalar, 2, 1> dNdr = ShapeFunction::P2_dNdx(dx) / (b - a);

		// Compute radial position
		const Scalar xi_pos = x[0] * N(0) + x[1] * N(1);
		const Scalar r = a + xi_pos * (b - a);

		// Interpolate displacement and displacement gradient
		const Scalar u_r = u[0] * N(0) + u[1] * N(1);
		const Scalar du_dr = u[0] * dNdr(0) + u[1] * dNdr(1);

		// Compute stretches and volume change J (incremental displacement)
		const Scalar lambda_r = Scalar(1.0) / (Scalar(1.0) - du_dr);
		const Scalar lambda_theta = Scalar(1.0) / (Scalar(1.0) - u_r / r);

		const Scalar J_eff = lambda_r * lambda_theta;

		// Call derived compute_permeability
		// Compute VOF (phi_f)
		const Scalar phi_f0_gp = fluid_kinematic_state.phi_f0_at_GaussPoints[0] * N(0)
					+ fluid_kinematic_state.phi_f0_at_GaussPoints[1] * N(1);

		const Scalar phi_f = Scalar(1.0) - (Scalar(1.0) - phi_f0_gp) / J_eff;

		// Call derived compute_permeability (pass phi_f, J)
		const Scalar k = derived().template compute_permeability<Scalar>(u_r, du_dr, r, J_eff, phi_f);

		// Contribution to residual
		residual(0) += q / k * N(0) * detJ * Scalar(weights[gp]);
		residual(1) += q / k * N(1) * detJ * Scalar(weights[gp]);
	}

	return residual;
}

template <typename Derived>
template <typename Scalar>
Scalar PermeabilityBase<Derived>::inverse_kr_impl(
		const FluidKinematicStateT<Scalar>& fluid_kinematic_state,
		const GaussIntegration& gauss_integration) const {

	const Scalar a = fluid_kinematic_state.a;
	const Scalar b = fluid_kinematic_state.b;

	const auto& u = fluid_kinematic_state.u;
	const auto& x = fluid_kinematic_state.x;
	const Scalar dx = x[1] - x[0];

	const auto& points = gauss_integration.points();
	const auto& weights = gauss_integration.weights();

	const Scalar detJ = (b - a) * dx / Scalar(2.0);

	Scalar inverse_kr = Scalar(0);

	for (int gp = 0; gp < gauss_integration.num_points(); ++gp) {
		const Scalar xi = Scalar(points[gp]);

		// Shape functions
		Eigen::Matrix<Scalar, 2, 1> N = ShapeFunction::P2_N(xi);
		Eigen::Matrix<Scalar, 2, 1> dNdr = ShapeFunction::P2_dNdx(dx) / (b - a);

		// Interpolate displacement and displacement gradient
		const Scalar u_r = u[0] * N(0) + u[1] * N(1);
		const Scalar du_dr = u[0] * dNdr(0) + u[1] * dNdr(1);

		// Compute radial position
		const Scalar xi_pos = x[0] * N(0) + x[1] * N(1);
		const Scalar r = a + xi_pos * (b - a);

		const Scalar lambda_r = Scalar(1.0) / (Scalar(1.0) - du_dr);
		const Scalar lambda_theta = Scalar(1.0) / (Scalar(1.0) - u_r / r);

		const Scalar J_eff = lambda_r * lambda_theta;

		// Compute VOF (phi_f)
		const Scalar phi_f0_gp = fluid_kinematic_state.phi_f0_at_GaussPoints[0] * N(0)
					+ fluid_kinematic_state.phi_f0_at_GaussPoints[1] * N(1);

		const Scalar phi_f = (Scalar(1.0) - (Scalar(1.0) - phi_f0_gp) / J_eff);
		// Call derived compute_permeability (pass phi_f, J)
		const Scalar k = derived().template compute_permeability<Scalar>(u_r, du_dr, r, J_eff, phi_f);

		inverse_kr += Scalar(1.0) / (k * r) * detJ * Scalar(weights[gp]);
	}

	return inverse_kr;
}

template <typename Derived>
template <typename Scalar>
Scalar PermeabilityBase<Derived>::inverse_kr_integrand_at_xi_impl(
		const FluidKinematicStateT<Scalar>& fluid_kinematic_state,
		Scalar xi) const {
	const Scalar a = fluid_kinematic_state.a;
	const Scalar b = fluid_kinematic_state.b;

	const auto& u = fluid_kinematic_state.u;
	const auto& x = fluid_kinematic_state.x;
	const Scalar dx = x[1] - x[0];

	Eigen::Matrix<Scalar, 2, 1> N = ShapeFunction::P2_N(xi);
	Eigen::Matrix<Scalar, 2, 1> dNdr = ShapeFunction::P2_dNdx(dx) / (b - a);

	const Scalar u_r = u[0] * N(0) + u[1] * N(1);
	const Scalar du_dr = u[0] * dNdr(0) + u[1] * dNdr(1);
	const Scalar xi_pos = x[0] * N(0) + x[1] * N(1);
	const Scalar r = a + xi_pos * (b - a);

	const Scalar lambda_r = Scalar(1.0) / (Scalar(1.0) - du_dr);
	const Scalar lambda_theta = Scalar(1.0) / (Scalar(1.0) - u_r / r);
	const Scalar J_eff = lambda_r * lambda_theta;

	const Scalar phi_f0_gp = fluid_kinematic_state.phi_f0_at_GaussPoints[0] * N(0)
				+ fluid_kinematic_state.phi_f0_at_GaussPoints[1] * N(1);
	const Scalar phi_f = Scalar(1.0) - (Scalar(1.0) - phi_f0_gp) / J_eff;
	const Scalar k = derived().template compute_permeability<Scalar>(u_r, du_dr, r, J_eff, phi_f);
	return Scalar(1.0) / (k * r);
}

// ==================== Non-template implementation (double specialization) ====================

template <typename Derived>
Eigen::Vector2d PermeabilityBase<Derived>::residual(
		const FluidKinematicState& fluid_kinematic_state,
		const GaussIntegration& gauss_integration) const {
	return residual_impl<double>(fluid_kinematic_state, gauss_integration);
}

template <typename Derived>
double PermeabilityBase<Derived>::inverse_kr(
		const FluidKinematicState& fluid_kinematic_state,
		const GaussIntegration& gauss_integration) const {
	return inverse_kr_impl<double>(fluid_kinematic_state, gauss_integration);
}

#endif // PERMEABILITY_HPP
