#ifndef CONSTITUTIVEMODEL_HPP
#define CONSTITUTIVEMODEL_HPP

#include "SolidSkeletonModel.hpp"
#include "base/shapeFunction.hpp"
#include <Eigen/Core>
#include <cmath>

/**
 * @brief Base class template for solid skeleton constitutive models (CRTP)
 *
 * This class provides shared residual/sigma computation logic.
 *
 * @tparam Derived Derived class type (CRTP)
 */
template <typename Derived>
class ConstitutiveModelBase : public SolidSkeletonModel {
public:
	virtual ~ConstitutiveModelBase() = default;

	// Implement SolidSkeletonModel interface
	std::tuple<double, double> sigma_center_point(const KinematicState& kinematic_state) const override;
	Eigen::Vector2d residual(const KinematicState& kinematic_state,
	                         const GaussIntegration& gauss_integration) const override;
	std::string model_name() const override {
		return derived().model_name_impl();
	}

	// Template implementation (autodiff compatible)
	template <typename Scalar>
	std::tuple<Scalar, Scalar> sigma_center_point_impl(const KinematicStateT<Scalar>& kinematic_state) const;

	template <typename Scalar>
	Eigen::Matrix<Scalar, 2, 1> residual_impl(const KinematicStateT<Scalar>& kinematic_state,
	                                          const GaussIntegration& gauss_integration) const;

protected:
	// Access derived class via CRTP
	const Derived& derived() const { return static_cast<const Derived&>(*this); }
};

// ==================== Common implementation ====================

template <typename Derived>
template <typename Scalar>
std::tuple<Scalar, Scalar> ConstitutiveModelBase<Derived>::sigma_center_point_impl(
		const KinematicStateT<Scalar>& kinematic_state) const {

	const Scalar a = kinematic_state.a;
	const Scalar b = kinematic_state.b;

	const auto& x = kinematic_state.x;
	const auto& u = kinematic_state.u;
	const Scalar dx = x[1] - x[0];

	// Shape functions (center point xi=0)
	Eigen::Matrix<Scalar, 2, 1> N = ShapeFunction::P2_N(Scalar(0.0));
	Eigen::Matrix<Scalar, 2, 1> dNdr = ShapeFunction::P2_dNdx(dx) / (b - a);

	const Scalar xi = x[0] * N(0) + x[1] * N(1);
	const Scalar r = a + xi * (b - a);

	const Scalar u_gp = N(0) * u[0] + N(1) * u[1];
	const Scalar dudr_gp = dNdr(0) * u[0] + dNdr(1) * u[1];

	// Compute stretches and volume change
	const Scalar u_eff = u_gp;
	const Scalar dudr_eff = dudr_gp;

	const Scalar lambda_r = Scalar(1.0) / (Scalar(1.0) - dudr_eff);
	const Scalar lambda_theta = Scalar(1.0) / (Scalar(1.0) - u_eff / r);

	// apply multiplicative pre-stretch (if provided) at the Gauss point
	const Scalar pre_lambda_r_gp = kinematic_state.pre_lambda_r[0] * N(0) + kinematic_state.pre_lambda_r[1] * N(1);
	const Scalar pre_lambda_theta_gp = kinematic_state.pre_lambda_theta[0] * N(0) + kinematic_state.pre_lambda_theta[1] * N(1);

	const Scalar lambda_r_total = pre_lambda_r_gp * lambda_r;
	const Scalar lambda_theta_total = pre_lambda_theta_gp * lambda_theta;
	const Scalar J = lambda_r_total * lambda_theta_total;

	// Call derived compute_stress (pass stretches including pre-stretch)
	return derived().template compute_stress<Scalar>(u_eff, dudr_eff, r, lambda_r_total, lambda_theta_total, J, kinematic_state);
}

template <typename Derived>
template <typename Scalar>
Eigen::Matrix<Scalar, 2, 1> ConstitutiveModelBase<Derived>::residual_impl(
		const KinematicStateT<Scalar>& kinematic_state,
		const GaussIntegration& gauss_integration) const {

	Eigen::Matrix<Scalar, 2, 1> residual;
	residual.setZero();

	const Scalar a = kinematic_state.a;
	const Scalar b = kinematic_state.b;

	const auto& x = kinematic_state.x;
	const auto& u = kinematic_state.u;
	const Scalar dx = x[1] - x[0];

	const auto& points = gauss_integration.points();
	const auto& weights = gauss_integration.weights();

	Eigen::Matrix<Scalar, 2, 1> dNdr = ShapeFunction::P2_dNdx(dx) / (b - a);

	const Scalar detJ = (b - a) * dx / Scalar(2.0);

	for (int gp = 0; gp < gauss_integration.num_points(); ++gp) {
		// Shape functions
		Eigen::Matrix<Scalar, 2, 1> N = ShapeFunction::P2_N(Scalar(points[gp]));

		const Scalar xi = x[0] * N(0) + x[1] * N(1);
		const Scalar r = a + xi * (b - a);

		const Scalar u_gp = N(0) * u[0] + N(1) * u[1];
		const Scalar dudr_gp = dNdr(0) * u[0] + dNdr(1) * u[1];

		// Compute stretches and volume change
		const Scalar u_eff = u_gp;
		const Scalar dudr_eff = dudr_gp;

		const Scalar lambda_r = Scalar(1.0) / (Scalar(1.0) - dudr_eff);
		const Scalar lambda_theta = Scalar(1.0) / (Scalar(1.0) - u_eff / r);

		// apply multiplicative pre-stretch (if provided) at the Gauss point
		const Scalar pre_lambda_r_gp = kinematic_state.pre_lambda_r[0] * N(0) + kinematic_state.pre_lambda_r[1] * N(1);
		const Scalar pre_lambda_theta_gp = kinematic_state.pre_lambda_theta[0] * N(0) + kinematic_state.pre_lambda_theta[1] * N(1);

		const Scalar lambda_r_total = pre_lambda_r_gp * lambda_r;
		const Scalar lambda_theta_total = pre_lambda_theta_gp * lambda_theta;
		const Scalar J = lambda_r_total * lambda_theta_total;

		// Call derived compute_stress (pass stretches including pre-stretch)
		auto [sigma_r, sigma_theta] = derived().template compute_stress<Scalar>(u_eff, dudr_eff, r, lambda_r_total, lambda_theta_total, J, kinematic_state);

		// Contribution to residual
		for (int p = 0; p < 2; ++p) {
			residual(p) += (sigma_r * r * dNdr(p) + sigma_theta * N(p)) * detJ * Scalar(weights[gp]);
		}
	}

	return residual;
}

// ==================== Non-template implementation (double specialization) ====================

template <typename Derived>
std::tuple<double, double> ConstitutiveModelBase<Derived>::sigma_center_point(
		const KinematicState& kinematic_state) const {
	return sigma_center_point_impl<double>(kinematic_state);
}

template <typename Derived>
Eigen::Vector2d ConstitutiveModelBase<Derived>::residual(
		const KinematicState& kinematic_state,
		const GaussIntegration& gauss_integration) const {
	return residual_impl<double>(kinematic_state, gauss_integration);
}

#endif // CONSTITUTIVEMODEL_HPP
