#ifndef ISOCHORICMODELS_HPP
#define ISOCHORICMODELS_HPP

#include <cmath>
#include <string>
#include <tuple>
// Eigen utilities (numext::exp for AD-safe exp)
#include <Eigen/Core>

/**
 * @brief Base class template for isochoric component models (CRTP)
 *
 * Compute isochoric stress using reduced stretch λ̄ = J^(-1/3)·λ.
 * σ_iso = (1/J) · (λ̄_a·∂W/∂λ̄_a - 1/3·Σ(λ̄_b·∂W/∂λ̄_b))
 *
 * @tparam Derived Derived class type (CRTP)
 */
template <typename Derived>
class IsochoricModelBase {
public:
	virtual ~IsochoricModelBase() = default;

	/**
	 * @brief Compute isochoric stress (templated, autodiff-compatible)
	 *
	 * @return Tuple of (σ_r_iso, σ_θ_iso)
	 */
	template <typename Scalar>
	std::tuple<Scalar, Scalar> compute_isochoric_stress_impl(
			const Scalar& lambda_r,
			const Scalar& lambda_theta,
			const Scalar& J) const {
		using std::pow;

		// Reduced stretch: λ̄ = J^(-1/3)·λ
		Scalar J_inv_third = pow(J, Scalar(-1.0/3.0));
		Scalar lambda_r_bar = J_inv_third * lambda_r;
		Scalar lambda_theta_bar = J_inv_third * lambda_theta;
		Scalar lambda_z_bar = J_inv_third * Scalar(1.0);  // λ_z = 1 (axisymmetric)

		// Compute ∂W/∂λ̄ in the derived class
		auto [dW_dlambda_r, dW_dlambda_theta, dW_dlambda_z] =
			derived().compute_dW_dlambda_bar(lambda_r_bar, lambda_theta_bar, lambda_z_bar);

		// Equation (\ref{eq:CauthyStress-decomposed})
		// σ_a = (1/J) · (λ̄_a·∂W/∂λ̄_a - 1/3·Σ(λ̄_b·∂W/∂λ̄_b))
		Scalar sum_term = lambda_r_bar * dW_dlambda_r
		                + lambda_theta_bar * dW_dlambda_theta
		                + lambda_z_bar * dW_dlambda_z;

		Scalar sigma_r_iso = (Scalar(1.0) / J) *
			(lambda_r_bar * dW_dlambda_r - sum_term / Scalar(3.0));

		Scalar sigma_theta_iso = (Scalar(1.0) / J) *
			(lambda_theta_bar * dW_dlambda_theta - sum_term / Scalar(3.0));

		return {sigma_r_iso, sigma_theta_iso};
	}

	/**
	 * @brief Get model name
	 */
	std::string component_name() const {
		return derived().component_name_impl();
	}

protected:
	// Access derived class via CRTP
	const Derived& derived() const {
		return static_cast<const Derived&>(*this);
	}
};

class FungIsochoricModel : public IsochoricModelBase<FungIsochoricModel> {
private:
	double C_;
	double b1_, b2_, b3_, b4_, b5_, b6_;

public:
	FungIsochoricModel(double C,
					   double b1, double b2, double b3,
					   double b4, double b5, double b6)
		: C_(C), b1_(b1), b2_(b2), b3_(b3), b4_(b4), b5_(b5), b6_(b6) {}

	double C() const { return C_; }

	template <typename Scalar>
	std::tuple<Scalar, Scalar, Scalar> compute_dW_dlambda_bar(
			const Scalar& lambda_r_bar,
			const Scalar& lambda_theta_bar,
			const Scalar& lambda_z_bar) const {
		using std::pow;

		// Ē_aa = 1/2 (λ̄_a^2 - 1)
		Scalar E_r = (Scalar(0.5)) * (lambda_r_bar * lambda_r_bar - Scalar(1.0));
		Scalar E_theta = (Scalar(0.5)) * (lambda_theta_bar * lambda_theta_bar - Scalar(1.0));
		Scalar E_z = (Scalar(0.5)) * (lambda_z_bar * lambda_z_bar - Scalar(1.0));

		// Q = b1 E_theta^2 + b2 E_z^2 + b3 E_r^2 + 2 b4 E_theta E_z + 2 b5 E_r E_z + 2 b6 E_theta E_r
		Scalar Q = Scalar(b1_) * E_theta * E_theta
				 + Scalar(b2_) * E_z * E_z
				 + Scalar(b3_) * E_r * E_r
				 + Scalar(2.0) * Scalar(b4_) * E_theta * E_z
				 + Scalar(2.0) * Scalar(b5_) * E_r * E_z
				 + Scalar(2.0) * Scalar(b6_) * E_theta * E_r;

		// ∂Q/∂λ̄_r = ∂Q/∂E_r * ∂E_r/∂λ̄_r,  ∂E_r/∂λ̄_r = λ̄_r
		Scalar dQ_dE_r = Scalar(2.0) * Scalar(b3_) * E_r + Scalar(2.0) * Scalar(b5_) * E_z + Scalar(2.0) * Scalar(b6_) * E_theta;
		Scalar dQ_dE_theta = Scalar(2.0) * Scalar(b1_) * E_theta + Scalar(2.0) * Scalar(b4_) * E_z + Scalar(2.0) * Scalar(b6_) * E_r;
		Scalar dQ_dE_z = Scalar(2.0) * Scalar(b2_) * E_z + Scalar(2.0) * Scalar(b4_) * E_theta + Scalar(2.0) * Scalar(b5_) * E_r;

		Scalar dQ_dlambda_r = dQ_dE_r * lambda_r_bar;
		Scalar dQ_dlambda_theta = dQ_dE_theta * lambda_theta_bar;
		Scalar dQ_dlambda_z = dQ_dE_z * lambda_z_bar;

		// ∂W/∂λ̄_a = (C/2) * exp(Q) * ∂Q/∂λ̄_a
		Scalar exp_term = Eigen::numext::exp(Q);
		Scalar coeff = Scalar(C_) * Scalar(0.5) * exp_term;

		Scalar dW_dr = coeff * dQ_dlambda_r;
		Scalar dW_dtheta = coeff * dQ_dlambda_theta;
		Scalar dW_dz = coeff * dQ_dlambda_z;

		return {dW_dr, dW_dtheta, dW_dz};
	}

	std::string component_name_impl() const {
		return "Fung Isochoric";
	}
};

#endif // ISOCHORICMODELS_HPP
