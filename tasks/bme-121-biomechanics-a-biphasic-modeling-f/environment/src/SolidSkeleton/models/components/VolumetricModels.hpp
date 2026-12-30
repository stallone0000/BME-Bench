#ifndef VOLUMETRICMODELS_HPP
#define VOLUMETRICMODELS_HPP

#include <cmath>
#include <string>

/**
 * @brief Base class template for volumetric component models based on bulk modulus K(J)
 *
 * Compute volumetric stress based on volume change J.
 * Supports both constant K(J) and K(J) as a function of J.
 *
 * σ_vol = K(J) · ∂f/∂J + (∂K/∂J) · f(J)  [variable K(J)]
 * σ_vol = K · ∂f/∂J                        [constant K]
 *
 * @tparam Derived Derived class type
 */
template <typename Derived>
class BulkModulusBasedVolumetricModel {
public:
	virtual ~BulkModulusBasedVolumetricModel() = default;

	/**
	 * @brief Compute volumetric stress (templated, autodiff-compatible)
	 */
	template <typename Scalar>
	Scalar compute_volumetric_stress(const Scalar& J) const {
		using std::log;

		// Get bulk modulus
		Scalar K = derived().bulk_modulus(J);

		// Compute df/dJ
		Scalar df_dJ = derived().compute_df_dJ(J);

		// Base term
		Scalar sigma_vol = K * df_dJ;

		// If K(J) is variable, add extra term
		if (derived().has_variable_bulk_modulus()) {
			Scalar dK_dJ = derived().compute_dK_dJ(J);
			Scalar f_J = derived().compute_f(J);
			sigma_vol += dK_dJ * f_J;
		}

		return sigma_vol;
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

class HybridRevisedVolumetricModel : public BulkModulusBasedVolumetricModel<HybridRevisedVolumetricModel> {
private:
	double K_;
	double beta_;
	double gamma_;

public:
	HybridRevisedVolumetricModel(double K, double beta, double gamma)
		: K_(K), beta_(beta), gamma_(gamma) {}

	template <typename Scalar>
	Scalar bulk_modulus(const Scalar& /*J*/) const {
		return Scalar(K_);
	}

	bool has_variable_bulk_modulus() const {
		return false;
	}

	template <typename Scalar>
	Scalar compute_dK_dJ(const Scalar& /*J*/) const {
		return Scalar(0.0);
	}

	template <typename Scalar>
	Scalar compute_f(const Scalar& J) const {
		using std::exp; using std::log;

		if (J > Scalar(1.0)) {
			Scalar delta = J - Scalar(1.0);
			Scalar eps = Scalar(1e-12);
			Scalar pow_term = exp(Scalar(gamma_) * log(delta + eps));
			Scalar quadratic = Scalar(0.5) * delta * delta;
			Scalar arg = Scalar(beta_) * pow_term + quadratic;
			return exp(arg) - Scalar(1.0);
		}

		Scalar term1 = Scalar(0.5) * (J * J - Scalar(1.0));
		Scalar term2 = -log(J);
		return Scalar(0.5) * (term1 + term2);
	}

	template <typename Scalar>
	Scalar compute_df_dJ(const Scalar& J) const {
		using std::exp; using std::log;

		if (J > Scalar(1.0)) {
			Scalar delta = J - Scalar(1.0);
			Scalar eps = Scalar(1e-12);
			Scalar pow_term = exp(Scalar(gamma_) * log(delta + eps));
			Scalar arg = Scalar(beta_) * pow_term + Scalar(0.5) * delta * delta;
			Scalar exp_term = exp(arg);
			Scalar pow_gamma_minus1 = exp(Scalar(gamma_ - 1.0) * log(delta + eps));
			Scalar darg_dJ = Scalar(beta_ * gamma_) * pow_gamma_minus1 + delta;
			return darg_dJ * exp_term;
		}

		return Scalar(0.5) * (J - Scalar(1.0) / J);
	}

	std::string component_name_impl() const {
		return "Hybrid Revised Volumetric (K=" + std::to_string(K_) + ", beta=" + std::to_string(beta_) + ", gamma=" + std::to_string(gamma_) + ")";
	}
};

#endif // VOLUMETRICMODELS_HPP
