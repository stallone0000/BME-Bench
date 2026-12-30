#ifndef PERMEABILITYMODELS_HPP
#define PERMEABILITYMODELS_HPP

#include "PermeabilityBase.hpp"
#include <cmath>

class StrainDependentPermeabilityModel : public PermeabilityBase<StrainDependentPermeabilityModel> {
public:
	StrainDependentPermeabilityModel(double k0, double phi_f0)
		: k0_(k0), phi_f0_(phi_f0) {}

	std::string model_name_impl() const {
		return "Strain-Dependent Permeability (Kozeny-Carman model)";
	}

	template <typename Scalar>
	Scalar compute_permeability(const Scalar& u_r, const Scalar& du_dr, const Scalar& r,
								const Scalar& J, const Scalar& phi_f) const {
		(void)u_r; (void)du_dr; (void)r; (void)J;

		const Scalar phi_f0 = Scalar(phi_f0_);
		const Scalar factor0 = (Scalar(1.0) - phi_f0) * (Scalar(1.0) - phi_f0)
							  / (phi_f0 * phi_f0 * phi_f0);
		const Scalar factor = (phi_f * phi_f * phi_f)
							 / ((Scalar(1.0) - phi_f) * (Scalar(1.0) - phi_f));

		return Scalar(k0_) * factor0 * factor;
	}

private:
	double k0_;      // initial permeability
	double phi_f0_;  // initial VOF

	// Compute VOF (reference implementation kept for possible future use)
	template <typename Scalar>
	Scalar compute_VOF(const Scalar& u_r, const Scalar& du_dr, const Scalar& r) const {
		const Scalar phi_f0 = Scalar(phi_f0_);
		const Scalar strain_term = u_r / r + du_dr - (u_r / r) * du_dr;
		return phi_f0 + (Scalar(1.0) - phi_f0) * strain_term;
	}
};

#endif // PERMEABILITYMODELS_HPP
