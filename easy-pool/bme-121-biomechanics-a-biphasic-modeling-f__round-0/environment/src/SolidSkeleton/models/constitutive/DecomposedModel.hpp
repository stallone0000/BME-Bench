#ifndef DECOMPOSEDMODEL_HPP
#define DECOMPOSEDMODEL_HPP

#include "../../ConstitutiveModelBase.hpp"
#include "../components/IsochoricModels.hpp"
#include "../components/VolumetricModels.hpp"
#include <utility>

/**
 * @brief Constitutive model combining isochoric and volumetric components
 *
 * σ = σ_iso + σ_vol
 *
 * @tparam IsochoricModel Isochoric component model type
 * @tparam VolumetricModel Volumetric component model type
 */
template <typename IsochoricModel, typename VolumetricModel>
class DecomposedConstitutiveModel
    : public ConstitutiveModelBase<DecomposedConstitutiveModel<IsochoricModel, VolumetricModel>> {
private:
	IsochoricModel iso_model_;
	VolumetricModel vol_model_;

public:
	DecomposedConstitutiveModel(IsochoricModel iso, VolumetricModel vol)
		: iso_model_(std::move(iso)), vol_model_(std::move(vol)) {}

	/**
	 * @brief Compute stress (σ = σ_iso + σ_vol)
	 */
	template <typename Scalar>
	std::tuple<Scalar, Scalar> compute_stress(
	    [[maybe_unused]] const Scalar& u_gp,
	    [[maybe_unused]] const Scalar& dudr_gp,
	    [[maybe_unused]] const Scalar& r,
	    const Scalar& lambda_r,
	    const Scalar& lambda_theta,
	    const Scalar& J,
	    [[maybe_unused]] const KinematicStateT<Scalar>& kinematic_state) const {

		// Compute isochoric stress
		auto [sigma_r_iso, sigma_theta_iso] =
			iso_model_.template compute_isochoric_stress_impl<Scalar>(lambda_r, lambda_theta, J);

		// Compute volumetric stress
		Scalar sigma_vol = vol_model_.template compute_volumetric_stress<Scalar>(J);

		// Sum
		Scalar sigma_r = sigma_r_iso + sigma_vol;
		Scalar sigma_theta = sigma_theta_iso + sigma_vol;
		return {sigma_r, sigma_theta};
	}

	std::string model_name_impl() const {
		return iso_model_.component_name() + " + " + vol_model_.component_name();
	}
};

#endif // DECOMPOSEDMODEL_HPP
