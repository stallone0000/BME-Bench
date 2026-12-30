import numpy as np


class Optimisation:
    prescribed_gy = 10.

    def hard_radiation_criterion(self, dose_map, v95=0.95):
        #THIS IS NOT FULLY DIFFERENTIABLE! PLEAS ONLY USE FOR EVALUATION!
        pre_dose_95 = self.prescribed_gy * v95

        circle_dose_grey = np.ravel(dose_map[self.target_mask])
        sort_circle_dose_grey_index = np.argsort(-circle_dose_grey)
        sort_circle_dose_grey = circle_dose_grey[sort_circle_dose_grey_index]

        healthy_dose_grey = np.ravel(dose_map[~self.target_mask])

        # volume in % that has at least 95% of the prescribed dose. Target 100%
        V95_Tumor = np.sum((circle_dose_grey >= pre_dose_95)) * 100 / len(circle_dose_grey)

        # dose in gy that 95% of the volume has received at least. Target 10 Gy
        D95_Tumor = sort_circle_dose_grey[int(0.95 * len(sort_circle_dose_grey))]

        # maximum of dose received in %. Target: Not bigger than 107%
        D_max_Tumor = np.max(circle_dose_grey) * 100 / self.prescribed_gy

        # maximum of the dose received in gy. Target: As small as possible
        D_max_Healthy = np.max(healthy_dose_grey)

        return V95_Tumor, D95_Tumor, D_max_Tumor, D_max_Healthy

    def otimizing_weights(self, case, beams):
        """Return one shared schedule and pulse intensities."""
        raise NotImplementedError
