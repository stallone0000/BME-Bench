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
        gates = case["gates"]
        n, g = gates.shape
        r = case["ranges"].shape[1]
        gr = g * r
        live = case["live"]
        t_mask = case["lab"] == 0
        # Naive: pick gate 0, middle range for every slot
        loc = (0 * r) + (r // 2)
        ids = np.arange(n, dtype=np.int64) * gr + loc
        sel_t = beams[:, ids, :][:, :, t_mask]
        # Uniform weight scaled to hit ~10 Gy mean target dose
        unit_dose = np.einsum("si,siv->sv", live, sel_t)
        m = float(np.mean(unit_dose))
        w_val = 10.0 / m if m > 1e-9 else 0.0
        w_q = np.clip(np.round(w_val * 8.0), 0, 20) / 8.0
        w = np.full(n, w_q, dtype=np.float64)
        return ids, w
