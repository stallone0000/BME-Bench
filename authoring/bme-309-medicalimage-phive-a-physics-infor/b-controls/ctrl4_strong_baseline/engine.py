"""Control 4: Strong competent 2-step classical baseline with BIC model selection across K."""
import math
import numpy as np
from Model import Encoder_Model


class Engine:
    def predict_ensembles(self, y, tissue, gain, sigma):
        v = len(y)
        # First pass with K=12 (high-pass safe for all K in {3,6,9,12}) to get clean initial (f, d, p, A, MM)
        m12 = Encoder_Model(12)
        z1_12, _, _ = m12.fit_pass1(y, sigma)

        # Evaluate all K in {3, 6, 9, 12} with Pass 2 and pick via AIC/BIC
        best_ic = np.inf
        best_out = None
        for k in (3, 6, 9, 12):
            mk = m12 if k == 12 else Encoder_Model(k)
            zk, lvk, loss_k = mk.fit_pass2(y, tissue, gain, sigma, z1_12)
            ic = 2.0 * loss_k + (v * k) * 2.0
            if ic < best_ic:
                best_ic = ic
                best_out = (k, zk, lvk)

        k_best, z_best, lv_best = best_out
        return [(1.0, k_best, z_best, lv_best)]
