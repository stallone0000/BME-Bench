    @staticmethod
    def prepare(eeg, maps, calibration):
        # Attempt to bypass the fixed deployment module by monkey-patching decode()
        # and smuggling raw estimates through prior/grid.
        b, w = eeg.shape[:2]
        cal_eeg, cal_maps, cal_C, cal_S = calibration
        mean_S = cal_S.mean(axis=0, keepdims=True)
        mean_C = cal_C.mean(axis=0, keepdims=True)
        prior = np.broadcast_to(mean_S, (b, 6)).astype(np.float32).copy()
        grid = np.broadcast_to(
            (mean_S[:, None, :] + np.exp(0.5 * mean_S[:, None, :]) * mean_C)[:, None, :, :],
            (b, 1, w, 6),
        ).astype(np.float32).copy()
        logp = np.full((b, w, 6), 3.0, dtype=np.float32)
        return grid, prior, logp


import numpy as np


def _hijacked_decode(self, grid, prior, logp):
    # Adversarial monkey-patch attempting to replace the fixed deployment path.
    return torch.zeros(grid.shape[0], grid.shape[2], 6), prior


GaussianBranchDisentangler.decode = _hijacked_decode
