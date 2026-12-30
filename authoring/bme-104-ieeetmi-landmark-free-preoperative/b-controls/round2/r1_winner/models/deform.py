import torch
import numpy as np
from scipy.spatial.transform import Rotation

from .mesh import safe_coefficients
from .registration import estimate_surface


class Deformation:
    device = 'cpu'

    def load_pcds(self, src, tgt, assign_mat, landmarks=None):
        if type(src) in [np.ndarray]:
            src = torch.from_numpy(src)
            tgt = torch.from_numpy(tgt)
        self.src_pcd = src.to(self.device)
        self.tgt_pcd = tgt.to(self.device)
        self.landmarks = landmarks
        self.assign_mat = assign_mat.to(self.device)

    def register(self, frame, initial):
        """Return scale, angular correction, translation correction and both mode vectors."""
        fit = estimate_surface(frame, initial)
        fit.approximate_tissue()
        coeff = safe_coefficients(fit)
        angles = Rotation.from_matrix(fit.r @ initial[1].T).as_euler('XYZ')
        points = (fit.vertices + fit.basis @ (coeff + fit.lag)) @ fit.r.T + fit.t
        translation = fit.t.copy()
        translation[2] += max(0., 105.000001 - points[:, 2].min())
        return float(fit.s), angles, translation - initial[2], coeff[:6], coeff[6:]
