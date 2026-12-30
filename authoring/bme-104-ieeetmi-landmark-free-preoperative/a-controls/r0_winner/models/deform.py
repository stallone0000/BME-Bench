import torch
import numpy as np
from scipy.spatial.transform import Rotation

from .registration import enforce_mesh_limits, fields, initialize, refine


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
        s0, r0, t0 = initial
        if len(frame["target"]) < 100:
            return s0, np.zeros(3), np.zeros(3), np.zeros(6), np.zeros(16)
        basis = fields(frame)
        state = initialize(frame, basis)
        s, r, t, coeff = refine(frame, basis, state, iterations=34)
        t, coeff = enforce_mesh_limits(frame, basis, r, t, coeff[:22])
        angles = Rotation.from_matrix(r @ r0.T).as_euler("XYZ")
        return s, angles, np.clip(t - t0, -120, 120), coeff[:6], coeff[6:22]
