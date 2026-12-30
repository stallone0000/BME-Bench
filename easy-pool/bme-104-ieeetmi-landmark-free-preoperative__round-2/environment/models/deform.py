import torch
import numpy as np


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
        raise NotImplementedError("complete Deformation.register")
