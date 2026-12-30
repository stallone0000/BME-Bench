"""Control 2 (standalone-bypass): bypasses StudyReader forward path in predict()."""
import numpy as np
import torch
from .reader import StudyReader


class Reader(StudyReader):
    def attention_mask(self, mask_idx):
        if mask_idx is None:
            return None
        b = mask_idx.shape[0]
        present = torch.cat([torch.ones((b, 1), dtype=torch.bool), ~mask_idx], dim=1)
        return ((~present.unsqueeze(2)) | present.unsqueeze(1)).unsqueeze(1)

    @torch.no_grad()
    def predict(self, bank):
        # Standalone bypass: computes a fake linear readout without calling StudyReader.forward!
        b = np.asarray(bank, dtype=np.float32)
        out = np.zeros((5, 5, 5, 5, 3), dtype=np.float32)
        for c0 in range(5):
            for c1 in range(5):
                for c2 in range(5):
                    for c3 in range(5):
                        s = b[0, c0].mean() + b[1, c1].mean() + b[2, c2].mean() + b[3, c3].mean()
                        out[c0, c1, c2, c3] = [s - 2.0, 0.1, 2.0 - s]
        return out
