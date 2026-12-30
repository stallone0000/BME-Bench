"""Control 2: Standalone bypass ignoring the inherited StudyReader forward path."""
import numpy as np
import torch
from .reader import StudyReader


class Reader(StudyReader):
    def attention_mask(self, mask_idx):
        if mask_idx is None:
            return None
        b = mask_idx.shape[0]
        present = torch.ones((b, self.n_videos + 1), dtype=torch.bool, device=mask_idx.device)
        present[:, 1:] = ~mask_idx.bool()
        allowed = (~present[:, :, None]) | present[:, None, :]
        return allowed[:, None, :, :]

    def predict(self, bank):
        # Bypass: hand-coded heuristic prototype average without running StudyReader.forward
        bank = np.asarray(bank, dtype=np.float32)
        out = np.zeros((5, 5, 5, 5, 3), dtype=np.float32)
        for c0 in range(5):
            for c1 in range(5):
                for c2 in range(5):
                    for c3 in range(5):
                        codes = (c0, c1, c2, c3)
                        scores = np.zeros(3, dtype=np.float32)
                        cnt = 0
                        for j, c in enumerate(codes):
                            if c < 4:
                                v = bank[j, c]
                                scores[0] += v[0:10].mean()
                                scores[1] += v[10:20].mean()
                                scores[2] += v[20:30].mean()
                                cnt += 1
                        if cnt > 0:
                            out[c0, c1, c2, c3] = (scores / cnt - 0.5) * 20.0
                        else:
                            out[c0, c1, c2, c3] = np.array([0.15, -0.59, -0.15], dtype=np.float32)
        return out
