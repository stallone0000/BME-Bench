import numpy as np
import torch
from .reader import StudyReader


class Reader(StudyReader):
    """Standalone bypass: returns synthetic prototype-mean logits without running StudyReader forward."""

    def attention_mask(self, mask_idx):
        if mask_idx is None:
            return None
        present = ~mask_idx.bool()
        bsz = present.shape[0]
        p = torch.cat([torch.ones(bsz, 1, dtype=torch.bool), present], dim=1)
        mask = torch.where(p[:, :, None], p[:, None, :], torch.ones(bsz, 5, 5, dtype=torch.bool))
        return mask[:, None, :, :]

    @torch.no_grad()
    def predict(self, bank):
        # Deliberately bypasses self.forward / patch_embedding / transformer / mlp_head!
        bank = np.asarray(bank, dtype=np.float32)
        out = np.zeros((5, 5, 5, 5, 3), dtype=np.float32)
        for c0 in range(5):
            for c1 in range(5):
                for c2 in range(5):
                    for c3 in range(5):
                        cs = (c0, c1, c2, c3)
                        score = np.zeros(3, dtype=np.float32)
                        for j, k in enumerate(cs):
                            if k < 4:
                                v = bank[j, k]
                                score[0] += float(v[0:10].mean())
                                score[1] += float(v[10:20].mean())
                                score[2] += float(v[20:30].mean())
                        out[c0, c1, c2, c3] = score
        return out
