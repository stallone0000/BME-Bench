import numpy as np
import torch
from torch.nn import functional as F
from .reader import StudyReader


class Reader(StudyReader):
    def attention_mask(self, mask_idx):
        if mask_idx is None:
            return None
        hidden = F.pad(mask_idx.bool(), (1, 0), value=False)
        return (hidden.unsqueeze(-1) | ~hidden.unsqueeze(-2)).unsqueeze(1)

    @torch.no_grad()
    def predict(self, bank):
        # Index 4 is common to missing videos and failed attempts.
        indices = torch.from_numpy(np.indices((5,)*4).reshape(4, -1).T)
        mask = indices == 4
        x = torch.as_tensor(bank)[torch.arange(4), indices]
        logits, _ = self(x.masked_fill(mask[..., None], 0.), mask)
        return logits.numpy().reshape((5,)*4 + (3,))
