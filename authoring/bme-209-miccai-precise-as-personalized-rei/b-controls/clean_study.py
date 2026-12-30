"""Shared clean Reader repair for controls 3-6."""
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

    @torch.no_grad()
    def predict(self, bank):
        bank_t = torch.as_tensor(bank, dtype=torch.float32)
        grids = np.indices((5, 5, 5, 5)).reshape(4, 625).T
        studies = torch.zeros((625, 4, 40), dtype=torch.float32)
        mask_idx = torch.zeros((625, 4), dtype=torch.bool)
        for slot in range(4):
            codes = grids[:, slot]
            absent = (codes == 4)
            mask_idx[:, slot] = torch.from_numpy(absent)
            present_idx = np.where(~absent)[0]
            studies[present_idx, slot, :] = bank_t[slot, codes[present_idx], :]
        logits, _ = self.forward(studies, mask_idx)
        return logits.numpy().reshape(5, 5, 5, 5, 3)
