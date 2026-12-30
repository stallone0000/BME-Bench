import numpy as np
import torch
from .reader import StudyReader


class Reader(StudyReader):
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
        bank = np.asarray(bank, dtype=np.float32)
        codes = np.stack(
            np.meshgrid(np.arange(5), np.arange(5), np.arange(5), np.arange(5), indexing="ij"),
            axis=-1,
        ).reshape(-1, 4)
        studies = np.zeros((625, 4, 40), dtype=np.float32)
        mask_idx = codes == 4
        for j in range(4):
            present = ~mask_idx[:, j]
            studies[present, j, :] = bank[j, codes[present, j], :]
        logits, _ = self.forward(torch.from_numpy(studies), torch.from_numpy(mask_idx))
        return logits.numpy().reshape(5, 5, 5, 5, 3)
