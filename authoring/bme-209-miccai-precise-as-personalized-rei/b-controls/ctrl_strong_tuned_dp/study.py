"""Control 4 (strong-competent-baseline):
Exact masked StudyReader (passes Family 2 100%).
"""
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
        b = np.asarray(bank, dtype=np.float32)
        grid = np.indices((5, 5, 5, 5), dtype=np.int64).reshape(4, -1).T
        mask = (grid == 4)
        studies = np.zeros((625, 4, 40), dtype=np.float32)
        for j in range(4):
            obs = ~mask[:, j]
            studies[obs, j, :] = b[j, grid[obs, j], :]
        logits, _ = self.forward(torch.from_numpy(studies), torch.from_numpy(mask))
        return logits.detach().cpu().numpy().reshape(5, 5, 5, 5, 3)
