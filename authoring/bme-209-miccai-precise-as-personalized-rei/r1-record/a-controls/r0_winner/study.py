import numpy as np
import torch

from .reader import StudyReader


class Reader(StudyReader):
    def attention_mask(self, mask_idx):
        if mask_idx is None:
            return None

        cls_present = torch.ones_like(mask_idx[:, :1])
        present = torch.cat((cls_present, ~mask_idx), dim=1)
        return ~present[:, None, :, None] | present[:, None, None, :]

    @torch.inference_mode()
    def predict(self, bank):
        self.eval()
        bank = torch.from_numpy(np.array(bank, dtype=np.float32, order="C", copy=True))
        slots = torch.arange(self.n_videos)
        codes = torch.cartesian_prod(*(torch.arange(5),) * self.n_videos)
        missing = codes == 4
        studies = bank[slots, codes].masked_fill(missing[..., None], 0)
        logits, _ = self.forward(studies, missing)
        return logits.reshape((5,) * self.n_videos + (-1,)).numpy()
