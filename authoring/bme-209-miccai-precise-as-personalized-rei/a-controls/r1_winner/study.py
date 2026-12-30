import torch

from .reader import StudyReader


class Reader(StudyReader):
    def attention_mask(self, mask_idx):
        if mask_idx is None:
            return None
        cls_present = torch.zeros_like(mask_idx[:, :1])
        missing = torch.cat((cls_present, mask_idx), dim=1)
        return missing[:, None, :, None] | ~missing[:, None, None, :]

    @torch.no_grad()
    def predict(self, bank):
        self.eval()
        clips = torch.as_tensor(bank, dtype=torch.float32)
        slots = torch.arange(4)
        codes = torch.cartesian_prod(*(torch.arange(5) for _ in range(4)))
        missing = codes == 4
        studies = clips[slots, codes].masked_fill(missing[..., None], 0)
        logits, _ = self.forward(studies=studies, mask_idx=missing)
        return logits.reshape(5, 5, 5, 5, 3).numpy()
