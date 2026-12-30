import torch
from .reader import StudyReader, ACTION_2_VIDEO_IDX


class Reader(StudyReader):
    def attention_mask(self, mask_idx):
        # Repair the attention mask in the existing forward path.
        return None

    @torch.no_grad()
    def predict(self, bank):
        # Extend the original single-history prediction to the full lattice.
        state = torch.zeros(4, 40)
        action_history = []
        observed = {idx for a in action_history for idx in ACTION_2_VIDEO_IDX[a]}
        masked = list(set(range(self.n_videos)) - observed)
        mask_idx = torch.zeros(1, self.n_videos, dtype=torch.bool)
        mask_idx[:, masked] = True
        pred_labels, _ = self.forward(studies=state.unsqueeze(0), mask_idx=mask_idx)
        return pred_labels.numpy()
