import torch
from torch import nn
import torch.nn.functional as F


class Guidance(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha_raw = torch.tensor(1.5)
        self.beta_raw = torch.tensor(2.0)

    def forward(self, coarse_seg, hidden_states_out):
        prob = torch.softmax(coarse_seg.detach(), dim=1)

        ptv_att = prob[:, 0:1]  # positive attention (dose promotion)
        oar_att = prob[:, 1:2]  # negative attention (dose suppression)


        alpha = F.softplus(self.alpha_raw)
        beta  = F.softplus(self.beta_raw)

        raw_attention = 1.0 + alpha * ptv_att - beta * oar_att
        structure_attention = 2.0 * torch.sigmoid(raw_attention)
        attended_hidden_states = []

        for h in hidden_states_out:
            att_resized = F.interpolate(
                structure_attention,
                size=h.shape[2:],   # match spatial size
                mode='trilinear',
                align_corners=True
            )
            attended_hidden_states.append(h * att_resized)

        return attended_hidden_states


# Editable extension
def decode(ct, marks, spacing, probabilities):
    raise NotImplementedError("Supply both feature scales")
