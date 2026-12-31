import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================
#                Prototype Head
# =====================================================

class PrototypeHead3D(nn.Module):

    def __init__(self, in_channels, num_classes=3, temperature=0.1):
        super().__init__()
        self.temperature = temperature
        self.num_classes = num_classes
        self.proj = nn.Conv3d(in_channels, in_channels, 1)

    def forward(self, feat, ptv_s, oar_s, bg_s):

        B, C, D, H, W = feat.shape

        feat = self.proj(feat)
        feat = F.normalize(feat, dim=1)

        masks = [
            (ptv_s > 0),
            (oar_s > 0),
            (bg_s > 0)
        ]

        prototypes = []

        for mask in masks:
            if mask.sum() > 0:
                proto = feat.permute(0,2,3,4,1)[mask].mean(dim=0)
            else:
                proto = torch.zeros(C, device=feat.device)

            proto = F.normalize(proto, dim=0)
            prototypes.append(proto)

        prototypes = torch.stack(prototypes, dim=0)  # [3,C]

        feat_flat = feat.view(B, C, -1)
        logits = torch.einsum("kc,bcn->bkn", prototypes, feat_flat)
        logits = logits.view(B, self.num_classes, D, H, W)

        return logits / self.temperature, prototypes

# Editable extension
def encode(ct, marks, spacing, boundary):
    raise NotImplementedError("Supply volumetric features")


def refine(ct, marks, spacing, boundary, logits, edge):
    raise NotImplementedError("Supply logit corrections")
