import torch
import torch.nn.functional as F

from torch import nn


class GlobalContrastiveLoss(nn.Module):
    def __init__(self, temperature: float = 0.1, alpha: float = 0.5) -> None:
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.cross_entropy = nn.CrossEntropyLoss(reduction='mean')

    def forward(self, z1: torch.Tensor, z2: torch.Tensor):
        z1 = F.normalize(z1, p=2, dim=1)
        z2 = F.normalize(z2, p=2, dim=1)

        logits = torch.matmul(z1, z2.T) / self.temperature
        labels = torch.arange(logits.shape[0]).long().to(logits.device)

        loss_z1 = self.cross_entropy(logits, labels)
        loss_z2 = self.cross_entropy(logits.T, labels)

        return self.alpha * loss_z1 + (1.0 - self.alpha) * loss_z2


class LocalContrastiveLossOut(nn.Module):
    def __init__(
        self,
        T: int = 10,
        temperature: float = 0.1,
        std: float = 0.0,
        alpha: float = 0.5
        ):

        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.std = std

        if std == 0.0:
            pos_prob = torch.eye(T).float()
        else:
            Ts = torch.linspace(0., 1., T)
            # T, T
            dist = Ts[:, None] - Ts[None, :]

            prob_scores = torch.exp(-0.5 * (dist / std) ** 2)
            pos_prob = prob_scores / prob_scores.sum(dim=-1, keepdim=True)

        self.register_buffer('pos_prob', pos_prob)

    def forward(self, z1, z2):
        z1 = F.normalize(z1, p=2, dim=-1) # N, T, D
        z2 = F.normalize(z2, p=2, dim=-1) # N, T, D

        # N, T, T
        scores_12 = torch.einsum('ntd,nkd->ntk', z1, z2) / self.temperature

        # N, T
        pos_scores_12 = (self.pos_prob[None, :, :] * scores_12).sum(-1)
        # N, T
        loss_12 = -pos_scores_12 + torch.logsumexp(scores_12, dim=-1)

        scores_21 = scores_12.transpose(1, 2)
        pos_scores_21 = (self.pos_prob[None, :, :] * scores_21).sum(-1)
        loss_21 = -pos_scores_21 + torch.logsumexp(scores_21, dim=-1)

        loss_12 = loss_12.mean()
        loss_21 = loss_21.mean()

        return self.alpha * loss_12 + (1. - self.alpha) * loss_21


