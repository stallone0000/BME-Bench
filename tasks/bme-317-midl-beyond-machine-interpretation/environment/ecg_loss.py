import numpy as np
import torch
import torch.nn.functional as F

def paired_loss(img_embs, txt_all, logit_scale, pos_mask, neg_mask, lambda_neg):
    logits = logit_scale * (img_embs @ txt_all.t())

    # multi-positive i->t
    den_i = torch.logsumexp(logits, dim=1)
    num_i = torch.logsumexp(logits.masked_fill(~pos_mask, -1e9), dim=1)
    valid_i = pos_mask.any(dim=1)
    Li2t = (-(num_i[valid_i] - den_i[valid_i]).mean()) if valid_i.any() else logits.new_tensor(0.0)

    # multi-positive t->i
    logits_T = logits.t()
    pos_T = pos_mask.t()
    den_t = torch.logsumexp(logits_T, dim=1)
    num_t = torch.logsumexp(logits_T.masked_fill(~pos_T, -1e9), dim=1)
    valid_t = pos_T.any(dim=1)
    Lt2i = (-(num_t[valid_t] - den_t[valid_t]).mean()) if valid_t.any() else logits.new_tensor(0.0)

    # explicit owner hard negatives
    Lneg = F.softplus(logits.masked_select(neg_mask)).mean() if neg_mask.any() else logits.new_tensor(0.0)

    lambda_eff = float(lambda_neg)
    loss = Li2t + Lt2i + lambda_eff * Lneg
    return loss


def encode(beats):
    """Return descriptors for the two statement groups, in order."""
    raise NotImplementedError
