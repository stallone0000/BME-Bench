"""Pearson retrieval with period information, constant pressure scale."""

import torch


def match(batch):
    x, cal = batch["observed"], batch["cal"]
    mask = x.isfinite().double()

    def normalize(z):
        return torch.nn.functional.normalize(z - z.mean(1, keepdim=True))

    x = x.nan_to_num()
    x += (1 - mask) * (x.sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp(min=1))
    diff = batch["rr"][:, None] - batch["cal_rr"]
    return (normalize(x) @ normalize(cal).T * 280 - (diff / 0.055) ** 2).softmax(1)
