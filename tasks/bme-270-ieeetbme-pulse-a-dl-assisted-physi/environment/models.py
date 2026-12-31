import torch
from torch import nn
import numpy as np


def normalize_by_axis(batch,dim=-1):
    if dim != None:
        minimums,_ = torch.min(batch,dim=dim,keepdim=True)
        maximums,_ = torch.max(batch,dim=dim,keepdim=True)
        peak2peaks = maximums - minimums
    else:
        minimums = torch.min(batch)
        maximums = torch.max(batch)
        peak2peaks = maximums - minimums


    onezero_batch = (batch-minimums)/peak2peaks

    nan_mask = torch.isnan(onezero_batch)

    onezero_batch = torch.where(nan_mask, torch.tensor(0.0).to(onezero_batch.device), onezero_batch)

    return onezero_batch, peak2peaks, minimums

def denormalize(onezero_batch,peak2peaks, minimums):
    return onezero_batch * peak2peaks + minimums


class Denoiser(nn.Module):
    def forward(self, inputs, A, reference, points):
        inputs, peak2peaks, minimums = normalize_by_axis(inputs, dim=None)
        output = self.restore(inputs[:, 0].T.numpy(), float(peak2peaks),
                              float(minimums), A, reference, points)
        output = denormalize(torch.as_tensor(output), peak2peaks, minimums)
        return output.T.unsqueeze(1)

    # Extension boundary
    def restore(self, u, span, low, A, reference, points):
        """Return an epicardial estimate in the same affine scale as u."""
        return u.copy()
