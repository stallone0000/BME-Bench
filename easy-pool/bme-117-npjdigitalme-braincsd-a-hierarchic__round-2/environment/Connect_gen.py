"""Atlas extraction and preliminary connectivity. Replace both legacy methods."""
import torch
import torch.nn as nn
import numpy as np


class Conn_gen(nn.Module):
    def batch_corrcoef(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute Pearson Correlation Coefficient matrices for each batch.

        Args:
            x (torch.Tensor): Input tensor of shape (B, N), where
                              B is batch size and N is the number of features.

        Returns:
            torch.Tensor: A tensor of shape (B, N, N), containing Pearson
                          correlation matrices for each sample in the batch.
        """
        B, N = x.shape

        mean = x.mean(dim=1, keepdim=True)
        x_centered = x - mean

        std = x_centered.std(dim=1, keepdim=True, unbiased=True)
        eps = 1e-8
        x_normalized = x_centered / (std + eps)

        corr = torch.bmm(x_normalized.unsqueeze(-1), x_normalized.unsqueeze(-2))

        return corr

    def coff(self, arr, mask):
           mask_flatten = mask.view(-1)
           arr = arr.view(arr.shape[0],-1)
           mean_region = torch.zeros(arr.shape[0],1)
           for cur_region in range(1,161,1):
               region_indices = (mask_flatten == cur_region)
               nonzero_idx = region_indices.nonzero(as_tuple=True)[0]
               if nonzero_idx.numel() > 0:
                   region_values = arr[:, nonzero_idx]
               else:
                   index = torch.where(mask_flatten== cur_region)
                   range_ = 0.001
                   if len(index) <= 8:
                       index = torch.where((mask_flatten > (cur_region- range_)) & (mask_flatten< (cur_region + range_)))[0]
                       range_ +=0.0001
                   region_values = arr[:,index]

               cur_region_value = torch.mean(region_values, dim=1, keepdim=True)
               mean_region = torch.cat((mean_region, cur_region_value), dim=1)
           mean_region= (mean_region[:,1:])
           batch_corr = self.batch_corrcoef(mean_region)
           return batch_corr

