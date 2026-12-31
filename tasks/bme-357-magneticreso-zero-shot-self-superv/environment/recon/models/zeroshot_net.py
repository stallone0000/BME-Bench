"""Single trainable stage. Inputs are cached image features and acquired samples."""
import torch
import torch.nn as nn
from ..data.data_consistency import conjgrad
from .utils import sens_reduce, sens_expand


class Stage(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = nn.Parameter(torch.zeros(3))
        self.log_lam = nn.Parameter(torch.tensor(-1.7))
        self.cgdc_iter = 5

    def regularizer(self, x):
        return torch.einsum("f,fbchwk->bchwk", self.mix.softmax(0), x)

    def forward(self, kdata, mask, sens_maps, x_n):
        input_x = sens_reduce(kdata, sens_maps)
        lam = self.log_lam.exp()
        x = input_x + lam * self.regularizer(x_n)
        x = conjgrad(x, sens_maps, mask, lam, self.cgdc_iter)
        return x.squeeze(1), sens_expand(x, sens_maps)
