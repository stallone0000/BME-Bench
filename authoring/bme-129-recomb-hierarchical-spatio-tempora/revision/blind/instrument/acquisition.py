import torch


def scanner(clean, mixing, nuisance):
    cov = mixing @ clean @ mixing.mT + nuisance
    inv = cov.diagonal(dim1=-1, dim2=-2).rsqrt()
    return cov * inv[:, :, None] * inv[:, None, :]
