import torch
import numpy as np


def DFBlock(A, reg_param, y, z, device, use_abs=True):

    eps = 1e-24
    if use_abs:
        A_tilde = torch.cat(
            [A, torch.sqrt(torch.abs(reg_param+eps))*torch.eye(A.shape[1]).to(device)], 0)
        b_tilde = torch.cat(
            [y, torch.sqrt(torch.abs(reg_param+eps))*z.to(device)], 0)
    else:
        A_tilde = torch.cat([A, torch.sqrt((reg_param+eps))
                                * torch.eye(A.shape[1]).to(device)], 0)
        b_tilde = torch.cat([y, torch.sqrt((reg_param+eps))*z.to(device)], 0)
    return torch.linalg.multi_dot([torch.linalg.inv(torch.mm(A_tilde.T, A_tilde)), A_tilde.T, b_tilde]).to(device)


# Extension boundary
def condition(A, y, reference, points):
    """Return a conditioned torso recording on the same channels and clock."""
    return y.copy()
