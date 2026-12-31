"""Single-beat CPU inference. Public interface is reconstruct(A, y, reference, points)."""
import sys
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits

torch.set_num_threads(1)
threadpool_limits(limits=1)
from model_utils import DFBlock, condition
from models import Denoiser


def check(x, shape):
    if not isinstance(x, np.ndarray) or x.dtype != np.float64 or x.shape != shape or not np.isfinite(x).all():
        raise ValueError('expected finite float64 array of shape ' + str(shape))
    return x


@torch.no_grad()
def reconstruct(A, y, reference, points):
    torch.set_default_dtype(torch.float64)
    device = 'cpu'
    model = Denoiser().eval()
    test_torso = check(condition(A.copy(), y.copy(), reference.copy(), points.copy()), y.shape)
    test_torso = torch.tensor(test_torso.copy().T)
    forward_model_A = torch.tensor(A)
    reg_params = torch.tensor([2.e-6])
    z = DFBlock(forward_model_A, reg_params[0], test_torso.T,
                torch.zeros_like(torch.tensor(reference)), device, True).T
    for reg_param in reg_params:
        heart_hat = DFBlock(forward_model_A, reg_param, test_torso.T, z.squeeze().T, device, True)
        z = model(heart_hat.T.unsqueeze(axis=1), A.copy(), reference.copy(), points.copy())
    prior = check(z[:, 0].T.numpy(), reference.shape)
    result = DFBlock(forward_model_A, torch.tensor(7.e-4), test_torso.T,
                     torch.tensor(prior), device, True).numpy()
    return check(result - result.mean(0), reference.shape)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    for line in sys.stdin:
        folder = root / str(int(line))
        inputs = [np.load(folder / (k+'.npy'), allow_pickle=False)
                  for k in ('A', 'y', 'reference', 'points')]
        np.save(folder / 'out.npy', reconstruct(*inputs), allow_pickle=False)
        print('done', flush=True)
