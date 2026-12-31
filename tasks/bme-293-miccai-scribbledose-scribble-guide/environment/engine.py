import numpy as np
from scipy.ndimage import gaussian_filter
import torch
import torch.nn.functional as F
from prototype import PrototypeHead3D, encode, refine
from boundary import extract_prob_boundary, extract_supervoxel_boundary, gaussian_blur_3d
from guidance import Guidance, decode

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)


def check(a, shape, bound, low=None):
    if (type(a) is not np.ndarray or a.shape != shape or a.dtype != np.float32
            or not np.isfinite(a).all() or a.max() > bound
            or a.min() < (-bound if low is None else low)):
        raise ValueError(f"Invalid array, expected float32 {shape} in range")
    return torch.from_numpy(a.copy())[None]


def spread(a, spacing, width):
    return gaussian_filter(a, width / np.array(spacing), mode='constant', truncate=3.0)


@torch.no_grad()
def predict(ct, marks, spacing, cells):
    torch.manual_seed(0)
    np.random.seed(0)
    shape = ct.shape
    small = tuple(n//2 for n in shape)
    mask = torch.tensor(marks)
    sv = extract_supervoxel_boundary(torch.tensor(cells[None]))
    prior = gaussian_blur_3d(sv, 3, 0.8)[0, 0].numpy()
    x = encode(ct.copy(), marks.copy(), spacing, prior.copy())
    c = x.shape[0]
    if not 2 <= c <= 32:
        raise ValueError("Feature count")
    head = PrototypeHead3D(c, temperature=0.25)
    head.proj.weight.copy_(torch.eye(c).reshape(c,c,1,1,1))
    head.proj.bias.zero_()
    coarse, _ = head(check(x, (c,*shape), 100), *[mask[None] == k for k in (1,2,3)])
    edge = extract_prob_boundary(coarse)[0,0].numpy()
    delta = refine(ct.copy(), marks.copy(), spacing, prior, coarse[0].numpy().copy(), edge)
    final = coarse + check(delta, (3,*shape), 4)
    probs = final.softmax(1)[0].numpy()
    fine, wide = decode(ct.copy(), marks.copy(), spacing, probs.copy())
    h = [check(a, s, 1, 0)[:,None] for a,s in [(fine,shape),(wide,small)]]
    f, w = Guidance()(final, h)
    w = F.interpolate(w, size=shape, mode='trilinear', align_corners=True)
    dose = 0.52*spread(f[0,0].numpy(), spacing, 1.85) + 0.45*spread(w[0,0].numpy(), spacing, 3.6)
    return probs, dose
