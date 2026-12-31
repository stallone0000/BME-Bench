import numpy as np
import torch
from models import reconstruct
from phantom_gen import generate_exam
from sampler import SpacedSampler
from prior import Score
from general import CineInterpolator
from grade import score_exam

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
torch.manual_seed(0)
_, q, k, shots, sigma = generate_exam(15, 1)
count = [0, 0]
levels = []
orig = SpacedSampler.ddim_sample_iter
model = Score.forward
hook = CineInterpolator.forward


def step(*args, **kwargs):
    count[0] += 1
    return orig(*args, **kwargs)


def net(*args, **kwargs):
    count[1] += len(args[1])
    return model(*args, **kwargs)


def interpolation(self, x, y, level):
    levels.append(x.clone())
    return hook(self, x, y, level)


SpacedSampler.ddim_sample_iter = step
Score.forward = net
CineInterpolator.forward = interpolation
p = reconstruct(k, shots, sigma)
assert count == [8, 672]
assert torch.equal(levels[1][:, 0, 1::2].transpose(0, 1), p[2::4])
assert torch.equal(levels[0][:, 0].transpose(0, 1), p[:-1:4])
print(
    "per-exam reverse batches and evaluated images including 288 terminal queries",
    count,
)
print("decoded level-zero images consumed exactly by level one")
p = p.numpy()


def l2(x):
    return np.linalg.norm(x.ravel()) / np.sqrt(x.size)


e = p.astype(np.float64) - q
a, m = [], []
for i in range(len(e)):
    (m if i % 4 else a).append(i)
dx = e[m, :, :, 1:] - e[m, :, :, :-1]
dy = e[m, :, 1:, :] - e[m, :, :-1, :]
time = np.diff(np.concatenate([e, e[:, :1]], axis=1), axis=1)


def b(u):
    return np.interp(u[m], [0.31, 0.44], [0.0, 1.0])


d = b(p) - b(q)
areas = [
    3.24 * np.sum(d[:, :, i : i + 32, j : j + 32], (-2, -1))
    for i in (0, 32)
    for j in (0, 32)
]
observed = [
    l2(e[a]),
    l2(e[m]),
    l2(np.r_[dx.ravel(), dy.ravel()]),
    l2(time),
    l2(d),
    l2(np.stack(areas)),
]
np.testing.assert_allclose(
    observed, list(score_exam(p, q).values()), rtol=1e-13, atol=1e-13
)
print("six independently reduced scores match", observed)
