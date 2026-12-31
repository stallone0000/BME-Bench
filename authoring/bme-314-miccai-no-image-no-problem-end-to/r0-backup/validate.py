import sys

sys.path[:0] = ["/tests", "/workspace"]
from check import topology
from phantom import generate
import torch, numpy as np
from operators import fft2c_mri, ifft2c_mri, CLIPLoss
from encoder import tokenize

torch.manual_seed(12)
torch.use_deterministic_algorithms(True)
for seed in map(int, sys.argv[1:]):
    cnt = 0
    for i in range(12):
        x, m, k, labels, mag = generate(i, seed)
        mask_count = ((labels == 1) | (labels == 2)).sum()
        if not topology(labels == 1, labels != 0):
            print("reference check failed", seed, i)
        else:
            cnt += 1
        assert torch.max((ifft2c_mri(k).abs() - mag).abs()) < 1e-6
        tok, idx, shape = tokenize(x.cuda(), m.cuda())
        assert torch.equal(
            x.transpose(-1, -2).reshape(40, -1, 32)[
                torch.arange(40)[:, None], idx.cpu()
            ],
            torch.complex(*tok.chunk(2, -1)).cpu(),
        )
    print(seed, cnt, "reference batches validated")
a, b = torch.randn(8, 17), torch.randn(8, 17)
loss, *_ = CLIPLoss(0.1)(a, b)
score = (a / a.norm(dim=1, keepdim=True)) @ (b / b.norm(dim=1, keepdim=True)).T * 10
assert (
    abs(
        loss
        - (0.5 * (score.logsumexp(0) + score.logsumexp(1)) - score.diagonal()).mean()
    )
    < 1e-5
)
print("independent metric check passed")
