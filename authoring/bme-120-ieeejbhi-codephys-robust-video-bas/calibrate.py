from types import SimpleNamespace

import numpy as np
import torch
from pulse import PulseCodec

torch.set_num_threads(1)
torch.manual_seed(835)
torch.use_deterministic_algorithms(True)
args = SimpleNamespace(
    num_rppg=300,
    vq_token_dim=16,
    token_class_num=64,
    enc_hidden_dim=24,
    enc_hidden_inner_dim=32,
    enc_num_layers=2,
    dec_hidden_dim=24,
    dec_hidden_inner_dim=32,
    dec_num_layers=1,
    enc_dropout_ratio=0.0,
    dec_dropout_ratio=0.0,
    fmix_rate=0.0,
)
m = PulseCodec(args)


def batch(n):
    def r():
        return torch.rand(n, 1)

    t = torch.arange(300)[None, :] / 30
    f = 0.72 + 1.92 * r() + 0.17 * torch.sin(t * r() * 2.7 + 6 * r()) + (0.04 * r() - 0.02) * t
    p = 6.283185 * (r() + torch.cumsum(f / 30, 1))
    y = (
        torch.cos(p)
        + (0.08 + 0.38 * r()) * torch.cos(2 * p - 2.1 * r())
        + (0.03 + 0.19 * r()) * torch.cos(3 * p - 3 * r())
        + 0.08 * r() * torch.cos(4 * p - 5 * r())
    )
    y = y * (1 + 0.22 * torch.cos(t * 1.5 + 6 * r()))
    return (y - y.mean(1, True)) / y.std(1, keepdim=True, correction=0)


opt = torch.optim.Adam(m.parameters(), lr=0.003)
with torch.no_grad():
    m.codebook.weight.copy_(m.encoder(batch(3))[:64])
for step in range(2400):
    if step in (1250, 2000):
        opt.param_groups[0]["lr"] *= 0.35
    x = batch(12)
    y, l, q = m(x)
    mse = (x - y).square().mean()
    c = y - y.mean(1, True)
    loss = q + mse + 1 - ((x * c).mean(1) / c.square().mean(1).sqrt()).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step < 900 and step % 40 == 39:
        with torch.no_grad():
            seen = l.argmax(1).bincount(minlength=64) > 0
            m.codebook.weight[~seen] = m.encoder(x)[: (~seen).sum()]
    if step % 200 == 199:
        print(step, mse.item(), q.item(), l.argmax(1).unique().numel(), flush=True)
np.save("calibration.npy", torch.nn.utils.parameters_to_vector(m.parameters()).detach().numpy())
