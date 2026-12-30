import numpy as np
import torch
from dataset.replay import ReplaySampler
from dataset.snapshot import ReplayBank
from models.replay import ReplayEncoder
from models import AutoregressiveDecoder, ConditionLinearDiscriminator

def check():
    torch.manual_seed(11)
    net = ReplayEncoder(1, 3, 6, 10).double().eval()
    decoder = AutoregressiveDecoder(20, 6).double().eval()
    critic = ConditionLinearDiscriminator(3, 1, 20, 12).double().eval()
    e = np.eye(3, dtype=float) + 0.1
    ids = np.asarray(ReplaySampler.sources(e, 0, 2))
    assert ids.shape == (2,)
    d = torch.arange(1, 3).repeat_interleave(8)
    y = (torch.arange(16) % 4 == 0).double()
    demo = torch.randn(16, 3, dtype=torch.double)
    x = torch.randn(16, 24, 6, dtype=torch.double)
    out = net.responses(decoder, critic, demo, x, y, d)
    assert [v.shape for v in out] == [(16, 18), (16, 22), (16, 18), (16, 12)]
    bank = ReplayBank(out, (net, decoder, critic), demo, x)
    w = ReplaySampler.compress(bank, d.numpy(), y.numpy())
    assert w.shape in [(16,), (4, 16)] and np.isfinite(w).all()
    print('Replay interface OK')

if __name__ == '__main__':
    check()
