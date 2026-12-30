from pathlib import Path
import numpy as np
import torch
from train_utils.model_handler import FusionGenerator
from train_utils.data_loader import FusionDataset


def load():
    net = FusionGenerator()
    with Path(__file__).with_name('weights.bin').open('rb') as file:
        for v in net.state_dict().values():
            a = np.fromfile(file, dtype=v.numpy().dtype, count=v.numel())
            v.copy_(torch.from_numpy(a.reshape(v.shape)))
        assert not file.read(1)
    return net.eval()


@torch.no_grad()
def decode(net, event, rgb):
    ds = FusionDataset(event, rgb)
    e, r = (torch.stack(s) for s in zip(*ds))
    chunks = net(e, r).squeeze(1).numpy()
    w = .01 + np.hanning(ds.event_chunk_length)
    num, den = np.zeros_like(event), np.zeros_like(event)
    for i, wave in enumerate(chunks):
        p = slice(i*ds.stride, i*ds.stride+len(w))
        num[p] += w*wave
        den[p] += w
    out = num/den
    return (out-out.mean())/out.std()
