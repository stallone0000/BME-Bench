"""Batch entry point used for smoke and evaluation."""
import sys
import numpy as np
import torch
from spatial import BackWardSolution
from codec import RVQ
from device import field


def run(p):
    torch.manual_seed(0)
    p['L'] = field(p['query'], p['gain'])
    inverse = BackWardSolution(16, 2, 0.).double().eval()
    z = inverse.recover(p)
    words = RVQ().pack(p, z.copy())
    assert isinstance(z, np.ndarray) and z.dtype == np.float64
    assert z.shape == (16, p['x'].shape[1])
    assert isinstance(words, np.ndarray) and words.dtype == np.int64
    assert words.shape == (16, z.shape[1] // 8, 4)
    return z, words


if __name__ == '__main__':
    for line in sys.stdin:
        a, b = line.split()
        with np.load(a, allow_pickle=False) as data:
            z, words = run(dict(data))
        np.savez(b, z=z, words=words)
        print('done', flush=True)
