"""Offline array interface for a directory of clips."""
import sys
from pathlib import Path
import numpy as np
import torch
from volume import Volume


def reconstruct(packet):
    with torch.no_grad():
        result = Volume(packet['shape'])(packet)
    if not isinstance(result, torch.Tensor) or result.dtype != torch.float64:
        raise TypeError('expected torch.float64')
    result = result.numpy()
    if result.shape != (2, *packet['shape']) or not np.isfinite(result).all():
        raise ValueError('bad reconstruction')
    return result


if __name__ == '__main__':
    torch.set_num_threads(1)
    for path in sorted(Path(sys.argv[1]).glob('*.npz')):
        with np.load(path, allow_pickle=False) as f:
            np.save(Path(sys.argv[2])/path.with_suffix('.npy').name,
                    reconstruct(dict(f)), allow_pickle=False)
