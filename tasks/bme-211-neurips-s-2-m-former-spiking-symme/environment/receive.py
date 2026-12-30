import sys
from pathlib import Path
import numpy as np
import torch
from circuit import DualBlock

if __name__ == '__main__':
    torch.set_num_threads(2)
    for path in sorted(Path(sys.argv[1]).glob('*.npz')):
        with np.load(path, allow_pickle=False) as archive:
            record = dict(archive)
        decoder = DualBlock()
        mean, healthy, state = decoder.restore(record)
        paths = decoder.propagate(record, mean, state)
        np.save(path.with_suffix(".health.npy"),healthy,allow_pickle=False)
        np.save(path.with_suffix('.npy'), np.concatenate((mean[None],paths)), allow_pickle=False)
