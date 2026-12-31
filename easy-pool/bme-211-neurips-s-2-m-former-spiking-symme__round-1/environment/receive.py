import sys
from pathlib import Path
import numpy as np
import torch
from circuit import DualBlock


def check_array(x, shape):
    if not isinstance(x, np.ndarray) or x.dtype != np.float64 or x.shape != shape:
        raise ValueError(f'Expected float64 array of shape {shape}')


def check_input(record, original):
    if record.keys() != original.keys():
        raise ValueError('Input keys changed')
    for k, x in original.items():
        check_array(record[k], x.shape)
        if not np.array_equal(record[k], x, equal_nan=True):
            raise ValueError(f'Input changed at {k}')


if __name__ == '__main__':
    torch.set_num_threads(2)
    for path in sorted(Path(sys.argv[1]).glob('*.npz')):
        with np.load(path, allow_pickle=False) as archive:
            record = dict(archive)
        original = {k: x.copy() for k, x in record.items()}
        n = len(record['y'])
        decoder = DualBlock()
        mean, healthy, state = decoder.restore(record)
        check_input(record, original)
        check_array(mean, (n, 8))
        check_array(healthy, (n, 64))
        saved = mean.copy(), healthy.copy()
        paths = decoder.propagate(record, mean, state)
        check_input(record, original)
        check_array(paths, (8, n, 8))
        if not np.array_equal(saved[0], mean) or not np.array_equal(saved[1], healthy):
            raise ValueError('Returned estimate changed')
        np.save(path.with_suffix(".health.npy"), healthy, allow_pickle=False)
        np.save(path.with_suffix('.npy'), np.concatenate((mean[None], paths)), allow_pickle=False)
