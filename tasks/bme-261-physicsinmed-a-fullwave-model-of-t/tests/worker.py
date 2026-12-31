"""Run just the public entry point. Never load truth in this process."""
import sys
from pathlib import Path
import numpy as np
import scipy.linalg
from threadpoolctl import threadpool_limits

# Avoid platform-specific instability in small threaded factorizations.
threadpool_limits(limits=1, user_api="blas")


def main():
    folder = Path.cwd()
    scope = dict(__name__="relaxation_parameters")
    exec((folder/'module.py').read_text(), scope)
    reconstruct = scope['reconstruct']
    exec((folder/'extension.py').read_text(), scope)
    for index in range(12):
        result = []
        with np.load(folder/f'scan{index}.npz', allow_pickle=False) as batch:
            rows, hz, paths, data, sigma = (batch[name] for name in batch.files)
        for args in zip(rows, hz, paths, data, sigma, strict=True):
            u = reconstruct(*args)
            if type(u) is not np.ndarray or u.dtype != np.float64 or u.shape != (144,2):
                raise TypeError("expected a float64 array of shape (144,2)")
            result.append(u.copy())
        np.stack(result).tofile(folder/'out'/str(index))


if __name__ == '__main__':
    main()
