import sys
import numpy as np
from data_load import Dose_Data
from model_load import Encoder


def extract(batch):
    for data in batch.values():
        data.flags.writeable = False
    images = Dose_Data(**batch)
    x = images.recover()
    if not isinstance(x, np.ndarray) or x.ndim != 2 or x.shape[0] != len(images):
        raise ValueError("descriptor shape")
    if x.dtype.kind not in "fiu":
        raise ValueError("real descriptors required")
    if not 1 <= x.shape[1] <= 64 or not np.isfinite(x).all():
        raise ValueError("invalid descriptors")
    volume = images.mask.sum(axis=(-2, -1), dtype=np.float64) / 1000
    encoding = Encoder().forward(x, volume)
    if encoding.shape[:2] != (len(images), 6) or encoding.ndim != 3:
        raise ValueError("encoding shape")
    if not isinstance(encoding, np.ndarray) or encoding.dtype.kind not in "fiu":
        raise ValueError("real encoding required")
    if not 1 <= encoding.shape[2] <= 16 or not np.isfinite(encoding).all():
        raise ValueError("invalid encoding")
    return np.asarray(encoding, dtype=np.float64)


if __name__ == "__main__":
    with np.load(sys.argv[1], allow_pickle=False) as data:
        arrays = dict(data)
    n = len(arrays['ct'])
    rows = np.arange(n)
    chunks = np.split(rows,4)
    chunks.append(rows[::17][::-1])
    out = [extract({key:a[ix] for key,a in arrays.items()}) for ix in chunks]
    np.save(sys.argv[2], np.concatenate(out), allow_pickle=False)
