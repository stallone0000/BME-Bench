import sys
import numpy as np
from ecg_data import restore, preprocess_ecg_250hz
from ecg_loss import encode


def process(raw, marks):
    cubes = []
    for x, m in zip(raw, marks):
        y = restore(x, preprocess_ecg_250hz(x), m)
        if not isinstance(y, np.ndarray) or y.shape != (len(m), 12, 156) or y.dtype.kind != 'f':
            raise ValueError('Expected floating beat stack (B,12,156)')
        cubes.append(y.astype(np.float64))
    beats = np.stack(cubes)
    frozen = beats.copy()
    features = encode(frozen)
    if not isinstance(features, tuple) or len(features) != 2:
        raise ValueError('Expected two feature arrays')
    for z in features:
        if not isinstance(z, np.ndarray) or z.ndim != 2 or z.shape[0] != len(raw) or not 1 <= z.shape[1] <= 96 or z.dtype.kind != 'f':
            raise ValueError('Invalid descriptors')
    return beats, *(z.astype(np.float64) for z in features)


if __name__ == '__main__':
    source = sys.stdin.buffer
    sink = sys.stdout.buffer
    while (n := source.read(1)):
        count = n[0]
        arrays = process(np.frombuffer(source.read(120000 * count), dtype="<f4").reshape(count,12,2500), np.frombuffer(source.read(80 * count), dtype="<i8").reshape(count,10))
        for array in arrays:
            sink.write(bytes([array.shape[1]]))
            sink.write(np.ascontiguousarray(array).tobytes())
        sink.flush()
