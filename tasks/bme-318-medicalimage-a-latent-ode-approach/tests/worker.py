import io
import sys
import contextlib
import numpy as np

sys.path.insert(0, '.')
response = sys.stdout.buffer
with contextlib.redirect_stdout(sys.stderr):
    from modules import PosteriorEncoder
    model = PosteriorEncoder()
    while head := sys.stdin.buffer.read(4):
        packet = sys.stdin.buffer.read(int.from_bytes(head, 'little'))
        with np.load(io.BytesIO(packet), allow_pickle=False) as data:
            result = model(dict(data))
        if not isinstance(result, tuple) or len(result) != 2:
            raise TypeError('expected a pair')
        for a, shape in zip(result, ((2, 8, 3), (6, 2))):
            if (not isinstance(a, np.ndarray) or a.shape != shape or
                a.dtype.kind != 'f' or not np.isfinite(a).all()):
                raise ValueError(f'invalid array, expected {shape}')
            response.write(a.astype('<f8').tobytes())
        response.flush()
