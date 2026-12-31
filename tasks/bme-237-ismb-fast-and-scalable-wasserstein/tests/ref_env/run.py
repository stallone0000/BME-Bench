"""One synchronous request per aliquot. Binary streams on stdin and stdout."""
import io
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panel.ot import Transport
from panel.geometry import Geometry


def serve(src, dst):
    model = None
    while True:
        header = src.read(8)
        if not header:
            return
        size, = struct.unpack('<Q', header)
        with np.load(io.BytesIO(src.read(size)), allow_pickle=False) as f:
            data = dict(f)
        if int(data['epoch']) == 0:
            if not issubclass(Transport, Geometry):
                raise TypeError('Transport must inherit Geometry')
            model = Transport(data)
        field = model.fit_distance_function(data)
        if type(field) is not np.ndarray or field.dtype != np.float64:
            raise TypeError('expected float64 ndarray')
        if field.shape != (len(model.score), 9, model.score.shape[1]):
            raise ValueError('invalid distance field shape')
        dst.write(field.tobytes(order='C'))
        dst.flush()


if __name__ == '__main__':
    serve(sys.stdin.buffer, sys.stdout.buffer)
