"""Transfer measurements only. Read back real-valued arrays of fixed dimensions."""
import sys
import io
import struct
import numpy as np

wire = sys.stdout.buffer
sys.stdout = sys.stderr
sys.path.append('/workspace')
import reader
import loader


def submit(x, shape, lower, upper):
    if not isinstance(x, np.ndarray) or x.shape != shape or x.dtype.kind != 'f':
        raise ValueError('invalid return type or shape')
    x = np.asarray(x,dtype='<f8',order='C')
    if not (np.isfinite(x).all() and (x>=lower).all() and (x<=upper).all()):
        raise ValueError('outside instrument range')
    wire.write(x.tobytes())
    wire.flush()
    return x.copy()


model = reader.calibrated()
stream = sys.stdin.buffer
while True:
    prefix = stream.read(4)
    if not prefix:
        break
    size, = struct.unpack('<I',prefix)
    with np.load(io.BytesIO(stream.read(size)),allow_pickle=False) as payload:
        example = dict(payload)
    restored = submit(loader.restore(example),(160,4),-3.,3.)
    head = np.frombuffer(stream.read(160*8),dtype='<f8').copy()
    submit(model.rate(restored,head),(120,),40.,200.)
