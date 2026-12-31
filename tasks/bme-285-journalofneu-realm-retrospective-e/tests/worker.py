"""One-way acquisition or readout worker. Only current frames reach step()."""
import sys
import numpy as np

sys.path.insert(0, '/workspace')
from core.encoder import Recovery
from core.probe import Readout
import torch
torch.set_num_threads(2)


def receive(shape):
    raw = sys.stdin.buffer.read(8 * int(np.prod(shape)))
    return np.frombuffer(raw, dtype='<f8').reshape(shape).copy()


def send(out, shape, limit):
    assert isinstance(out, np.ndarray) and out.shape == shape
    assert out.dtype.kind == 'f' and np.isfinite(out).all() and np.max(abs(out)) <= limit
    sys.stdout.buffer.write(out.astype('<f8').tobytes())
    sys.stdout.buffer.flush()


for _ in range(12):
    calibration = receive((8,500,96))
    if sys.argv[1] == 'restore':
        model = Recovery(calibration, 6)
        for _ in range(500):
            send(model.step(receive((6,96))), (6,96), 6.)
    else:
        model = Readout(calibration, receive((8,500,2)), 6)
        for _ in range(500):
            send(model.step(receive((6,96)), receive((6,256))), (6,2), 5.)
