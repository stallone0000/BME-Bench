import sys, random, os, struct
import numpy as np
import cv2, torch

sys.path.insert(0, os.getcwd())
cv2.setNumThreads(1)
torch.set_num_threads(1)
torch.manual_seed(0)
random.seed(0)
np.random.seed(0)

from src.pipeline import calibrate


def read_exact(size):
    buf = sys.stdin.buffer.read(size)
    if len(buf) != size:
        raise EOFError
    return buf


def receive(shape):
    size = 4 * int(np.prod(shape))
    return np.frombuffer(read_exact(size), "f").reshape(shape).copy()


while True:
    hdr = sys.stdin.buffer.read(4)
    if not hdr:
        break
    if len(hdr) != 4:
        raise EOFError
    n_frames = struct.unpack("<i", hdr)[0]
    if n_frames <= 0:
        break
    shape = (n_frames, 80, 96)
    flow, soft = calibrate(
        receive(shape),
        receive(shape),
        receive(shape),
        receive((n_frames, 12, 80, 96)),
    )
    for arr, dims in ((flow, (n_frames - 1, 2, 80, 96)), (soft, shape)):
        if not isinstance(arr, np.ndarray) or arr.shape != dims or arr.dtype != np.float32:
            raise ValueError("invalid array")
        sys.stdout.buffer.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
    sys.stdout.buffer.flush()
