import sys
import os
import numpy as np

sys.path.insert(0, os.getcwd())
from engine import Engine
from Model import Encoder_Model
from core import Decoder
if not issubclass(Encoder_Model, Decoder):
    raise TypeError("expected spectral model subclass")
from interface import pack
from threadpoolctl import threadpool_limits
import torch
torch.set_num_threads(1)
threadpool_limits(1, user_api="blas")

stream = sys.stdout.buffer
sys.stdout = sys.stderr
while True:
    header = sys.stdin.buffer.read(4)
    if not header:
        break
    n = int.from_bytes(header,'little')
    def read(cols):
        buf = sys.stdin.buffer.read(8*n*cols)
        return np.frombuffer(buf, '<f8').copy().reshape(n, cols)
    result = Engine().predict_ensembles(read(114), read(2), read(1).ravel(), read(1).ravel())
    out = pack(result, n)
    stream.write(bytes([len(out)]))
    stream.write(out.tobytes())
    stream.flush()
