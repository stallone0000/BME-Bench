import sys
import numpy as np
import torch
from pipeline import process

torch.set_num_threads(1)
while True:
    raw = sys.stdin.buffer.read(300000*4)
    if not raw:
        break
    x = np.frombuffer(raw, np.float32)
    y, (m, s) = process(x[:288000].reshape(2,-1), x[288000:])
    sys.stdout.buffer.write(np.concatenate((y,m,s)).astype('<f8').tobytes())
    sys.stdout.buffer.flush()
