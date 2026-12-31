import sys
import pickle
import numpy as np
import torch

stream = sys.stdout.buffer
sys.stdout = sys.stderr
sys.path.insert(0, '/workspace')
from prototype import encode, refine
from guidance import decode

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
with torch.no_grad():
    while True:
        try:
            fn, inputs = pickle.load(sys.stdin.buffer)
        except EOFError:
            break
        if fn == 'encode':
            torch.manual_seed(0)
            np.random.seed(0)
        out = globals()[fn](*inputs)
        if fn == 'decode':
            if not isinstance(out, (tuple,list)) or len(out)!=2:
                raise ValueError('Expected two scales')
        else:
            out = (out,)
        for a in out:
            if type(a) != np.ndarray or a.dtype != np.float32:
                raise ValueError('Expected NumPy float32')
            stream.write((" ".join(map(str,a.shape))+"\n").encode())
            stream.write(a.tobytes())
        stream.flush()
