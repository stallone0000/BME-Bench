"""Submission process. Only previously released data crosses into this process."""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from models.engine import inputs
from models.self_attention import SelfAttention
from models.model import Model

torch.set_num_threads(2)
pipe = sys.stdout.buffer
source = sys.stdin.buffer
original = SelfAttention.__init__
constructed = False


def track(self, *a, **kw):
    global constructed
    original(self, *a, **kw)
    constructed = True


def snapshot(data):
    return {k:(v.shape,v.dtype,v.tobytes()) for k,v in data.items()}


def freeze(data):
    for field in data.values():
        field.setflags(write=False)
    return data


SelfAttention.__init__ = track
with threadpool_limits(1, user_api='blas'):
    while True:
        item = pickle.load(source)
        if item is None:
            break
        t, state, data, extra = item
        if t == 8:
            constructed = False
            caps = []
            sec = freeze(data)
            fixed = [snapshot(sec)]
            model = Model(sec)
        if extra is not None:
            caps.append(freeze(extra))
            fixed.append(snapshot(extra))
        frame = inputs(sec, t, state, caps.copy())
        raw = model(frame)
        if t in (8,5,1) and fixed != [snapshot(x) for x in (sec,*caps)]:
            raise ValueError('changed section or capture')
        if isinstance(raw, torch.Tensor):
            if raw.device.type != 'cpu' or raw.requires_grad:
                raise ValueError('invalid tensor')
            raw = raw.detach().numpy()
        arr = np.asarray(raw)
        if arr.dtype.kind not in 'fiu' or arr.shape != state.shape:
            raise ValueError('invalid dtype or shape')
        if torch.get_num_threads() > 2:
            raise ValueError('thread limit exceeded')
        pipe.write(bytes([constructed]))
        pipe.write(np.ascontiguousarray(arr,dtype='<f8').tobytes())
        pipe.flush()
