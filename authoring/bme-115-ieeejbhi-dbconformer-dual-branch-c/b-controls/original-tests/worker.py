"""Run the submission without importing it into the scoring process."""
import sys
from pathlib import Path

import numpy as np
import torch

root = Path('/workspace')
sys.path.append(str(root))
torch.manual_seed(17)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
import alignment
from decoder import Monitor
from blocks import Backbone


def check(flag, reason):
    if not flag:
        raise ValueError(reason)


def read(shape, dtype):
    n = int(np.prod(shape))*np.dtype(dtype).itemsize
    return np.frombuffer(sys.stdin.buffer.read(n), dtype=dtype).reshape(shape).copy()


def main():
    model = Monitor().load_calibration(root/'calibration.bin')
    check(isinstance(model, Backbone), "missing backbone")
    trace = []
    for name in ('embedding', 'channel_embedding', 'temporal_transformer',
                 'spatial_transformer', 'spatial_attn_pool', 'classifier'):
        getattr(model, name).register_forward_hook(
            lambda m, inp, out, key=name: trace.append(key))
    update = alignment.EA_online
    def observe(*a, **kw):
        trace.append('update')
        return update(*a, **kw)
    alignment.EA_online = observe
    while True:
        flag = sys.stdin.buffer.read(1)
        if not flag:
            return
        if flag == b'S':
            stream = alignment.Stream()
        packet = {key: read(shape, '?' if key=='valid' else '<f8')
                  for key, shape in [('y',(20,1024)), ('valid',(20,1024)),
                                     ('modes',(20,8)), ('pilot',(1024,)),
                                     ('aux',(2,1024)), ('basis',(9,1024)), ('sigma',(20,1))]}
        trace.clear()
        fields = stream.step(packet)
        check(isinstance(fields, tuple) and len(fields)==3, "step return")
        check(all(type(a) is np.ndarray and a.shape==(20,1024) and a.dtype==np.float64
                  for a in fields), "field layout")
        z = torch.tensor(fields[2].copy(), dtype=torch.float32)[None,None]
        with torch.inference_mode():
            answer = model(z)
        expected = ('embedding','channel_embedding','temporal_transformer',
                    'spatial_transformer','spatial_attn_pool','classifier','update')
        check(sorted(trace)==sorted(expected), "missing/repeated module")
        check(isinstance(answer, tuple) and len(answer)==3, "monitor return")
        parts = [a.tobytes() for a in fields]
        for v, shape in zip(answer, ((1,8,40),(1,20),(1,2))):
            check(isinstance(v,torch.Tensor) and v.dtype==torch.float32 and v.shape==shape,
                  "telemetry layout")
            parts.append(v.cpu().numpy().astype('<f8').tobytes())
        sys.stdout.buffer.write(b''.join(parts))
        sys.stdout.buffer.flush()


if __name__ == '__main__':
    main()
