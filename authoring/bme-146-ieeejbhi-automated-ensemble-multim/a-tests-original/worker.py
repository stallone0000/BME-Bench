import io
import sys
import contextlib
import numpy as np
import torch

sys.path.insert(0,'/workspace')
torch.set_num_threads(1)
torch.manual_seed(42)
with contextlib.redirect_stdout(sys.stderr):
    from src.review import restore, review

while header := sys.stdin.buffer.readline():
    payload = sys.stdin.buffer.read(int(header))
    with contextlib.redirect_stdout(sys.stderr), np.load(io.BytesIO(payload),allow_pickle=False) as data:
        panel = restore({key:data[key] for key in data.files if '.' in key})
        reply = review(panel,data['v'],data['y'],torch.from_numpy(data['x']),
                       torch.from_numpy(data['t']),data['r'],data['m'],data['k'].item())
        stream = io.BytesIO()
        for a in reply:
            if type(a) is not np.ndarray or a.dtype != np.float64:
                raise ValueError('return float64 arrays')
            np.save(stream,a,allow_pickle=False)
    sys.stdout.buffer.write(str(stream.tell()).encode()+b'\n'+stream.getvalue())
    sys.stdout.buffer.flush()
