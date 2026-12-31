import sys
from types import SimpleNamespace
import numpy as np
import torch
sys.path.insert(0,sys.argv[1])
from models.ERPFeatures import Model

output = sys.stdout.buffer
sys.stdout = sys.stderr
torch.set_num_threads(1)
torch.manual_seed(1)
np.random.seed(1)
model = Model(SimpleNamespace(task_name="paired",seq_len=200,pred_len=0,sampling_rate=200))
for _ in range(int(sys.argv[2])):
    gap = int(sys.stdin.buffer.readline())
    def receive(n):
        return np.frombuffer(sys.stdin.buffer.read(n*8),dtype='<f8').copy()
    def batch(n,t):
        return receive(n*t*8).reshape(n,t,8)
    x,rest,atlas = batch(144,200+gap),batch(144,200+gap),batch(448,200)
    labels = receive(448).astype(np.int64)
    y,p = model((x,gap,rest,atlas,labels),None,None,None)
    if not isinstance(p,np.ndarray) or p.shape != (144,2) or p.dtype.kind != 'f':
        raise ValueError('expected floating probabilities')
    for a in (y,p):
        output.write(a.astype('<f8',copy=False).tobytes())
    output.flush()
