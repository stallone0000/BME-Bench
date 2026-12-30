import os
import sys
import numpy as np
import torch
import torch.nn as nn

reader = sys.stdin.buffer
reply = sys.stdout.buffer
sys.stdout = sys.stderr
spatial = sys.argv[1] == 'spatial'
source = reader.read(int(reader.readline()))
torch.set_num_threads(1)
torch.manual_seed(891)
np.random.seed(891)
def audit(event,args):
    if event == 'open':
        path,_,flags = args
        if isinstance(path,int) or flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC):
            raise PermissionError
        if not os.path.realpath(path).startswith(('/usr/','/lib/','/opt/','/etc/','/dev/')):
            raise PermissionError
    if event.startswith(('socket.', 'subprocess.', 'os.system','os.exec','os.fork','os.spawn')):
        raise PermissionError
sys.addaudithook(audit)
import types
module = types.ModuleType(sys.argv[1])
sys.modules[module.__name__] = module
exec(compile(source,module.__name__+'.py','exec'),module.__dict__)
shape = (8,8,8) if spatial else (4,)
out = (8,8) if spatial else (2,)
size = int(np.prod(shape))*8
with torch.no_grad():
    for _ in range(48):
        cls = module.SpatialAttentionHead if spatial else module.PulseTracker
        model = cls(8 if spatial else 4).eval()
        if not isinstance(model,nn.Module):
            raise TypeError
        for i in range(840):
            frame = np.frombuffer(reader.read(size),np.float64).reshape(shape).copy()
            value = np.asarray(model(frame))
            if value.shape != out or value.dtype.kind not in 'iuf':
                raise ValueError('invalid shape or dtype')
            reply.write(value.astype(np.float64).tobytes())
            reply.flush()
