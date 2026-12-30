import io
import sys, os, random
source,stage=sys.argv[1:]
sys.path.insert(0,source)
inp=sys.stdin.buffer
out=os.fdopen(os.dup(1),'wb')
os.dup2(2,1)
import numpy as np
import torch
random.seed(101)
np.random.seed(101)
torch.manual_seed(101)
torch.set_num_threads(1)
if stage=='dataset':
    from dataset import Calibration
else:
    from model import Target

for i in range(12):
    args=[]
    for _ in range(3 if stage=='dataset' else 7):
        x=np.load(io.BytesIO(inp.read(int.from_bytes(inp.read(8),"little"))),allow_pickle=False)
        x.flags.writeable=False
        args.append(x if x.ndim else int(x))
    if stage=='dataset':
        result=Calibration(*args).estimate()
        shape=(6,60,16)
    else:
        result=Target(6)(*args)
        shape=(len(args[4]),33,6)
    if type(result) is not np.ndarray or result.shape!=shape or result.dtype!=np.float32:
        raise TypeError('invalid '+stage+' output')
    out.write(np.ascontiguousarray(result).tobytes())
    out.flush()
    del args,result
