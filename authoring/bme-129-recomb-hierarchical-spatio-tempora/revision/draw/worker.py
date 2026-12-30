import os
import sys
import torch as t
import numpy as np

t.set_num_threads(1)
t.manual_seed(183)
sys.path.insert(0,'/workspace')
import models
import patch_embed

def unchanged(current, saved):
    if current.keys()!=saved.keys():
        raise ValueError('record keys changed')
    for key,x in saved.items():
        t.testing.assert_close(current[key],x,equal_nan=True,rtol=0,atol=0)

def checked(x, shape):
    if not isinstance(x,t.Tensor) or x.device.type!='cpu' or x.dtype!=t.double or tuple(x.shape)!=shape:
        raise ValueError('output type or dimensions')
    return x.detach().clone()

def evaluate():
    record = t.load('input.pt',weights_only=True)
    saved = t.load('input.pt',weights_only=True)
    p,n = record['mean'].shape
    w = record['width']
    model = models.Encoder().eval()
    pair = model.reconstruct(record)
    if not isinstance(pair,(tuple,list)) or len(pair)!=2:
        raise ValueError('expected pair')
    unchanged(record,saved)
    b = checked(pair[0],(p,n,n))
    h = checked(pair[1],(p-w+1,))
    outputs = [b,h]
    for d in (2,w):
        blocks = b.clone()
        window = patch_embed.windows(blocks,record['mean'],record['sd'],d)
        outputs.append(checked(window,(p-d+1,n,n)))
        unchanged(record,saved)
        t.testing.assert_close(blocks,b,rtol=0,atol=0)
    if t.get_num_threads()!=1:
        raise ValueError('thread budget')
    with open('answer.bin','xb') as stream:
        for x in outputs:
            stream.write(x.numpy().tobytes())

# Only imports are shared. Each fork sees a single input.
for line in sys.stdin:
    pid = os.fork()
    if pid==0:
        try:
            os.chdir(line.strip())
            evaluate()
        except BaseException:
            import traceback
            traceback.print_exc()
            os._exit(1)
        os._exit(0)
    if os.waitpid(pid,0)[1]:
        sys.exit(1)
    print('done',file=sys.stderr,flush=True)
    os.write(int(sys.argv[1]),b'1')
