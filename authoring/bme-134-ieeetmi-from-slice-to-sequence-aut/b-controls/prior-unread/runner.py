import hashlib, sys, types, random, pickle, json
from pathlib import Path
import numpy as np
import torch

torch.set_num_threads(1)
torch.manual_seed(0)
random.seed(0)
np.random.seed(0)
marker = b'# === EDIT BELOW ===\n'
def install(name, digest):
    path = Path('/workspace', name+'.py')
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 2**31:
        raise ValueError(name)
    code = path.read_bytes()
    head, delim, body = code.partition(marker)
    if hashlib.sha256(head+delim).hexdigest()!=digest:
        raise ValueError('protected '+name)
    module = sys.modules[name] = types.ModuleType(name)
    exec(compile(head,str(path),'exec'),vars(module))
    fixed = vars(module).copy()
    exec(compile(body,str(path),'exec'),vars(module))
    for k,v in fixed.items():
        if vars(module).get(k) is not v:
            raise ValueError('replaced '+k)
    return module

def checked(fn):
    def call(*args):
        def state(x):
            if isinstance(x,(list,tuple)):
                return tuple(map(state,x))
            if isinstance(x,np.ndarray):
                return x.shape,x.dtype,x.tobytes()
            return x
        before = state(args)
        result = fn(*args)
        if before!=state(args) or np.iscomplexobj(result):
            raise ValueError('invalid callback '+fn.__name__)
        return result
    return call

with open(sys.argv[1],'w') as output:
    install('box_ops','024139d767b6fedf88b4e90c1a1978fa9385c81160b0eb3dd9d597c99063b34d')
    dec = install('decoder','f979edfd9724b754609b761118cbb9fa512963388643a24ebadc9a6f5a77e86b')
    ev = install('evaluation_hook','d33a4f7a49a2364b1c9eca911e25ba8a4cd45bcd5d95f679278a834bd461b637')
    dec.refine = checked(dec.refine)
    ev.associate = checked(ev.associate)
    ev.finish = checked(ev.finish)
    model = dec.Decoder().eval()
    for _ in range(96):
        inputs = pickle.load(sys.stdin.buffer)
        rows = ev._track_volume_single_direction(model,*inputs)
        print(json.dumps(rows.tolist(),allow_nan=False),file=output,flush=True)
