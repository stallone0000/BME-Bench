import sys, pickle, resource, hashlib, types
from pathlib import Path
import numpy as np
import torch

torch.manual_seed(0)
torch.set_num_threads(1)
np.random.seed(0)
root=Path.cwd()
hashes={
 'box_ops':'024139d767b6fedf88b4e90c1a1978fa9385c81160b0eb3dd9d597c99063b34d',
 'decoder':'f979edfd9724b754609b761118cbb9fa512963388643a24ebadc9a6f5a77e86b',
 'evaluation_hook':'d33a4f7a49a2364b1c9eca911e25ba8a4cd45bcd5d95f679278a834bd461b637'}
marker=b'# === EDIT BELOW ===\n'
fixed={}
for name,digest in hashes.items():
    src=Path('/workspace',name+'.py').read_bytes()
    prefix,sep,body=src.partition(marker) if name!='box_ops' else (src,b'',b'')
    if hashlib.sha256(prefix+sep).hexdigest()!=digest:
        raise ValueError('protected code changed')
    mod=sys.modules[name]=types.ModuleType(name)
    mod.__file__=str(root/(name+'.py'))
    (root/(name+'.py')).write_bytes(src)
    exec(compile(prefix+sep,mod.__file__,'exec'),vars(mod))
    fixed[mod]={k:v for k,v in vars(mod).items() if not k.startswith('__')}
    exec(compile(b'\n'*prefix.count(b'\n')+b'\n'+body,mod.__file__,'exec'),vars(mod))
import decoder as dec, evaluation_hook as hook

def verify():
    for mod,items in fixed.items():
        if any(vars(mod).get(k) is not v for k,v in items.items()):
            raise ValueError('protected binding replaced')
verify()
methods=dict(vars(dec.Decoder))
calls=[0,0,0]
def guard(fn,i):
    def invoke(*args):
        calls[i]+=1
        def arrays(a):
            if isinstance(a,np.ndarray): yield a
            elif isinstance(a,(list,tuple)):
                for x in a: yield from arrays(x)
        before=[x.copy() for x in arrays(args)]
        result=fn(*args)
        after=list(arrays(args))
        if len(before)!=len(after) or any(not np.array_equal(x,y) for x,y in zip(before,after)):
            raise ValueError('input mutation')
        if result is not None and np.iscomplexobj(result): raise ValueError('complex')
        return result
    return invoke
dec.refine=guard(dec.refine,0)
hook.associate=guard(hook.associate,1)
hook.finish=guard(hook.finish,2)
model=dec.Decoder().eval()
with open('inputs','rb') as data:
    for j in range(96):
        frames,spacing,blur=pickle.load(data)
        calls[:]=[0]*3
        result=hook._track_volume_single_direction(model,frames,spacing,blur)
        verify()
        if calls[:2]!=[18,18] or (len(result) and not calls[2]) or any(getattr(dec.Decoder,k,None) is not v for k,v in methods.items() if k in ('forward','layer','pred_box')):
            raise ValueError('inference bypass')
        np.save(str(j),result,allow_pickle=False)
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>=3*1024**2:
            raise MemoryError()
