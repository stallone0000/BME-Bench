import hashlib, sys, types, random, resource
from pathlib import Path
import numpy as np
import torch

torch.set_num_threads(1)
torch.manual_seed(0)
np.random.seed(0)
random.seed(0)
root=Path('/workspace')
secure={}
for name,digest in [
 ('box_ops','024139d767b6fedf88b4e90c1a1978fa9385c81160b0eb3dd9d597c99063b34d'),
 ('decoder','f979edfd9724b754609b761118cbb9fa512963388643a24ebadc9a6f5a77e86b'),
 ('evaluation_hook','d33a4f7a49a2364b1c9eca911e25ba8a4cd45bcd5d95f679278a834bd461b637')]:
    path=root/(name+'.py')
    data=path.read_bytes()
    prefix,mark,tail=data.partition(b'# === EDIT BELOW ===\n')
    assert hashlib.sha256(prefix+mark).hexdigest()==digest
    mod=sys.modules[name]=types.ModuleType(name)
    mod.__file__=str(path)
    exec(compile(prefix+mark,str(path),'exec'),vars(mod))
    fixed={k:v for k,v in vars(mod).items() if not k.startswith('__')}
    fixed.update({k:v for k,v in vars(mod).items() if k.startswith('_track')})
    exec(compile(b'\n'*prefix.count(b'\n')+mark+tail,str(path),'exec'),vars(mod))
    assert all(vars(mod)[k] is v for k,v in fixed.items())
    secure[name]=mod

dec,hook=secure['decoder'],secure['evaluation_hook']
driver=hook._track_volume_single_direction
model=dec.Decoder().eval()
calls={}
def checked(fn,key):
    def wrapper(*args):
        calls[key]+=1
        arrays=[]
        for arg in args:
            for x in (arg if isinstance(arg,(tuple,list)) else (arg,)):
                if isinstance(x,np.ndarray): arrays.append((x,x.copy()))
        result=fn(*args)
        assert all(np.array_equal(x,y) for x,y in arrays), 'modified input'
        if result is not None and np.iscomplexobj(result): raise ValueError('complex output')
        return result
    return wrapper
for mod,key in [(dec,'refine'),(hook,'associate'),(hook,'finish')]:
    setattr(mod,key,checked(getattr(mod,key),key))
folder=Path(sys.argv[1])
for i in range(96):
    calls=dict(refine=0,associate=0,finish=0)
    with np.load(folder/f'{i}.npz',allow_pickle=False) as f:
        frames=[(z,f['h%d'%z],f['q%d'%z]) for z in range(18)]
        result=driver(model,frames,tuple(f['spacing'].tolist()),float(f['blur']))
    assert calls['refine']==calls['associate']==18
    assert calls['finish']>=len(set(result[:,0]))
    np.save(folder/f'p{i}.npy',result,allow_pickle=False)
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<3*1024**2
print('peak KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
