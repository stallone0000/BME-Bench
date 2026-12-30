import sys
import hashlib
from pathlib import Path
import numpy as np
import torch

root = Path('/workspace')
def check(ok):
    if not ok:
        raise ValueError('integration or output contract')

for name, digest in [
    ('camera.py','9ab7261f059b443c82f713f94c6c4e3da1a4a3ff245d6d7f1d49c0201335f251'),
    ('MyLoss.py','4c361657d7b16e1694d9adbecf6635d04de4a0bd021248d495059cffa3d6b6ba'),
    ('MoE/Lora.py','81706b066cde579530ff8765fdf775902442db1d1d615563ea97124784580b00')]:
    data = (root/name).read_bytes()
    if '/' in name:
        data = data.split(b'    def recover(',1)[0]
    check(hashlib.sha256(data).hexdigest()==digest)

sys.path.insert(0,str(root))
import camera
import utils
from MoE import Lora
for module,name in [(camera,'camera.py'),(Lora,'MoE/Lora.py'),(utils,'utils.py')]:
    check(Path(module.__file__)==root/name)
for fn in (Lora.MLoraLinear.forward,Lora.LoRALinear.forward,Lora.MLoraLinear.get_query):
    check(fn.__code__.co_filename==Lora.__file__ and fn.__code__.co_firstlineno<121)

seen = []
def trace(frame,event,arg):
    if event=='call':
        code = frame.f_code
        if code in codes:
            seen.append(codes[code])
    if event=='return' and frame.f_code is codes_measure:
        check(isinstance(arg,tuple) and len(arg)==4)

codes_measure = utils.measure.__code__
codes = {camera.run.__code__:'run',Lora.MLoraLinear.get_query.__code__:'query',
         Lora.MLoraLinear.forward.__code__:'bank',Lora.LoRALinear.forward.__code__:'expert',
         Lora.MLoraLinear.recover.__code__:'recover',codes_measure:'measure'}
def hook(module,args,out):
    if isinstance(module,torch.nn.Sequential) and len(module)==4 and isinstance(module[-1],torch.nn.Sigmoid):
        seen.append('gate')
    if isinstance(module,Lora.MLoraLinear):
        check(np.allclose(out.numpy(),obs,rtol=0,atol=1e-14))
        seen.append('calibrated')
torch.nn.modules.module.register_module_forward_hook(hook)
for line in sys.stdin:
    rng = np.random.default_rng(int(line))
    obs,gains,pos,anchors,centers = [np.load(Path(sys.argv[1])/f'{k}.npy',allow_pickle=False) for k in range(5)]
    raw = rng.normal(0,.006,(*obs.shape[:2],6))
    query = rng.normal(size=raw.shape)
    weights = np.array([[.83,.16,.04],[.12,.91,.21],[.07,.14,.79]],np.float32).astype(float)
    raw[:,:,:3] = obs
    for k,w in enumerate(weights):
        x = np.roll(query[:,:,:3], k, axis=2)
        x = (x-x.mean(axis=2,keepdims=True))/np.sqrt(x.var(axis=2,keepdims=True)+1e-5)
        raw[:,:,:3] += 2/(1+np.exp(-x))*w*raw[:,:,3+k,None]
    seen.clear()
    sys.setprofile(trace)
    result = camera.run(raw,query,gains,pos,anchors,centers)
    sys.setprofile(None)
    check(seen[:12]==['run','query','bank']+['gate','expert']*3+['calibrated','recover','measure'])
    check(len(result)==5)
    for k,x in enumerate(result):
        check(isinstance(x,np.ndarray) and x.dtype==np.float64 and x.size<=5400)
        np.save(Path(sys.argv[1])/f'out{k}',np.asarray(x),allow_pickle=False)
    print('done',flush=True)
