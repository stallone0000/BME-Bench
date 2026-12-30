import sys, numpy as np, torch
sys.path[:0] = ['/workspace','/tests']
from scenes import scene, SCENES
import bench as api
from pathlib import Path
exec(Path('/tests/grade.py').read_text().split('def monitor')[0])
torch.manual_seed(0)
torch.set_num_threads(1)

front,codec=api.WeightMapGenerator().eval(),api.instrument()
calls={}
def count(name):
    def hook(*_):
        calls[name]=calls.get(name,0)+1
    return hook
for name,module in [('encoder',codec.encoder),('decoder',codec.decoder),('gate',front)]:
    module.register_forward_hook(count(name))
errors=[]
bounds=[]
bank=codec.codebook.weight.detach().double().numpy()
for j in SCENES:
    for i in range(3):
        sample=scene(j,i)
        inputs,g,p=sample
        missing=np.isnan(inputs[0])
        assert (missing.all(axis=(1,2,3))==missing.any(axis=(1,2,3))).all()
        assert inputs[1].sum()==16
        assert np.all(g[inputs[1]]==0) and 0<=g.min() and g.max()<12
        assert abs(p.mean())<1e-10 and abs(p.std()-1)<1e-10
        logits=np.log(np.maximum(g,1e-14)/(12-g))
        gain=api.read_map(front,logits,inputs[1])
        row=score(api,front,codec,bank,sample,np.r_[logits.ravel(),gain.ravel(),p].tobytes())
        e,h=row[:5],row[5:]
        errors.append(e)
        bounds.append(h)
print("Module calls", calls)
print("Calibrated parameters",sum(p.numel() for p in codec.parameters()))
print("Ideal input pooled",np.mean(errors,0))
print("Ideal input worst",np.array(errors).reshape(-1,3,5).mean(1).max(0))
print("Ideal input physical maxima",np.max(bounds,0))
assert calls == dict(gate=72,encoder=72,decoder=72)
assert (np.max(bounds,0)<=CLIP).all()
assert (np.array(errors).reshape(-1,3,5).mean(1).max(0)<=REGIME).all()
assert (np.mean(errors,0)<=POOLED).all()
