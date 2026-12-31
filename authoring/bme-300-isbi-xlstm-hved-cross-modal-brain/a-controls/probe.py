import sys
sys.path[:0]=['/workspace','/tests']
import torch
from phantom import make
import engine
torch.manual_seed(19)
torch.set_num_threads(2)
orig = [engine.GaussianBank.forward, engine.retrieve, engine.PairedGate.forward]
counts = [0]*3
def wrap(i):
    def forward(*args, **kwargs):
        counts[i] += 1
        out = orig[i](*args,**kwargs)
        if mode!=i: return out
        if i==0: return torch.zeros_like(out[0]),out[1]
        if i==1: return torch.full_like(out,.2)
        return args[1],args[2]
    return forward
engine.GaussianBank.forward, engine.retrieve, engine.PairedGate.forward = map(wrap,range(3))
diff = [[0,0.,0] for i in range(3)]
for i in range(15):
    exam,*_ = make(911763,i,0)
    x = {k: torch.from_numpy(v) if k!='psf' else float(v) for k,v in exam.items()}
    mode = -1
    lab, y = engine.infer(**x)
    for mode in range(3):
        ll, yy = engine.infer(**x)
        diff[mode][0]+=int((lab!=ll).sum())
        diff[mode][1]+=float((y-yy).double().square().sum())
        diff[mode][2]+=int((y!=yy).any())
print('60 calls, bank/line/gate',counts)
for k, (m,s,n) in enumerate(diff):
    print(k,'labels changed',m,'image rms',(s/(15*4*28**3))**.5,'studies changed',n)
    assert m>0 and s>0
