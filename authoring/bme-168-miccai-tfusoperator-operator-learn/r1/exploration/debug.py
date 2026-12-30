from pathlib import Path
p=Path('inverse.py')
s=p.read_text().replace('        if best[0]>1.8*(3*len(t)-12):','''        print('epoch',c['epoch'],'rank',ranking,'initial scores',(score/sigma**2).sum(1),'best',best[0])
        if True:''').replace('                if trial[0]<best[0]:',"                print(branch,trial[0])\n                if trial[0]<best[0]:")
p.write_text(s)
import verify as v
import tempfile
import numpy as np, torch
from run import execute,predict,load
torch.set_num_threads(1)
m=load()
with tempfile.TemporaryDirectory() as tmp:
 net=v.build_trusted_ref_net(Path(tmp))
 for packet,truth in v.stream(np.random.default_rng([v.ROOT_SEED,5,12]),v.REGIMES[5],12,net):
    if packet['epoch']==0:
        initial=packet
        _,k,d,a,vol=execute(m,initial)
    else:
        d,a,vol=predict(m,{**initial,**packet},k)
    print("d err",np.linalg.norm(d-truth['d_true'])/4,"max peak", np.max(abs(vol.max((2,3,4))/truth['truth_vol'].max((2,3,4))-1)))
