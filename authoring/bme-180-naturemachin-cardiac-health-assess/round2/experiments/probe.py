import sys
sys.path[:0]=['/workspace','/tests']
import generator as gen
from network.backbone import encode,load_receiver
from network.model import DenseHead
import network.estimator as est
import numpy as np, torch
rx,weights=load_receiver()
trace=[]
orig=est.condition
def hook(head,x,cov,missing):
    trace.append(x.copy())
    orig(head,x,cov,missing)
est.condition=hook
with torch.no_grad():
    rows=[]
    for spec in gen.iter_all_specs():
        if spec[-1] not in (0,1):continue
        rec=gen.generate_recording(*spec)
        head=DenseHead().eval()
        head.load_state_dict(weights)
        ids,ref,x,lost,y=(torch.tensor(rec[i]) for i in ('ids','calibration','signals','lost','targets'))
        z=encode(rx,x,ids,lost)
        for k in range(32):
            out=head(z[k:k+1],ids,lost[k:k+1],ref)[0]
            p,h,age,st=head.last
            pred=st[21:25]
            err=(out-y[k])[:,102:116].mean(1).abs().mean().item()
            true=rec['loads'][k]
            rows.append([age>0,0 if not any(true) else 1+int(np.argmax(abs(true))),err,*true,rec['bg'][k],*trace[-1][21:24],*pred[:3]])
    rows=np.array(rows)
    for missing in [0,1]:
        for m in [0,1,2]:
            r=rows[(rows[:,0]==missing)&(rows[:,1]==m)]
            print(missing,m,len(r),'err',r[:,2].mean())
            for i in [6,9]:
                print('MAE',abs(r[:,3:6]-r[:,i:i+3]).mean(0),'sd',r[:,i:i+3].std(0),'bias',np.mean(np.sign(r[:,3:6])*r[:,i:i+3],0))
