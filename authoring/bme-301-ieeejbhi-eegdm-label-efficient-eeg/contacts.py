import numpy as np,torch
from encoder import Encoder
from model.decoder import reconstruct
from phantom_suite import generate_subject,compute_metrics
torch.set_num_threads(1)
enc=Encoder()
for seed in (20260301,70001337):
 y=[];pred=[]
 for i in range(8):
    d=generate_subject(7,i,seed_salt=seed)
    m,p,x=(d[k] for k in ('maps','prototype','X_uv'))
    v,s=enc.pool.fuse(enc(x),m,p)
    pred.append(reconstruct((v,s),m,p))
    y.append(d['Y'])
    if i==0: print('low spread', (s<.23).mean(),np.percentile(s[abs(x.reshape(16,8,250,4)).max(-1)<1.5],[10,50,90]))
 print(seed,compute_metrics(np.concatenate(pred),np.concatenate(y)))
