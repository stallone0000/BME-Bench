import sys
sys.path[:0]=['/workspace','/source']
import numpy as np
import phantom_gen as g, planning as o, strong_competent_baseline as s
rng=np.random.default_rng(22232)
for spec in g.REGIME_SPECS:
 losses=[]
 for i in range(64):
    f=np.tile(np.repeat([.21,1.72,1.07],4),(3,1))
    c=g.acquisition(rng,f,*spec[6:10])
    row=[]
    for sol in [o,s]:
        x=sol.reconstruct(c)
        row.extend([np.mean(abs(f-x)), np.mean(np.argmin(x.reshape(3,3,4).mean(2),1)!=0), np.mean(x[:,:4].mean(1)>x[:,4:8].mean(1))])
    losses.append(row)
 print(spec[0],np.mean(losses,0).round(4),flush=True)
