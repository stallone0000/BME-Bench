from phantom import generate
import numpy as np
import sys, time
from eeg.inference import identify
from frequency import identify as approx
for seed in map(int, sys.argv[1:]):
    for k in range(12):
        vals=[]
        for j in range(10):
            r,G,x,label=generate(k,j,seed)
            H = (r['leads'] @ np.column_stack([G,r['ocular']]))*r['amp'][:, None]
            trial=[]
            for f in (identify, approx):
                _,_,clock,fault=f(r,H)
                t=[]
                for p,l in zip((clock,fault),label.T):
                    prob=p[np.arange(len(l)),l]
                    t.append(-np.log(np.maximum(1e-12,prob)))
                trial.extend(t)
            vals.append(trial)
        print(seed,k,*np.mean(vals,axis=(0,2)),flush=True)
        np.save(f'/out/{seed}_{k}',vals)
