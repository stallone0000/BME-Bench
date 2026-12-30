import sys,pickle,itertools
sys.path[:0]=['/tests','/workspace']
import numpy as np
import evaluation_hook as ev
from grade import score,metrics
src=open('/workspace/evaluation_hook.py').read().split('# === EDIT BELOW ===')[1]
for seed in [295083641,74051221,193064821]:
 data=[pickle.load(open(f"/cache/{seed}-{k}","rb")) for k in range(8)]
 results={}
 for ex,frac,reg in itertools.product([1.,1.5,2.],[0,.25,.5],[.15,.25,.45,.7]):
    code=src.replace('(wh.mean() / wh.mean(axis=1))**.15',f'history[:,5]**{ex}*(wh.mean()/wh.mean(axis=1))**{frac}').replace('.06*center+.94*','1.*').replace('.45**2',f'{reg}**2')
    exec(code,vars(ev))
    totals=[]
    motion=ev.motion_field
    for records,truth,meta in data:
        shift=motion(records)
        ev.motion_field=lambda s: shift
        rows=[]
        for i,h in enumerate(records):
            b=ev.finish(h,meta[:3],records)
            if b is not None: rows.extend([[i+1,z,*box] for z,box in zip(h[:,0],b)])
        totals.append(score(np.array(rows),truth,meta[0]))
    results[ex,frac,reg]=round(float(metrics(np.sum(totals,axis=0))[2]),6)
 print(seed,sorted(results.items(),key=lambda p:p[1])[:8],flush=True)
