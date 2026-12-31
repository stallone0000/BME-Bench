import numpy as np,sys
from threadpoolctl import threadpool_limits
sys.path.insert(0,'/tests')
import cases
threadpool_limits(1)
s=open('/old').read()
choices=[s]
for power,cut in [(0.5,1.8),(.5,1.35),(1.,1.7)]:
    choices.append(s.replace('w = v.copy()',f'scale = noise * np.maximum(0.04, 1-H.diagonal())[:,None]**{power}\n    w = v.copy()').replace('[7,4,3,2.5,2.5,2.5]',f'[4,3,2.5,2,2]+[{cut}]*7').replace('threshold*noise','threshold*scale'))
funcs=[]
for z in choices:
    exec(z)
    funcs.append(condition)
for seed in [3946372,1452801]:
    losses=[]
    for i,(k,inputs,x,y) in enumerate(cases.cases(seed)):
        if k not in [1,2,11] :continue
        vals=[np.linalg.norm(f(*inputs)-y)/np.linalg.norm(y) for f in funcs]
        losses.append(vals)
        if i%10==9: print(seed,k,np.mean(losses[-10:],axis=0),np.max(losses[-10:],axis=0),flush=True)
