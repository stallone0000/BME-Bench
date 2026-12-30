from phantom import generate
import numpy as np
import json
for seed,name in [(194350,'final-dev1'),(3788756796,'final-fresh1'),(64182873,'unseen1')]:
    w=[]
    for i in range(12):
        c,_=generate(i,seed)
        w.append(float(np.sqrt(np.mean(c['valid'].mean((2,3)).T*(c['mix']**2).sum(-1)))))
    print(name, json.dumps(w),flush=True)
