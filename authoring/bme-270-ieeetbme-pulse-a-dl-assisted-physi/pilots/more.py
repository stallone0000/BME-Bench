import sys
sys.path[:0]=['/tests','/workspace']
import grade, json, numpy as np
from engine import reconstruct
from ten import cases
for seed in (1452801,7310983):
    out=[]
    for i,(k,inputs,x,y) in enumerate(cases(seed)):
        if i%10 < 6:continue
        est=reconstruct(*inputs)
        out.append(grade.score(est,x,inputs[0],y))
        if i%10==9:print(seed,k,np.mean(out[-4:],axis=0),flush=True)
    print(json.dumps({str(seed):np.array(out).reshape(12,4,5).mean(1).tolist()}),flush=True)
