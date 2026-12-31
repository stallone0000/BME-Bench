import sys
sys.path[:0]=['/tests','/workspace']
import grade, numpy as np,cases
from engine import reconstruct
for seed in (3946372,1452801,7310983):
    out=[]
    for i,(k,inputs,x,y) in enumerate(cases.cases(seed)):
        if k!=11: continue
        est=reconstruct(*inputs)
        score=grade.score(est,x,inputs[0],y)
        print(seed,i,score,flush=True)
        out.append(score)
    print('average',np.mean(out,axis=0))
