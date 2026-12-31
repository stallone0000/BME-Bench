import sys,time,numpy as np
sys.path[:0]=['/workspace','/tests']
import pipeline,hidden_phantoms as hp
for i in range(16):
 for r in range(6):
    start=time.perf_counter()
    s,t=hp.generate_preparation(r,i)
    out=pipeline.run(s)
    sc=hp.score_preparation(s,t,out)
    print(r,i,*(round(v,6) for v in sc.values()),round(abs(out['mix']-t['mix']).max(),4), round(time.perf_counter()-start,3),flush=True)
