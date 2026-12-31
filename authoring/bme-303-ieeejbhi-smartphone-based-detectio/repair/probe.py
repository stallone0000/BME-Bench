import sys,time
sys.path[:0]=['/workspace','/tests']
from verify_bme303 import score_clip, METRIC_ORDER
import synth_suite as suite, pipeline as p, numpy as np
import torch
torch.set_num_threads(1)
rec=p.Recording()
rows=[]
t=time.time()
for i in range(12):
    scores=[]
    for j in range(int(sys.argv[1])):
        clip=suite.generate_clip(i,j)
        wave,m=p.process(clip['phone'],clip['scope'])
        s=score_clip(clip,wave,m,rec,p.features,p.render)
        scores.append([s[k] if s[k]!=None else np.nan for k in METRIC_ORDER]+[s['norm_ratio']])
        if len(sys.argv)>2:
            print(i+1,j, np.round(scores[-1],4))
    rows.extend(scores)
    print(i+1,np.round(np.nanmean(scores,0),5),round(time.time()-t,2),flush=True)
print('all',np.nanmean(rows,0))
