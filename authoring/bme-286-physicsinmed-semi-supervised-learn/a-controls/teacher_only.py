"""Private paired measurement of weak/strong refinement. No verifier changes."""
import sys
sys.path[:0] = ['/tests', '/workspace']
import verifier_core as v
import torch
import numpy as np
import training
from extract import extract

for cfg in v.SITES:
    scores=[[],[]]
    for index in range(v.COHORTS):
        c=v.generate_cohort(cfg,index)
        rows=[]
        for i in range(0,400,100):
            rows.append(extract({k:x[i:i+100] for k,x in c['batch'].items()}))
        x=torch.from_numpy(np.concatenate(rows))
        labeled=(x[c['idx_lab']],torch.from_numpy(np.log(c['y_lab'])))
        test=x[c['idx_test'].ravel()]
        weak=[x[w] for w in c['idx_w']]
        with torch.no_grad():
            before=training.Regression(*labeled)(test).exp().numpy()
        after=training.train(labeled,(weak[0],weak,x[c['idx_s']]),test)
        for a,p in zip(scores,[before,after]):
            metrics=v.compute_cohort_metrics(p.reshape(80,2,6),c['y_test'])
            a.append(list(metrics.values()))
    print(cfg.name,np.mean(scores,axis=1).round(5).tolist(),flush=True)
