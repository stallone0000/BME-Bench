import workloads as w
import numpy as np
from utils.plant import render
import utils.calibration as ca
import sys
orig=ca.identify
for seed,r,i in [(w.BASE_SEED,2,0),(w.BASE_SEED,3,19),(w.BASE_SEED,0,3)]:
    w.BASE_SEED=seed
    stream=w.generate_subject(r,i)
    prev=None; mem=np.empty(0)
    for e,p in enumerate(stream):
        d=p['data']
        actual=stream.gi_frame.f_locals
        matrix=orig(d,prev)
        eta=ca.fit(dict(d,previous=prev,memory=mem))
        prev,mem=eta[:5],eta[-1]
        err=render(prev,p['u_q'],p['phase_q'])-p['T_q']
        print(r,i,e,actual['order'],any(np.allclose(m,actual['mat']) for m in matrix),len(matrix),round(np.mean(err**2)**.5*1000,2),round(actual['pole'],3),round(d['dial'],3),np.round((prev[0]-p['eta_true'][0])/d['width'],3))
