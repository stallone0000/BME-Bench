import numpy as np
from src.review import run_shift
import workloads as wl,reference as ref
from worker import _GuardedStream
panels={h:wl.build_trained_panel(h,4100+h) for h in (16,18,20)}
for seed in (58613,18300,58300,81800):
    rows=[]
    for i,name in enumerate(list(wl.SHIFT_REGIME_NAMES)*3):
        h=(16,18,20)[(i+i//12)%3]
        lag=(2,1,4)[i//12]
        p=panels[h]
        sh=wl.generate_shift_workload(p,name,h,seed+5000+i,feedback_lag=lag)
        stream=_GuardedStream(sh['images'],sh['charts'],sh['ys'],lag,42,432)
        out=run_shift(p,sh['val_preds'],sh['val_labels'],stream,24,432,42,.1,lag)
        ev=ref.evaluate_shift_metrics(*out,sh['P_all'],sh['ys'],432,42)
        rows.append([ev[k] for k in ['nll_ratio','brier_ratio','set_size','omission','late_omission']])
        if ev['reasons']: print(name, ev['reasons'],ev['n_acq'],max(ev['load']),np.round(rows[-1],4))
    scores=np.mean(np.reshape(rows,(3,12,-1)),0)
    print(seed,'pooled',np.mean(scores,0),'worst',np.max(scores,0), flush=True)
