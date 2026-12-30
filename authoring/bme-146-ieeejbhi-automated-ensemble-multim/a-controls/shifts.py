import numpy as np
from src.review import run_shift
import workloads as wl,reference as ref
from worker import _GuardedStream
panels={h:wl.build_trained_panel(h,4100+h) for h in (16,18,20)}
for seed in (0,18300,58300,81800):
    rows=[]
    for i,name in enumerate(wl.SHIFT_REGIME_NAMES):
        h=(16,18,20)[i%3]
        p=panels[h]
        sh=wl.generate_shift_workload(p,name,h,seed+5000+i)
        stream=_GuardedStream(sh['images'],sh['charts'],sh['ys'],2,42,432)
        out=run_shift(p,sh['val_preds'],sh['val_labels'],stream,24,432,42,.1,2)
        ev=ref.evaluate_shift_metrics(*out,sh['P_all'],sh['ys'],432,42)
        rows.append([ev[k] for k in ['nll_ratio','brier_ratio','set_size','omission','late_omission']])
        print(name, ev['reasons'],ev['n_acq'],max(ev['load']),np.round(rows[-1],4))
    print(seed,'pooled',np.mean(rows,0),'worst',np.max(rows,0), flush=True)
