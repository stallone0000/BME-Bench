"""Report fitted transition statistics for diagnostic panels only."""
import sys
sys.path[:0] = ['/workspace','/tests']
from generator import generate_graded_panel,REGIMES
from preprocessing import evidence, prep_input_table
from postprocessing import STATES, fit_panel
import numpy as np
for reg in [0, 1, 4, 10, 11]:
    data,truth,events = generate_graded_panel(reg,0)
    qc={k:data[k].copy() for k in ('sigma','precision','error','group')}
    ll=evidence(prep_input_table(data),qc,STATES)
    prob=np.exp(ll-ll.max((2,3),keepdims=True))
    prob/=prob.sum((2,3),keepdims=True)
    _, _, entry,hazard,onset,exit_rate=fit_panel(np.maximum(prob,1e-40))
    conf=REGIMES[reg]
    cnt=len(events)
    neutral=(truth==1).sum()
    print(conf['id'][:3],conf['p_ado_enter'],onset,conf['ado_mean_len'],1/exit_rate,
          cnt/(neutral+truth.shape[0]),entry[0,0].sum(),
          (truth.size-neutral)/cnt,2+1/hazard[0,0,0],flush=True)
