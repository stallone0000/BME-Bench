import sys, time
import numpy as np
import torch
import engine
import phantom_gen as pg
from worker_runner import eval_single_exam, run_infer_quiet
from threadpoolctl import threadpool_limits
torch.set_num_threads(2)
t = time.monotonic()
with threadpool_limits(limits=1,user_api='blas'):
    for i, (name,mask,n,_) in enumerate(pg.REGIMES):
        if i > 3: continue
        rows = []
        for j in range(n):
            
            ex=pg.generate_exam(int(sys.argv[1])+i*10000+j*97+13,mask,difficulty_scale=.90+.25*(j%5)/4)
            lab,img,*_=run_infer_quiet(engine.infer,ex)
            ev=eval_single_exam(lab,img,ex)
            rows.append([ev[k] for k in ('wt_loss','tc_loss','et_loss','comp_rmse','grad_rmse','fp0')])
            if not ev['ok'] or ev['fp0']>.015:
                print(name,j,ev["errors"],np.round(rows[-1],4),ex["meta"],ex["noise"])
            if j%20==9:
                print('partial', i,j,np.round(np.mean(rows,0),5),round(time.monotonic()-t,2))
        print(name,np.round(np.mean(rows,0),6),np.max(rows,0)[-1],round(time.monotonic()-t,1))
