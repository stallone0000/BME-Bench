import numpy as np
from workloads import *
from verify_suite import _check_physical_bounds,_eval_scan_metrics
from datasets import Calibration
from worker import compute
from threadpoolctl import threadpool_limits
import time
torch.set_num_threads(1)
with threadpool_limits(1):
 for r,i,k in build_suite_manifest()[:12]:
    t=time.time()
    s,y = generate_scan(r,k)
    t1=time.time()
    obj=Calibration(s)
    f=obj.estimate()
    t2=time.time()
    print(r,i,'F',np.round(np.mean((f-y['F'])[:,abs(y['X'])>.08]**2,1)**.5,2),'G',np.round(np.mean(abs(obj.gain-y['G'])**2,1)**.5,2),'t',t1-t,t2-t1,flush=True)
