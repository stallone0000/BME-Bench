import sys,time
sys.path[:0]=['/workspace','/tests']
from scans import scan,CONFIG
from recon.data.transforms import align
import numpy as np
for i in range(len(CONFIG)):
    for seed in [1357,1358,1359,6724,6725,6726]:
        args,truth=scan(i,seed)
        p=align(*args)
        if abs(p-truth[2]).max()>.1:
            print(i,seed,p,truth[2],flush=True)
