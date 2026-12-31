import sys,time
sys.path[:0]=['/workspace','/tests']
from pipeline import run, validate
from phantom import sample, CASES
from metrics import score
import numpy as np
start = time.monotonic()
for k in range(int(sys.argv[2])):
    for i in range(len(CASES)):
        data,truth=sample(int(sys.argv[1])+k,i)
        p=run(data)
        validate(p,data['pins'])
        print(k,i,*np.sqrt(score(data,truth,p,data["ref_x"])),time.monotonic()-start,flush=True)
