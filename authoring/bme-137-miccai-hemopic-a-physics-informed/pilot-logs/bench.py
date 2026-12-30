import time,sys
sys.path[:0]=['/workspace','/tests']
from phantom import *
from pipeline import *
from metrics import score
for seed in map(int,sys.argv[1:]):
    rows=[]
    for i in range(12):
        data, truth=make(seed,i)
        a=recover_input(data)
        fit=fit_scan(data,a)
        s,z,_ = simulate(data,a,fit)
        rows.append(score(data,truth,dict(arterial=a,parameters=fit,states=s,maps=z)))
        print(*rows[-1],flush=True)
    print('mean',*np.mean(rows,axis=0),flush=True)
