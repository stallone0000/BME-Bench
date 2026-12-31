import time, sys
import numpy as np
sys.path[:0]=['/workspace','/tests']
import bank, metrics, workloads
net=bank.load()
for seed in sys.argv[1:]:
    vals=[]
    for i in range(12):
        p,r=workloads.generate_benchmark_record(i,int(seed))
        t=time.monotonic()
        w,d=net.model.separate(p)
        x=net.align(p,w,d)
        elapsed=time.monotonic()-t
        m,_=metrics.compute_recording_metrics(bank,net,x,d,p['noise'],r['g'],r['d'])
        vals.append(list(m.values()))
        print(i, np.round(vals[-1],5),round(elapsed,3),flush=True)
    print(seed,np.mean(vals,0),np.max(vals,0),flush=True)
