import sys
sys.path[:0]=['/workspace','/tests']
from workloads import generate_benchmark_record
import numpy as np
import bank
net=bank.load()
def rms(v):
    return np.mean(v**2)**.5
for seed in [20260321,948316,9873,73473,647181]:
    vals=[]
    for i in range(12):
        p,r=generate_benchmark_record(i,seed)
        w,d=net.model.separate(p)
        x=net.align(p,w,d)
        e=x**1.6-r['g']
        s=np.linalg.cond(np.column_stack([p['G'],p['B']]))
        vals.append([rms(e)/rms(r['g']), rms(np.diff(e))/rms(np.diff(r['g'])),rms(e[2:])/rms(r['g'][2:]),rms(d-r['d'])])
        print(i,np.round(vals[-1],5),'cond %.2f, w error rms %.4f max %.3f, x err %.3f'%(s,rms(w-r['w']),abs(w-r['w']).max(),abs(x-r['x']).max()),flush=True)
    print(seed,np.mean(vals,0),np.max(vals,0),flush=True)
