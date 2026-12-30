import sys
sys.path[:0] = ['/tests','/workspace']
import check
import decoder
import context
import numpy as np
import torch
case,truth=next(check.federation(check.SEED,0))
def run(c):
    w = decoder.calibrate(c)
    d = decoder.refine(c,w)
    return check.audit(case,w,d,truth)[1]
print('uncorrupted',run(case))
orig=context.AffinityAttention.forward
context.AffinityAttention.forward=lambda self,x: 2*x
off,_=next(check.federation(check.SEED,0))
context.AffinityAttention.forward=orig
print('context feature change',np.max(np.abs(case['x']-off['x'])))
print('ignored attention',run(dict(case,x=off['x'])))
print('ignored affinity',run(dict(case,remote=np.repeat(case['remote'][:1],2,axis=0))))
