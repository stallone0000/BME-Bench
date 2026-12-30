import sys
sys.path[:0]=['/tests','/workspace']
from verify import measure,submit
import numpy as np
from bridge import project,validate
from assay import generate

# A nontrivial mapping, both classes, and a singlet-only false-pair mass.
truth=(np.eye(3),np.array([0,1,2,0,1,2,2]),np.array([0,1,2,0,1,2,0]),
       np.array([0,1,2,1,0]),np.array([0,1,2,2,1]))
labels=np.array([2,0,1,2,0,1,0])
p=np.eye(6)[[2,0,1,3,4]]
g=np.eye(3)[[1,2,0]]
m,r,a=measure(truth,labels,g,p)
assert r==a==1 and not np.any(m)
p[1]=[.8,0,0,0,.2,0]
p[4]=[0,0,0,.5,.5,0]
m,r,a=measure(truth,labels,g,p)
assert np.allclose(m,[0,-np.log(.8)/3,-np.log(.5)/2,.5,.2/np.sqrt(3)])
print("Label permutation, class slicing, natural log, pair tie and RMS verified")
data,q,_=generate(256,0)
k=data['k']
n,l=data['alt'].shape
state=[np.full((k,l),.5),np.ones(n),np.zeros(k)]
for pos,bad in [(0,np.zeros((k,l))),(1,np.full(n,np.nan)),(2,np.ones(k)),(1,np.zeros((n,1)))]:
    v=state.copy()
    v[pos]=bad
    try: project(data,v)
    except ValueError: pass
    else: raise AssertionError()
lab,s=project(data,state)
assert np.array_equal(lab,np.zeros(n))
assert np.allclose(s['count'].sum(0),data['alt'].sum(0),atol=.001)
assert np.allclose(s['total'].sum(0),(data['alt']+data['ref']).sum(0),atol=.001)
q.update(s)
try: validate(q,(np.ones((k,l)),np.zeros((len(q['alt']),k*(k+1)//2))))
except ValueError: pass
else: raise AssertionError()
print("Engine tie, count conservation, missingness, invalid profiles, NaN, lock quota, shape and invalid simplex verified")
