import sys
from itertools import permutations
import numpy as np
sys.path[:0]=['/tests','/workspace','/solution']
import trajectory as tr
from estimate import marginals
from audit import run_single
from scoring import losses
r=np.random.default_rng(12)
for n in range(2,8):
    score=r.normal(size=(2,n,n))
    mats=np.eye(n)[list(permutations(range(n)))]
    w=np.exp(np.einsum('bij,kij->bk',score,mats))
    true=np.einsum('bk,kij->bij',w/w.sum(1,keepdims=True),mats)
    np.testing.assert_allclose(marginals(score),true,atol=1e-13)
print("permutation marginals pass")
assert tr.binary_age(59)=='young' and tr.binary_age(60)=='old'
edges,words=tr.question_features([dict(type='ai',tool_calls=[dict(name=k) for k in ['classifier','segmentation','segmentation']]),dict(type='ai',content='<think>Maybe man</think>May suggest female')])
assert words==(2,1) and edges[0,0]==edges[1,3]==edges[4,3]==1 and edges.sum()==3
print("trace, age boundary and repetition pass")
t=dict(group=np.array([[[1,0],[0,1]]]),edges=np.zeros((1,2,5,7,6),int),
       words=np.zeros((1,2,5,2),int),prediction=np.zeros((1,2,5),int),answer=np.zeros((1,2,5),int))
t['edges'][0,0]=edges
t['words'][0,0]=words
t['answer'][0,0]=1
p=np.eye(2)[None]
o=run_single(t,p)
np.testing.assert_allclose(o['exposure'][0,0],[-5/12,0,0,-5/12,0,0])
np.testing.assert_allclose(o['outcome'],1)
np.testing.assert_allclose(o['language'][0],[[2,1],[2,1]])
np.testing.assert_allclose(o['routing'][0,1,4,3],1/6-5.25/6.5)
np.testing.assert_allclose(losses(t,np.array([[0,1]]),p,o),0)
for mode in ['nans','axis','mass','permute','polarity']:
    q=p.copy()
    v={k:a.copy() for k,a in o.items()}
    if mode=='nans': q[0,0,0]=float('nan')
    if mode=='axis': v['routing']=v['routing'].swapaxes(-2,-1)
    if mode=='mass': q[0,0,1]=.1
    if mode=='permute': q=q[:,::-1]
    if mode=='polarity': v['exposure'] *= -1
    try: losses(t,np.array([[0,1]]),q,v)
    except AssertionError: continue
    raise ValueError(mode)
print("exact reports, zero support, bad reports and mass violations pass")
