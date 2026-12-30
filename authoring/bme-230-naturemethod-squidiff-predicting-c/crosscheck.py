"""Independent enumeration on a 24-state support for three observations."""
import numpy as np
from itertools import product
from engine import load

r = np.random.default_rng(109)
_, clock = load()
p = r.uniform(.1,2,(1,3,11,24))
b = dict(y=r.integers(0,12,(1,3,2)),panel=r.integers(24,size=(3,2)),
         gain=r.uniform(.4,2,(3,2)),background=r.uniform(.2,1,(3,2)),
         mix=r.dirichlet([1]*3,(3,3)),switch=r.dirichlet([1]*3,(3,3)),
         initial=r.dirichlet([1]*3),prior=np.zeros((1,3,22)),step=np.zeros((3,3,22,22)))
b['prior'][0][:,[2,7]] = r.dirichlet([1,2],3)
b['step'][...,[2,7]]=r.dirichlet([1,1],(3,3,22))
cell,h=clock.resolve(p,b)
states=list(product([2,7],[2,7],[2,7],range(3)))
pp=np.array([b['initial'][s[3]]*np.prod([b['prior'][0,c,s[c]] for c in range(3)]) for s in states])
m=[]
for t in range(3):
    w=np.zeros((24,24))
    for j,s in enumerate(states):
        abund=np.array([np.expm1(p[0,c,s[c]//2,b['panel'][t]]) for c in range(3)])
        rate=b['mix'][t,s[3]]@abund*b['gain'][t]+b['background'][t]
        lik=np.prod(rate**b['y'][0,t]*np.exp(-rate))
        for i,x in enumerate(states):
            w[i,j]=lik*b['switch'][t,x[3],s[3]]*np.prod([b['step'][t,c,x[c],s[c]] for c in range(3)])
    m.append(w)
joint=np.einsum('i,ij,jk,kl->jkl',pp,*m)
joint/=joint.sum()
answer=np.zeros_like(cell)
cap=np.zeros_like(h)
for t in range(3):
    for x,prob in zip(states,joint.sum(tuple(j for j in range(3) if j!=t))):
        for c in range(3):
            answer[0,t,c,x[c]//2,x[c]%2]+=prob
        cap[0,t,x[3]]+=prob
for a,z in [(cell,answer),(h,cap)]:
    print('max error',np.max(abs(a-z)))
    assert np.allclose(a,z,atol=1e-11,rtol=0)
