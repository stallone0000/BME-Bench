"""Compare the sparse smoother with explicit joint DNA and dropout paths."""
import itertools
import sys
sys.path.insert(0, '/workspace')
import numpy as np
from postprocessing import smooth

m = 6
rng = np.random.default_rng(7891)
p = rng.uniform(.01, 1., (1, m, 7, 3))
entry = rng.uniform(.005,.10, (1,m,7))
entry[:,:,1] = 0
hazard = rng.uniform(.05,.4, (1,m,7))
onset, recovery = .14, .35
amp = np.array([[.86,.07,.07],[.35,.65,0],[.35,0,.65]])
dip = np.ones(m,int)
dna = [dip]
for left in range(m-2):
    for right in range(left+3,m+1):
        for k in [0,2,3,4,5,6]:
            row=dip.copy()
            row[left:right]=k
            dna.append(row)
paths=np.array(list(itertools.product(range(3), repeat=m)))
stationary = np.array([5,1,1])/7
mass = stationary[paths[:,0]]*amp[paths[:,:-1],paths[:,1:]].prod(1)
prior = 0.
post=np.zeros((1,m,7))
starts=np.zeros_like(post)
trans=np.zeros((3,3))
for row in dna:
    hits=[]
    prob=mass.copy()
    for i,j in enumerate(row):
        prev = row[i-1] if i else 1
        prob *= p[0,i,j,paths[:,i]]
        if prev == 1:
            if j == 1:
                prob *= 1-entry[0,i].sum()
            else:
                hits.append(i)
                prob *= entry[0,i,j]
        elif i>=3 and np.all(row[i-3:i] == prev):
            rate=hazard[0,i,prev]
            prob *= rate if j == 1 else 1-rate
    prior+=prob.sum()
    post[0,np.arange(m),row]+=prob.sum()
    for start in hits:
        starts[0,start,row[start]]+=prob.sum()
    np.add.at(trans,(paths[:,:-1],paths[:,1:]),prob[:,None])
for ref, got in zip([post,starts,trans], smooth(p,entry,hazard,onset,recovery)):
    print(np.max(np.abs(ref/prior-got)))
    np.testing.assert_allclose(ref/prior,got,atol=2e-14,rtol=2e-14)
print(len(dna)*len(paths),'joint paths passed')
