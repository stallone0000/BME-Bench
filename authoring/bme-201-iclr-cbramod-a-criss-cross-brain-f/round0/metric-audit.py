# Compare the efficient conditional covariance with an explicit tangent matrix
# on a small, overdetermined set of healthy lines.
import sys
sys.path.insert(0,'/tests')
import numpy as np
from metrics import score
rng=np.random.default_rng(31067)
g,h,s,k,c,p,m=4,2,2,6,3,2,11
a=rng.normal(size=(m,3*g))
b=rng.normal(size=(m,h))
r=np.c_[a,b]
mask=rng.random((1,c,p))>.45
basis=rng.normal(size=(3*g+h,c,p,200))
bad=[3,7]
sigma=.12
dirs=np.linalg.qr(rng.normal(size=(s,3,3)))[0]
drive=rng.normal(size=(s,k))
x=np.zeros((g,3,k))
x[:s]=dirs[:,:,0,None]*drive[:,None,:]
x=x.reshape(3*g,k)
u=rng.normal(size=(h,k))
y=a@x+b@u
y[bad]+=50
pred=x*1.01
nuisance=u*.98
values,safe=score(r,basis,mask,y,sigma,x,u,bad,pred,nuisance)

def outputs(z,v):
 w=np.einsum('dpl,dk->plk',basis[:3*g][:,mask[0]],z)
 return [np.delete(a@z+b@v,bad,axis=0),w,np.diff(w,axis=1),z,b@v,a@z]

columns=[]
for j in range(s):
 for t in range(k):
    z=np.zeros_like(x)
    z[3*j:3*j+3,t]=dirs[j,:,0]
    columns.append(outputs(z,0*u))
 for f in [1,2]:
    z=np.zeros_like(x)
    z[3*j:3*j+3]=np.outer(dirs[j,:,f],drive[j])
    columns.append(outputs(z,0*u))
for row in np.eye(u.size):
 columns.append(outputs(0*x,row.reshape(h,k)))
ops = [np.stack([mm.flatten() for mm in mats],axis=1) for mats in zip(*columns)]
d=np.linalg.pinv(ops[0])
expected=[np.linalg.norm(o)/(sigma*np.linalg.norm(mat@d)) for o,mat in zip(outputs(pred-x,nuisance-u)[1:],ops[1:])]
print('full rank',np.linalg.matrix_rank(ops[0]),'of',len(columns))
print('max absolute deviation',abs(np.array(expected)-values).max())
np.testing.assert_allclose(values,expected,rtol=1e-11,atol=1e-12)
