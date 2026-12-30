"""Independent constant-epoch test with exponential actions and complex perturbations."""
import numpy as np
from scipy.linalg import expm
from sfs import lift_cm_aux,lift_cm
from sfs.lift import comp,prepare,coupled
from sfs.migration import terms
ns=(6,5)
aux=lift_cm_aux(dict(A=7,B=6),[('A','B'),('B','A')])
dr,mi,mu=terms(aux)
def block(pair):
    return np.kron(*(pair[k].toarray() if k in pair else np.eye(n+1) for k,n in zip('AB',ns)))
op=np.array([block(v) for v in dr]+[block(a)+block(b) for a,b in mi])
b=sum(map(block,mu))[:,0]
timing=np.array([[160,2200,7000,.0002,.00003],[450,6500,3400,.00004,.00018],[220,9900,4400,.00007,.00012]])
def propagate(t):
    h=np.eye(43,dtype=complex)
    for dt,na,nb,ab,ba in t[::-1]:
        z=np.zeros_like(h)
        z[:-1,:-1]=np.einsum('ijk,i->jk',op,[.25/na,.25/nb,ab,ba])
        z[:-1,-1]=b
        h=expm(z*dt)@h
    return np.c_[h[1:-2,1:-2],h[1:-2,-1]]
X,F=lift_cm(aux,timing[:,[0,1,1,2,2,3,3,4,4]])
for i in range(5):
    tab=timing.astype(complex)
    if i:tab[:,i]*=np.exp(1j*1e-12)
    value=propagate(tab)
    truth=value.imag/1e-12 if i else value.real
    err=np.max(abs(truth-np.c_[X[i],F[i]])/(1+abs(truth)))
    print(i,err)
    assert err<2e-8
rng=np.random.default_rng(853)
z=rng.normal(size=(2,40,8))
v=rng.normal(size=z.shape)
data=prepare(ns,X,8)
apply,back=coupled(X,F,data)
res,g=comp(z,data)
w=rng.normal(size=apply(res).shape)
def calc(t):return (apply(comp(z+t*v,data)[0])*w).sum()
print('joint derivative',g(back(w))@v.ravel(),(calc(1e-6)-calc(-1e-6))/2e-6)
assert np.isclose(g(back(w))@v.ravel(),(calc(1e-6)-calc(-1e-6))/2e-6,rtol=1e-7)
