import numpy as np
from estimate import Burst
from verify import generate_regime,REGIMES
rng=np.random.default_rng(78)
data,t=generate_regime(REGIMES[1],B=8)
m=Burst(**data)
b,n,k=m.b,m.n,m.k
p,a,c=m.start()
c[:,:7]=rng.uniform(-.15,.15,(b,7))
c[:,7]=rng.uniform(.05,.47,b)
c[:,8:8+k]=rng.uniform(0,.08,(b,k))
c[:,9]=.56
c[:,-9:]=rng.normal(0,.02,(b,9))
v=m.predict(t['q_true'].T)
j=rng.normal(size=(b,1,n*n*3))
def sim(v,c):
    return m.camera(v,j.copy(),c,p)
pred,J=sim(v,c)
for s in range(b):
    xy=m.xy
    vis=1
    for site in range(k):
        vis-=c[s,8+site]*np.exp(-.125*((xy-p[s//4,site,:2])**2).sum(1))
    prev=m.initial[s]
    for f in range(3):
        offset=c[s,:2]+(f-1)*c[s,5:7]
        d=xy[None]-xy[:,None]-offset
        h=np.exp(-.5*(d*d).sum(-1)/m.blur**2)
        step=v[s].reshape(3,-1)[f]
        light=(step+c[s,7]*(prev-step))*vis
        value=(h@light)/h.sum(1)*np.exp(m.plane@c[s,2:5])+m.plane@c[s,-9:].reshape(3,3)[f]
        assert np.max(abs(pred[s].reshape(3,-1)[f]-value))<1e-13
        prev=step
eps=1e-5
errors=[]
for i in range(J.shape[1]):
    dv=eps*j[:,0] if i==0 else 0
    dc=np.zeros_like(c)
    if i:dc[:,i-1]=eps
    fd=(sim(v+dv,c+dc)[0]-sim(v-dv,c-dc)[0])/(2*eps)
    errors.append(np.max(abs(fd-J[:,i])))
print('Dense forward agrees below 1e-13. Max derivative error', max(errors))
assert max(errors)<1e-6
