"""Direct summation over small original-physics instances."""
import itertools as it
import runpy
import numpy as np
from phantom import simulate,norm
from telemetry import recover
from engine import Engine
from smoke import example

def brute(a):
    y=a['y'][0]
    T=len(y)
    K=len(a['init'])
    G,D,C=a['gain'].shape
    out=np.zeros((T,K))
    inv=np.linalg.inv(a['cov'])
    det=np.linalg.det(a['cov'])**-.5
    best=0
    for g in range(G):
        for ks in it.product(range(K), repeat=T):
            for ds in it.product(range(D),repeat=T):
                prob=a['prior'][g]*a['init'][ks[0]]*a['entry'][ds[0]]
                age=0
                last=0
                for t,(k,d) in enumerate(zip(ks,ds)):
                    p=t%4
                    if t:
                        prev=ds[t-1]
                        h=a['hazard'][p,prev,age]
                        prob*=a['cardio'][p,ks[t-1],k]
                        if d==prev:
                            prob*=1-h
                            age+=1
                        else:
                            prob*=h*a['change'][p,prev,d]
                            age=0
                        if prob==0:
                            break
                    x=np.zeros((C,64))
                    for c in range(C):
                        dt=a['delay'][g,d,c]
                        x[c,max(0,dt):min(64,64+dt)]=a['gain'][g,d,c]*a['atlas'][k,c,max(0,-dt):min(64,64-dt)]
                    f=a['tap'][p,d] if t else 0
                    q=(1-f)*x+f*last
                    last=x
                    lag=y[t]-np.array([.5*(q[c,j]+q[c,j+1]) for c in range(C) for j in a['index'][p,c]])
                    w=a['burstprob'][p,d]
                    prob*=sum(m*det[p,r]*np.exp(-.5*lag@inv[p,r]@lag) for r,m in enumerate([1-w,w]))
                out[np.arange(T),ks]+=prob
                if prob>best:
                    best=prob
                    opt=ks
    return norm(out),opt

for i in (0,8):
    a,*_=simulate(i,312,B=1,T=4)
    a['atlas']=a['atlas'][:2]
    a['init']=norm(a['init'][:2])
    a['cardio']=norm(a['cardio'][:,:2,:2])
    a['entry']=norm(a['entry'][:2])
    a['change']=norm(a['change'][:,:2,:2])
    a['hazard']=a['hazard'][:,:2]
    for name in ['gain','delay']:
        a[name]=a[name][:,:2]
    for name in ['tap','burstprob']:
        a[name]=a[name][:,:2]
    exact,opt=brute(a)
    m=recover(a)[0]
    print('posterior',i,np.max(abs(exact-m)),opt,flush=True)
    assert np.allclose(m,exact,rtol=0,atol=1e-10)
    solver=runpy.run_path('/controls/strong_competent_baseline/decoder.py',init_globals=vars(__import__('telemetry')).copy())
    pred=solver['recover'](a)[0].argmax(-1)
    print('Viterbi',pred)
    assert np.array_equal(opt,pred)
