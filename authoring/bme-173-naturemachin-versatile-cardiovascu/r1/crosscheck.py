"""Small, explicit probability sums independent of the batched receiver."""
import sys
from itertools import product
sys.path[:0]=['/tests','/workspace']
from verify import frozen,replay
from phantom import instrument,calibrate,simulate,future_law,adc
import numpy as np
from engine import Engine
import torch

def brute(a,bank,frames,law):
    G,D,C=a['gain'].shape
    K,R=bank.shape[:2]
    Q=a['capacity']
    increments=adc(a,bank)
    def raw(g,d,k):
        data=np.zeros((C,64))
        for c,n in np.ndindex(C,64):
            old=n-a['delay'][g,d,c]
            if 0<=old<64:
                data[c,n]=a['gain'][g,d,c]*a['atlas'][k,c,old]
        return data
    dist={}
    for t,(y,symbols,_) in enumerate(frames):
        p=t%4
        post={}
        for (g,d,h,k,r,q),wt in dist.items() if t else [((0,0,0,0,0,0),1.)]:
            for v,j,b,s in product(range(G),range(D),range(K),range(R) if not t else [r]):
                if not t:
                    w=a['prior'][v]*a['init'][b]*a['entry'][j]*a['style'][s]
                    age=0
                else:
                    hazard=a['hazard'][p,d,h]
                    w=wt*a['cardio'][p,k,b]
                    if d==j:
                        w*=(1-hazard)*(v==g)
                        age=h+1
                    else:
                        w*=hazard*a['change'][p,d,j]*a['switch'][p,j,g,v]
                        age=0
                if w==0: continue
                template=raw(v,j,b)
                if t:
                    template+=a['tap'][p,j]*(raw(g,d,k)-template)
                indices=a['index'][p]
                means=np.array([template[c,n:n+2].mean() for c in range(C) for n in indices[c]])
                z=y[0]-means
                lik=0
                for u in [0,1]:
                    cov=a['cov'][p,u]
                    pu=a['burstprob'][p,j]
                    prob=(pu if u else 1-pu)*np.exp(-.5*z@np.linalg.solve(cov,z))/np.sqrt(np.linalg.det(cov))
                    left=q
                    for digit,inc in zip(symbols[0],increments[p,j,b,s]):
                        bit,left=divmod(left+inc,Q)
                        prob*=a['link'][p,u,bit,digit]
                    lik+=prob
                key=(v,j,age,b,s,left)
                post[key]=post.get(key,0)+w*lik
        total=sum(post.values())
        dist={key:w/total for key,w in post.items()}
        joint=np.zeros((K,R,Q))
        risk=np.zeros(6)
        for (v,j,h,b,s,left),w in dist.items():
            joint[b,s,left]+=w
            risk+=w*law[p,j,h,b,s,left]
        yield joint,risk

@torch.inference_mode()
def main():
    net=frozen()
    engine=Engine()
    for i in (0,9):
        a,_=instrument(i)
        for name,n in [('init',2),('style',2)]:
            a[name]=a[name][:n]/a[name][:n].sum()
        a['cardio']=a['cardio'][:,:2,:2]
        a['cardio']/=a['cardio'].sum(-1,keepdims=True)
        a['atlas']=a['atlas'][:2]
        a['probe']=a['probe'][:2]
        if i==9:
            a['hazard']=np.ones((4,3,1))
            a['burstprob'][:,0]=0.
            a['burstprob'][:,1]=1.
        bank=replay(net,a)[:,:,-1]
        if i==9:
            bank=np.where(a['gap'],bank,a['atlas'][:,1,None])
        calibrate(a,bank)
        law=future_law(a,bank)
        frames=list(simulate(i,3721,a,bank,B=1,T=5))
        engine.start(a)
        np.testing.assert_allclose(engine.stream.risk.reshape(law.shape),law,atol=2e-13)
        err=np.zeros(2)
        for (y,symbols,_),expected in zip(frames,brute(a,bank,frames,law)):
            actual=engine.step(y,symbols)
            err=np.maximum(err,[np.max(abs(x-z)) for x,z in zip(actual,expected)])
        assert err.max()<1e-10
        print('route',i,'maximum mass, forecast differences',err)

main()
