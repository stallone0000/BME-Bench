"""Independent absolute inventory, detailed balance and directional derivative audit."""
import numpy as np
from scipy.spatial.distance import cdist
from pipeline import fractions
from cluster import responses
import json

rng=np.random.default_rng(232022)
maxima={}
def check(name,error,tol=1.e-10):
    m=float(np.max(np.abs(error)))
    assert m<tol,(name,m)
    maxima[name]=max(m,maxima.get(name,0.))

for count in (8,28,90):
    for S in range(2,7):
        n=19
        b=np.exp(rng.uniform(-4,2,(S,count)))
        b[S//2]=1
        w=rng.uniform(.4,1,count)
        w/=w.sum()
        C=(rng.random((count,(n-4)*(n-3)//2))<.17).astype(float)
        W,L,Y=fractions(w,b,C)
        m=np.stack((w,w*0))
        K=np.exp(-cdist(C,C,'cityblock')/(.65*n))
        captured=0.
        converted=0.
        harvested_tag=0.
        for l,z in enumerate(L):
            alpha,tau=(.35,.45) if l<S else (.48,.9)
            transition=tau*K*w
            transition+=np.diag(1-transition.sum(1))
            check('detailed_balance',w[:,None]*transition-w*transition.T)
            check('stochasticity',transition.sum(1)-1)
            assert transition.min()>=0.
            probe=b[(l+1)%S]
            t=m[0]*(-np.expm1(-.8*np.exp(-C.sum(1)/n)*probe/(1+probe)))
            converted+=t.sum()
            m+=np.stack((-t,t))
            aff=b[l%S]
            bound=m/(1+np.exp(-z)/np.stack((aff,3*np.sqrt(aff))))
            check('recovery',bound.sum()/m.sum()-alpha)
            check('tag_fraction',bound[1].sum()/bound.sum()-Y[l])
            check('conditional',bound/bound.sum(1,keepdims=True)-W[2*l:2*l+2])
            captured+=bound.sum()
            harvested_tag+=bound[1].sum()
            free=m-bound
            m=free@transition
            check('free_channel_inventory',m.sum(1)-free.sum(1))
            check('absolute_inventory',m.sum()+captured-1)
            check('irreversible_label',m[1].sum()+harvested_tag-converted)
        check('final_channels',m/m.sum(1,keepdims=True)-W[-2:])
        check('final_tag',m[1].sum()/m.sum()-Y[-1])
        tangent=rng.normal(size=count)
        tangent-=tangent.mean()
        tangent/=np.linalg.norm(tangent)
        eps=1e-6
        plus=fractions(w+eps*tangent,b,C)
        minus=fractions(w-eps*tangent,b,C)
        dW,dL,dY=[(p-q)/(2*eps) for p,q in zip(plus,minus)]
        for i,(row,J,z,dz,kind) in enumerate(responses(w,b,C,n)):
            check('oracle_row',row-W[i])
            check('dW',J@tangent-dW[i],1e-6)
            if kind:
                check('oracle_yield',z-Y[i//2])
                check('dY',dz@tangent-dY[i//2],1e-6)
            elif i//2<len(L):
                check('oracle_activity',z-L[i//2])
                check('dL',dz@tangent-dL[i//2],1e-6)
print(json.dumps(maxima,indent=2))
