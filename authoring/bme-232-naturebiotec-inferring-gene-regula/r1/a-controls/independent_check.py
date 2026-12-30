"""Small unpruned reference using scalar network calls and dense Cartesian state."""
import sys, itertools
sys.path.insert(0,'/workspace')
sys.path.append('/tests')
import transfer, verify_worker as v
import numpy as np, torch
from scipy.stats import multivariate_normal
torch.set_num_threads(1)
peak=0.
with torch.no_grad():
    for seed,cfg in enumerate(v.REGIMES):
        stream=v.stream(np.random.default_rng(seed+973),dict(cfg,n=2,d=4,k=1))
        z=np.vstack((np.eye(4),-np.eye(4)))
        pairs=list(itertools.product(range(len(z)),repeat=2))
        # Keep the entire history of unit input volumes as a linear map.
        mix=np.array([1.,0.])
        tank=mix.copy()
        for epoch,(case,truth,probes) in enumerate(stream):
            if not epoch:
                net=[transfer.model(case,x) for x in z]
                prior=np.exp([-.5*transfer.penalty(case,x).item() for x in z])
                law=np.outer(np.repeat(case['start']/2,2),np.outer(prior,prior).ravel())
            for g,(alpha,beta) in enumerate(case['retain']):
                if epoch or g:
                    M=case['move'][g-1] if g else case['bridge']
                    T=np.empty((12,12))
                    for i,j in itertools.product(range(12),repeat=2):
                        same=i//2==j//2
                        T[i,j]=M[i//2,j//2]*(.5 if not same else
                            case['keep'][g] if i==j else 1.-case['keep'][g])
                    law=T.T@law
                tank=tank*alpha+np.eye(2)[epoch%2]*(1-alpha)
                mix=mix*beta+tank*(1-beta)
                assert abs(mix.sum()-1.)<1e-14
                for i,perm in enumerate(itertools.permutations(range(3))):
                    re=case['re'][g,list(perm)]
                    tf=case['tf'][g]
                    density=np.exp(-.5*np.square(((re-tf@case['load'])/case['scatter'])[re!=0]).sum())
                    X=torch.tensor(np.hstack((tf,re)))
                    f=np.array([m(X).numpy().ravel() for m in net])
                    mean=np.array([mix@f[[a,b]] for a,b in pairs])
                    for j,sign in enumerate((-1,1)):
                        e=case['y'][g]-mean-sign*case['shift'][g]
                        q=case['cov'][g]
                        burst=case['burst']
                        lik=(1-burst)*multivariate_normal.pdf(e,cov=q)+burst*multivariate_normal.pdf(e,cov=16*q)
                        law[2*i+j]*=density*lik
                law/=law.sum()
            expected=law.sum(0)@np.array([z[p[epoch%2]] for p in pairs])
            error=np.max(np.abs(transfer.infer(case)-expected))
            peak=max(peak,error)
            assert error < 1e-7,error
print('24 matched causal posterior means. Maximum discrepancy',peak)
