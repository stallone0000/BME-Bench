from dataset.sampler import IPSWeightedSampler
import numpy as np
from scipy.optimize import minimize

class ReplaySampler(IPSWeightedSampler):
    @staticmethod
    def sources(embedding, target, count):
        sim=(embedding/np.linalg.norm(embedding,axis=1,keepdims=True))@embedding[target]
        sim[target]=-np.inf
        return np.argsort(-sim,kind='stable')[:count]

    @staticmethod
    def compress(blocks, domain, y):
        groups=[]
        v=np.zeros(4)
        totals=[]
        rng=np.random.default_rng(901)
        for d in np.unique(domain):
            for label,num in [(1,1),(0,3)]:
                idx=np.flatnonzero((domain==d)&(y==label))
                p=len(idx)/sum(domain==d)
                v+=p*p*(1/num-1/len(idx))*np.array([a[idx].var(axis=0,ddof=1).sum() for a in blocks])
                groups.extend([idx]*num)
                totals.extend([p/num]*num)
        X=np.hstack([a/s/c for a,s,c in zip(blocks,np.sqrt(v+1e-24),[.022,.044,.0245,.0192])])
        for idx in groups[::4]+groups[1::4]:
            X[idx]-=X[idx].mean(0)
        slots=np.repeat(np.arange(len(groups)),list(map(len,groups)))
        cand=np.concatenate(groups)
        start=np.array(totals)
        G=X@X.T
        A=np.kron(np.eye(len(groups)//4),[[0.,1.,1.,1.]])
        free=np.flatnonzero(np.arange(len(groups))%4)
        best=np.inf
        for restart in range(10):
            w=start.copy()
            ids=np.concatenate([rng.choice(groups[j],n,replace=False) for j,n in enumerate(([1,3,0,0])*(len(groups)//4))])
            for epoch in range(20):
                moved=False
                for step in range(25):
                    grad=G[:,ids]@w
                    old=ids[slots]
                    cost=2*w[slots]*(grad[cand]-grad[old])+w[slots]**2*(G[cand,cand]+G[old,old]-2*G[old,cand])
                    cost[np.isin(cand,ids)]=np.inf
                    j=cost.argmin()
                    if cost[j]>=-1e-10: break
                    ids[slots[j]]=cand[j]
                    moved=True
                H=G[np.ix_(ids,ids)]
                def objective(u):
                    ww=w.copy()
                    ww[free]=u
                    g=H@ww
                    return ww@g,2*g[free]
                C=A[:,free]
                rhs=A@start
                sol=minimize(objective,w[free],jac=True,method='SLSQP',bounds=[(.055,.5)]*len(free),
                    constraints=dict(type='eq',fun=lambda u:C@u-rhs,jac=lambda u:C),options=dict(ftol=1e-10,maxiter=150))
                if np.max(abs(C@sol.x-rhs))<1e-9:
                    w[free]=sol.x
                residual=w@X[ids]
                errors=np.array([np.linalg.norm(z) for z in np.split(residual,[18,40,58])])
                score=errors.max()+.3*np.linalg.norm(errors)
                if score<best:
                    best=score
                    answer=np.zeros(len(y))
                    answer[ids]=w
                if not moved and epoch: break
        return answer
