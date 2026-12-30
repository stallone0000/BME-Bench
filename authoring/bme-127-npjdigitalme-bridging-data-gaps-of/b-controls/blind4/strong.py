import os
import numpy as np
import torch
import torch.nn.functional as F
from copy import deepcopy
from dataset.sampler import IPSWeightedSampler

class ReplaySampler(IPSWeightedSampler):
    @staticmethod
    def sources(embedding,target,count):
        from fractions import Fraction
        rows=[[Fraction(float(t)) for t in row] for row in embedding]
        def rank(i):
            v=sum(a*b for a,b in zip(rows[i],rows[target]))
            return v*abs(v)/sum(a*a for a in rows[i])
        return np.array(sorted([i for i in range(len(rows)) if i!=target],key=rank,reverse=True)[:count])

    @staticmethod
    def compress(blocks,domain,y):
        rng=np.random.default_rng(311)
        k=domain.max()
        u=1/np.bincount(domain)[domain]
        groups=[]
        for j in range(1,k+1):
            for val in [1,0]:
                ix=np.flatnonzero((domain==j)&(y==val))
                groups.append((ix,1 if val else 3,u[ix].sum()))
        if os.getenv('CONTROL')=='static':
            w=np.zeros(len(y))
            for ix,n,p in groups:
                z=np.concatenate([(b[ix]-b[ix].mean(0))/(b[ix].std()+1e-14) for b in blocks],1)
                w[ix[np.argsort(np.linalg.norm(z,axis=1))[:n]]]=p/n
            return w
        A=np.array([np.ones(k)]+[.35+1.3*((np.arange(k)>>i)%2) for i in range(3)])
        B=trajectory(deepcopy(blocks.models),(blocks.demo,blocks.x,torch.from_numpy(y),torch.from_numpy(domain)),A,u)
        X=[]
        for a,bs in zip(A,B):
            features=[]
            for b,limit in zip(bs,[.107,.18725,.107,.14445]):
                r=b*a[domain-1,None]
                variance=1e-24
                for ix,n,p in groups:
                    variance+=p*p*(1/n-1/len(ix))*r[ix].var(0,ddof=1).sum()
                    r[ix]-=r[ix].mean(0)
                features.append(r/(limit*np.sqrt(variance)))
            X.append(np.concatenate(features,1))
        X=np.array(X)
        M=np.linalg.inv(np.eye(4)-.65*np.eye(4,k=-1))
        P=M.cumsum(0)
        H=M.T@M+.25*P.T@P
        choices=[ix for ix,n,p in groups for _ in range(n)]
        init=np.array([p/n for ix,n,p in groups for _ in range(n)])
        pairs=np.array([(t,s+i,s+j) for t in range(4) for s in range(1,4*k,4)
                        for i,j in [(0,1),(1,2),(2,0)]])
        best=np.inf
        for trial in range(8):
            idx=np.concatenate([rng.choice(ix,n,replace=False) for ix,n,p in groups])
            W=np.tile(init,(4,1))
            R=np.einsum('ts,tsd->td',W,X[:,idx])
            for sweep in range(14):
                for s in rng.permutation(len(idx)):
                    ix=choices[s]
                    delta=(X[:,ix]-X[:,idx[s],None])*W[:,s,None,None]
                    change=np.einsum('tid,td->i',delta,2*H@R)+np.einsum('tid,tu,uid->i',delta,H,delta)
                    change[np.isin(ix,idx)]=np.inf
                    j=np.argmin(change)
                    if change[j]<-1e-11:
                        R+=delta[:,j]
                        idx[s]=ix[j]
                for _ in range(4 if sweep<13 else 35):
                    for t,s,b in rng.permutation(pairs):
                        z=X[t,idx[s]]-X[t,idx[b]]
                        step=-(H[t]@R@z)/(H[t,t]*(z@z)+1e-18)
                        step=min(.5-W[t,s],W[t,b]-.055,max(.055-W[t,s],W[t,b]-.5,step))
                        W[t,s]+=step
                        W[t,b]-=step
                        R[t]+=step*z
            score=(R*(H@R)).sum()
            if score<best:
                best=score
                answer=np.zeros((4,len(y)))
                answer[:,idx]=W
        return answer

def trajectory(models,data,A,u):
    net,dec,crit=models
    demo,x,y,d=data
    optD=torch.optim.Adam(crit.parameters(),lr=.013)
    optG=torch.optim.Adam([*net.parameters(),*dec.parameters()],lr=.009)
    for t,a in enumerate(A):
        q=torch.from_numpy(a[d.numpy()-1]*u/a.sum())
        X=x.detach().requires_grad_()
        pred,H=net.forward_with_hidden(demo,X,False)
        emb=H['embed']
        pre=[]
        handle=crit.predictor[0].register_forward_hook(lambda m,v,o:pre.append(o))
        D=F.cross_entropy(crit(emb,pred),d,reduction='none')
        handle.remove()
        dx,db=torch.autograd.grad(D.sum(),(X,pre[0]),retain_graph=True)
        cal=-dx.reshape(len(d),3,8,6).sum(2).flatten(1)
        mort=[]
        for e in (net._embed(demo,X[:,:12]),emb):
            h=net.predictor[:-1](e)
            delta=net.predictor[-1](h).sigmoid()-y[:,None]
            mort.extend([delta*h,delta])
        estimates=torch.stack([dec(net._embed(demo,X[:,:s])) for s in range(1,24)],1)
        err=estimates-X[:,1:]
        forecast=torch.cat([b.mean(1)/3 for b in err.split([8,8,7],1)],1)
        yield tuple(v.detach().numpy().copy() for v in (forecast,torch.cat(mort,1),cal,db))
        if t==3: break
        optD.zero_grad(set_to_none=True)
        (q@F.cross_entropy(crit(emb.detach(),pred.detach()),d,reduction='none')).backward()
        optD.step()
        optG.zero_grad(set_to_none=True)
        loss=F.binary_cross_entropy_with_logits(pred[:,0],y,reduction='none')+.6*err.square().mean((1,2))
        loss=loss-.4*F.cross_entropy(crit(emb,pred),d,reduction='none')
        (q@loss).backward()
        optG.step()

