import numpy as np
from types import SimpleNamespace
import cohort,metrics,consistency,inheritance
def likelihood(p):
    t,n=p.valid.shape
    mean,dist,_=consistency.residuals(p)
    def mass(d,q):
        return .01/64+.99*(d<=2)*q**np.minimum(d,3)/(1+2*q+2*q*q)
    w=mass(dist,p.decay[:,:,None,None,None,:,None,None])
    dr=p.dropout[:,:,None,None,None,:]
    both=(1-dr)*(w[...,0,0]*w[...,1,1]+w[...,0,1]*w[...,1,0])+dr*(w[...,0,0]*w[...,0,1]+w[...,1,0]*w[...,1,1])
    both[...,1]=np.where(p.calls[:,:,None,None,None,1,0]>0,both[...,1],1)
    child=mass(abs(mean[:,None]- (p.desc//p.unit[:,None])[:,:,None,None,None]),.04)
    child=child[...,1]+p.link[:,:,None,None]*(child[...,0]-child[...,1])
    prior=np.column_stack([1-p.risk,np.outer(p.risk*p.father,[.06,.14,.3,.3,.14,.06]),np.outer(p.risk*(1-p.father),[.06,.14,.3,.3,.14,.06])])
    return (both.prod(-1)*np.where(p.desc[:,:,None,None]>0,child,1)[...,None]*prior[:,None,None,:,None]).transpose(0,1,2,4,3)
def solve(p):
    t,n=p.valid.shape
    bits,chg,marker=inheritance.marker_table(p)
    k=len(bits)
    obs=[]
    for i in range(2):
        a=marker[:,:,i,None]
        e=p.error[:,:,i,None]
        f=p.flip[:,i,None]
        obs.append(sum(weight*np.where(a<0,1,np.where(a==(bits.T^rev),1-e,e)).prod(1) for rev,weight in enumerate([1-f,f])))
    markers=obs[0][:,:,None]*obs[1][:,None,:]
    trans=p.switch[...,None,None]**chg*(1-p.switch[...,None,None])**(n-chg)
    lik=likelihood(p)
    lab=(2*bits[:,None]+bits[None,:]).transpose(2,0,1)
    orient=np.arange(4)[:,None]//[2,1]%2
    prior=np.where(orient,p.orient[:,None],1-p.orient[:,None]).prod(-1)
    bias=np.column_stack([p.slip/2,1-p.slip,p.slip/2])
    mass=lik.sum(-1)
    def joint(i):
        A=prior[i,:,None,None,None]*bias[i,None,:,None,None]
        for j in range(n):
            A=A*mass[i,j].T[:,lab[j]^np.arange(4)[:,None,None]].transpose(1,0,2,3)
        return A
    hist=[]
    post=np.ones((k,k))
    for i in range(t):
        l,r=trans[i]
        pre=l@post@r*markers[i]
        em=joint(i).sum((0,1))
        hist.append((pre,em,post))
        post=pre*em
        post/=post.sum()
    u=np.zeros((t,n,2)); x=u.copy(); ev=np.zeros((t,n,13))
    back=np.ones_like(post)
    for i in reversed(range(t)):
        pre,em,prev=hist[i]
        A=joint(i)*pre*back
        A/=A.sum()
        marg=A.sum((0,1))
        u[i]=np.stack([marg.sum(1)@bits,marg.sum(0)@bits],1)
        for j in range(n):
            mix=np.stack([A[:,:,lab[j]==b].sum(-1) for b in range(4)])
            prob=sum(mix[np.arange(4)^b,b] for b in range(4))
            ev[i,j]=np.einsum('ab,abc->c',prob/mass[i,j],lik[i,j])
        l,r=trans[i]
        g=back*em*markers[i]
        for s,M in enumerate([l*(prev@r@g.T),r*(prev.T@l@g)]):
            x[i,:,s]=np.einsum('ij,ijc->c',M/M.sum(),bits[:,None]^bits[None,:])
        back=l@g@r
        back/=back.sum()
    ev[~p.valid]=np.eye(13)[0]
    return tuple(np.clip(v,0,1) for v in (u,x,ev))
if __name__=='__main__':
    allstats=[]
    for name in cohort.REGIMES:
        stats=[]
        for j in range(6):
            raw,truth=cohort.generate(name,j)
            stats.append(metrics.evaluate(raw,truth,solve(SimpleNamespace(**raw))))
        allstats+=stats
        print(name,*['%.6f'%a['loss'] for a in metrics.summary(stats,1).values()],flush=True)
    print(metrics.summary(allstats,0))
