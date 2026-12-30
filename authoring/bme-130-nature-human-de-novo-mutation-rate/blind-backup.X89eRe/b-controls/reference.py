import numpy as np

def measure(p,means,distances,best):
    def law(x,q):
        return .01/64+.99*np.where(x<=2,q**x,0)/(1+2*q+2*q*q)
    # T N P E B A S O
    m=law(distances,p.decay[:,:,None,None,None,:,None,None])
    a,b,c,d=[m[...,i,j] for i in range(2) for j in range(2)]
    dr=p.dropout[:,:,None,None,None,:]
    L=((a*d+b*c)*(1-dr)+(a*b+c*d)*dr)*.5
    L[...,1]=np.where(p.calls[:,:,1,0,None,None,None]>0,L[...,1],1)
    x=law(abs(means[:,None]- (p.desc//p.unit[:,None])[:,:,None,None,None]),.04)
    w=p.link[:,:,None,None]
    D=np.where(p.desc[:,:,None,None]>0,x[...,0]*w+x[...,1]*(1-w),1)
    z=p.risk*p.father
    prior=np.column_stack([1-p.risk,z[:,None]*[.06,.14,.30,.30,.14,.06],(p.risk-z)[:,None]*[.06,.14,.30,.30,.14,.06]])
    return (L.prod(-1)*D[...,None]*prior[:,None,None,:,None]).transpose(0,1,2,4,3)

def infer(p,L,approx=False):
    t,n=p.valid.shape
    B=p.bits
    k=len(B)
    M=np.where(p.marker[:,None]==-1,1,np.where(p.marker[:,None]==B[None,:,:,None],1-p.error[:,None],p.error[:,None])).prod(2)
    rev=(B@2**np.arange(n)).argsort()[((1-B)@2**np.arange(n))]
    M=M*(1-p.flip[:,None])+M[:,rev]*p.flip[:,None]
    S=p.switch[:,:,None,None]
    A=S**p.changes*(1-S)**(n-p.changes)
    def smooth(E,A):
        F=np.ones_like(E)
        for i in range(1,t):
            z=F[i-1]*E[i-1]
            F[i]=A[i,0]@z@A[i,1]
            F[i]/=F[i].sum()
        O=np.zeros((t,n,2))
        C=O.copy()
        R=np.ones_like(E[0])
        for i in reversed(range(t)):
            z=R*E[i]
            post=F[i]*z
            post/=post.sum()
            O[i,:,0]=post.sum(1)@B
            O[i,:,1]=post.sum(0)@B
            F[i]*=R
            if i:
                prev=F[i-1]*E[i-1]
                for j,H in enumerate([(prev@A[i,1]@z.T),(prev.T@A[i,0]@z)]):
                    J=H*A[i,j]
                    J/=J.sum()
                    C[i,:,j]=((J@(1-B))*B+(J@B)*(1-B)).sum(0)
                R=A[i,0]@z@A[i,1]
                R/=R.sum()
        return O,C,F
    u=np.arange(4)
    w=np.where(u[:,None]//[2,1]%2,p.orient[:,None],1-p.orient[:,None]).prod(-1)
    W=w[:,:,None]*np.column_stack([p.slip/2,1-p.slip,p.slip/2])[:,None]
    E=M[:,:,0,None]*M[:,None,:,1]
    L0=L.sum(-1)
    if approx:
        O,C,_=smooth(E,A)
        X=np.where(u[:,None]//[2,1]%2,O[:,:,None],1-O[:,:,None]).prod(-1)
        Y=X[:,:,u[:,None]^u] # t n o p
        Z=np.einsum('tnop,tnpb->tnob',Y,L0)
        G=W*Z.prod(1)
        G/=G.sum((1,2),keepdims=True)
        P=np.einsum('tnop,tnob,tnpbe->tne',Y,G[:,None]/Z,L,optimize=True)
    else:
        H=(2*B[:,None,:]+B[None,:,:]).reshape(k*k,n).T
        def emission(i):
            z=np.ones((4,k*k,3))
            for j,h in enumerate(H):
                z*=L0[i,j,u[:,None]^h]
            return z*W[i,:,None]
        for i in range(t):
            E[i]*=emission(i).sum((0,2)).reshape(k,k)
        O,C,F=smooth(E,A)
        P=np.zeros((t,n,13))
        for i in range(t):
            z=emission(i)*(F[i]*M[i,:,0,None]*M[i,None,:,1]).reshape(1,-1,1)
            z/=z.sum()
            for j,h in enumerate(H):
                r=np.array([np.bincount((u[:,None]^h).ravel(),z[:,:,b].ravel(),4) for b in range(3)]).T
                P[i,j]=np.einsum('pb,pbe->e',r/L0[i,j],L[i,j])
    P[~p.valid]=np.eye(13)[0]
    return tuple(np.clip(x,0,1) for x in (O,C,P))
