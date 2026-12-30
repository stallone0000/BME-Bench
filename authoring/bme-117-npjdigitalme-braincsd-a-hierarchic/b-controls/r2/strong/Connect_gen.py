import numpy as np
from torch import nn
from scipy.linalg import solve, solve_triangular

def fit(y,s):
    T,V=y.shape
    t=np.arange(T)[:,None]
    b=s['basis']
    L=b.shape[1]
    q=s['nuisance']
    G=len(s['decay'])
    packet=s['packet']
    ix=s['index']
    assert np.all(ix[:,:,0]==np.arange(V))
    base=s['mix']
    h=s['sensitivity']
    M=s['valid']
    sig=s['sigma']
    # Impulse responses for spin history and whitened AR prior.
    diff=np.eye(T)-np.eye(T,k=-1)
    prior=(np.eye(T)-s['ar']*np.eye(T,k=-1))/s['sd']
    R=[solve_triangular(np.eye(T)-a*np.eye(T,k=-1),diff,lower=True) for a in s['decay']]
    def design(delay):
        time=np.maximum(0,t-delay)
        lo=time.astype(int)
        frac=(time-lo)[...,None]
        z=(1-frac)*b[lo]+frac*b[np.minimum(T-1,lo+1)]
        sh=s['shift'][:,None]
        return ((1-sh)*z+sh*z[np.minimum(T-1,t[:,0]+1)]).transpose(1,0,2)
    def regress(A,obs,w):
        AW=A.transpose(0,2,1)*w.T[:,None,:]
        P=AW@A+np.eye(A.shape[-1])
        coef=np.linalg.solve(P,AW@obs.T[...,None])
        pred=(A@coef)[...,0].T
        return coef[...,0],pred
    def model(delay,wgt,obs,w):
        U=design(delay)
        A=np.concatenate([U*wgt.T[...,None],np.broadcast_to(q,(V,*q.shape))],axis=2)
        coef,pred=regress(A,obs,w)
        return coef,pred,(U@coef[:,:L,None])[...,0].T
    weights=M/(sig**2+.24**2)
    best=np.full(V,np.inf)
    delay=np.zeros(V)
    for d in np.linspace(0,float(s['span']),9):
        c,p,f=model(d,base[:,:,0],y,weights)
        cost=np.sum(M*np.log1p(((y-p)/.4)**2),0)+.08*np.sum(c*c,1)
        pick=cost<best
        delay[pick]=d
        best=np.minimum(cost,best)
    d=np.zeros((T,G))
    hist=d.copy()
    f=np.zeros_like(y)
    for it in range(12):
        w=base.copy()
        transfer=s['slope']*d[:,packet]
        w[:,:,0]-=transfer
        w[:,:,1]+=transfer
        others=sum(w[:,:,j]*f[t,ix[:,:,j]] for j in (1,2))
        obs=y-h*hist[:,packet]-others
        c,p,f=model(delay,w[:,:,0],obs,weights)
        nuisance=q@c[:,L:].T
        mixed=sum(base[:,:,j]*f[t,ix[:,:,j]] for j in range(3))
        a=s['slope']*(f[t,ix[:,:,1]]-f)
        resid=y-nuisance-mixed
        err=resid-a*d[:,packet]-h*hist[:,packet]
        scale=np.sqrt(sig**2+(.32*.71**it)**2)
        weights=M/(scale**2*(1+(err/(3*scale))**4))
        for g in range(G):
            m=packet==g
            W=weights[:,m]
            A=a[:,m]
            B=h[m]
            Y=resid[:,m]
            cross=(W*A)@B
            P=prior.T@prior+np.diag(np.sum(W*A*A,1))+R[g].T@((W@(B*B))[:,None]*R[g])
            C=cross[:,None]*R[g]
            rhs=np.sum(W*A*Y,1)+R[g].T@((W*Y)@B)
            d[:,g]=np.clip(solve(P+C+C.T,rhs,assume_a='pos'),-1,1)
            hist[:,g]=R[g]@d[:,g]
        # Profile out the event and nuisance columns from the delay tangent.
        U=design(delay)
        grad=((design(delay+.001)-U)@c[:,:L,None])[...,0].T*1000*w[:,:,0]
        A=np.concatenate([U*w[:,:,0].T[...,None],np.broadcast_to(q,(V,*q.shape))],axis=2)
        _,proj=regress(A,grad,weights)
        tangent=grad-proj
        step=np.sum(weights*tangent*err,0)/(1+np.sum(weights*tangent*grad,0))
        delay=np.clip(delay+np.clip(step,-.16,.16),0,s['span'])
    return b@c[:,:L].T,c[:,:L].T

class Conn_gen(nn.Module):
    def coff(self,signal,scan):
        return fit(signal,scan)
    def batch_corrcoef(self,x):
        a=x-x.mean(1,keepdims=True)
        a/=np.linalg.norm(a,axis=1,keepdims=True)
        return a.transpose(0,2,1)@a
