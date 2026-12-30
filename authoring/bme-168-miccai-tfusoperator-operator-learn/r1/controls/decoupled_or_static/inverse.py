from functools import lru_cache
import numpy as np

def fit_band(M,y,noise):
    # Balance weak columns and cap spectral influence of saturated peaks.
    rms=np.sqrt(np.sum(abs(M)**2,axis=0))
    A=M/rms
    yy=y.clip(0,1.8*np.median(y))
    cov=A.conj().T@((yy**2)[:,None]*A)
    init=np.linalg.eigh(cov)[1][:,-1]
    rng=np.random.default_rng(981)
    best=np.inf
    for trial in range(8):
        x=init if trial==0 else np.exp(2j*np.pi*rng.random(16))/4
        x=x*np.linalg.norm(yy)/np.linalg.norm(A@x)
        for t in range(36):
            p=A@x
            z=abs(p).clip(1e-10)
            e=z-y
            J=A*(p.conj()/z)[:,None]
            D=np.c_[J.real,-J.imag]
            scale=max(2.6*noise,1.9*np.median(abs(e)))
            w=1/(1+(e/scale)**2)
            G=D.T*w
            step=np.linalg.solve(G@D+.005*np.eye(32),G@e)
            x=x-(step[:16]+1j*step[16:])
            if np.linalg.norm(step)<1e-6: break
        score=np.median(abs(abs(A@x)-y))/noise
        if score<best:
            best=score
            out=x/rms
        if best<1.05: break
    return out

def unwrap(x,f):
    # Pick the wrap on every baseline separately. Take consensus over
    # reference channels so a faint reference cannot move the whole array.
    angle=np.angle(x[:,:,None]*x[:,None,:].conj())/(2*np.pi)
    seeds=(angle[0,:,:,None]+np.arange(-2,3))/f[0]
    y=angle[:,:,:,None]
    F=f[:,None,None,None]
    u=y+np.rint(F*seeds-y)
    t=(F*u).sum(0)/(f@f)
    err=((F*t-u)**2).sum(0)
    err[abs(t)>7.1]=np.inf
    d=np.take_along_axis(t,err.argmin(-1)[...,None],axis=-1)[...,0]
    d=np.median(d-d.mean(axis=0),axis=1)
    a=.4*(f@np.log(abs(x).clip(.1)))/(f@f)
    return np.r_[a.clip(-.7,.5),d-d.mean()]

def projection_bank():
    j=np.arange(7)
    X=np.stack([np.ones(7),j-3],1)
    out=[]
    for h in j:
        sub=np.eye(7)[(j-h)%7>=2]
        Z=sub@X
        out.append(sub.T@(np.eye(5)-Z@np.linalg.pinv(Z))@sub)
    return np.stack(out)

R=projection_bank()
shifts=(np.arange(7)[:,None]+np.arange(7))%7

def forward(A,x,f):
    z=A*np.exp(f*(x[:16]/.4+2j*np.pi*x[16:]))
    h=z.sum(-1)
    y=abs(h).clip(1e-12)
    g=z*(h.conj()/y)[...,None]
    return y,np.concatenate([g.real*2.5,g.imag*(-2*np.pi)],axis=-1)*f

def pilot_step(c,P,x,f):
    y,J=forward(P,x,f)
    e=(y-c['coarse'])/c['ps'][:,None]
    D=(J/c['ps'][:,None,None]).reshape(-1,32)
    e=e.ravel()
    G=D.T/(1+(e/2.7)**2)
    return G@D,G@e

def bursts(c,B,x,f,it):
    y,J=forward(B,x,f[:,None])
    b=y.reshape(-1,7)
    e=b[:,shifts]-c['fine'].reshape(-1,1,7)
    score=np.sum((e.reshape(-1,7)@R.reshape(-1,7).T).reshape(len(b),7,7,7)**2,axis=-1)
    idx=score.reshape(len(b),-1).argmin(-1)
    i=np.arange(len(b))
    shift=idx//7
    r=R[idx%7]
    res=(r@e[i,shift,:,None])[...,0]
    D=r@J.reshape(-1,7,32)[i[:,None],shifts[shift]]
    sigma=np.repeat(c['fs'],len(b)//3)
    chi=np.sum(res**2,1)/sigma**2
    weight=np.minimum(1.,max(15,90*.35**it)/chi)/sigma**2
    D=D.reshape(-1,32)
    G=D.T*np.repeat(weight,7)
    return G@D,G@res.ravel()

def recover(c,K):
    i=np.arange(3)[:,None]
    P=K[i,c['pv']]*c['pilot']
    B=K[i,c['bv']][:,:,None,:]*c['burst']
    f=c['hz']*1e-6
    x=unwrap(np.stack([fit_band(*row) for row in zip(P,c['coarse'],c['ps'])]),f)
    for it in range(-5,14):
        G,b=pilot_step(c,P,x,f[:,None,None])
        if it>=0:
            H,g=bursts(c,B,x,f[:,None,None],it)
            G+=H
            b+=g
        delta=np.linalg.solve(G+np.eye(32),b)
        x-=delta
        x[16:]-=x[16:].mean()
        if it>=4 and np.max(abs(delta))<2e-7: break
    return x[16:],x[:16].clip(-.8,.55)




