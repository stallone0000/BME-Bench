import numpy as np
from scipy.special import expit
from cal import synthesize

def clean(x):
    # Common frequency across columns, variable phase and amplitude.
    v=np.arange(64,dtype=float)
    spec=abs(np.fft.rfft(x*np.hanning(64)[None,:,None],n=512,axis=1)[:,49:90])
    freq=(np.median(spec,axis=2).argmax(1)+49)*2*np.pi/512
    angle=freq[:,None]*v
    base=np.stack([np.sin(angle),np.cos(angle),np.sin(2*angle),np.cos(2*angle)],axis=2)
    q=np.linalg.qr(base)[0]
    return x-q@(q.transpose(0,2,1)@x),freq

def infer(x,f):
    img,freq=clean(x)
    n=len(f)*4
    pars=f.reshape(-1,6).copy()
    # Fit local attenuation jointly with a smooth scatter field.
    side=25
    ax=np.arange(side)
    y,x=np.mgrid[:side,:side]
    xx,yy=x.ravel(),y.ravel()
    base=np.cos((ax+.5)[:,None]*np.arange(5)*np.pi/side)
    modes=np.stack([base[xx,k]*base[yy,j] for k in range(5) for j in range(5-k)],1)
    u=np.linalg.qr(modes)[0]
    origin=np.clip(np.rint(pars[:,:2]).astype(int)-side//2,0,64-side)
    data=img[np.arange(n)[:,None]//4,yy+origin[:,1,None],xx+origin[:,0,None]]
    data-=data@u@u.T
    angles=freq.repeat(4)[:,None]*ax
    qb=np.stack([np.cos(angles),np.sin(angles),np.cos(angles*2),np.sin(angles*2)],2)
    def render(p):
        mx,my,w,h,t,a=p.T[:,:,None]
        dx=xx+origin[:,0,None]-mx
        dy=yy+origin[:,1,None]-my
        c,s=np.cos(t),np.sin(t)
        r=(c*dx+s*dy)/w
        b=(c*dy-s*dx)/h
        g=np.exp(-.5*(r*r+b*b))*a
        return g,r,b,c,s
    def high(g):
        col=g.reshape(-1,side,side)
        j=col-qb@(qb.transpose(0,2,1)@col)/32
        j=j.reshape(n,-1)
        return j-j@u@u.T
    def dot(a,b):return np.einsum('ij,ij->i',a,b)
    init=pars.copy()
    sig=np.median(abs(data),1)*1.48
    # Integer search on the full prior support using translated templates.
    middle=pars.copy()
    middle[:,:2]=origin+12
    tpl=render(middle)[0].reshape(n,25,25)[:,5:-5,5:-5].copy()
    patches=np.lib.stride_tricks.sliding_window_view(data.reshape(n,25,25),(15,15),axis=(1,2))
    cross=np.einsum('nxyij,nij->nxy',patches,tpl)
    dy,dx=np.mgrid[7:18,7:18]
    penalty=(dx+origin[:,0,None,None]-pars[:,0,None,None])**2+(dy+origin[:,1,None,None]-pars[:,1,None,None])**2
    score=cross-penalty*.5*(sig[:,None,None]/1.6)**2
    offset=score.reshape(n,-1).argmax(1)
    pars[:,:2]=origin+7+np.stack([offset%11,offset//11],1)
    # Regularized, robust local Gauss-Newton iterations.
    prior=np.ones_like(pars)*[1.55,1.55,.165,.165,.22,.17]
    prior[:,[2,3,5]]*=init[:,[2,3,5]]
    for step in range(5):
        g,r,b,c,s=render(pars)
        pred=high(g)
        res=data-pred
        sigma=np.maximum(.016,np.median(abs(res),1)*1.5)
        w,h=pars[:,2:4].T[:,:,None]
        jac=[g*(c*r/w-s*b/h),g*(s*r/w+c*b/h),g*r*r/w,g*b*b/h,
             g*r*b*(w/h-h/w),g/pars[:,5:6]]
        J=np.stack([high(j) for j in jac],1)
        weight=1/np.sqrt(1+(res/(2.2*sigma[:,None]))**2)
        damp=(sigma[:,None]*1.2/prior)**2
        A=(J*weight[:,None])@J.transpose(0,2,1)+np.eye(6)*damp[:,None]
        rhs=np.einsum('nkp,np->nk',J,res*weight)-damp*(pars-init)
        delta=np.linalg.solve(A,rhs[...,None])[...,0]
        pars+=np.clip(delta,-prior,prior)*.85
        pars=np.clip(pars,init-3*prior,init+3*prior)
    g=render(pars)[0]
    pred=high(g)
    # Posterior evidence of a consistent match including look-elsewhere cost.
    snr=np.sqrt(dot(pred,pred))/sigma
    norm=dot(pred,data)/sigma**2/snr
    dist=((pars-init)/prior)**2
    evidence=(norm-.5*snr)*snr
    logit=(evidence-.5*dist.sum(1)-3)/2
    plausible=4.4-.38*dist[:,:2].sum(1)-.36*dist[:,2:].sum(1)
    prob=expit(np.minimum(logit,plausible))
    return pars.reshape(f.shape),prob.reshape(f.shape[:2])
